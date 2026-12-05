from __future__ import annotations
from types import SimpleNamespace

import pytest

from brand_study import llm_judges as lj
from brand_study import ollama_lifecycle as ol


class _Session:
    def __init__(self, ps_models):
        self.ps_models = ps_models

    def get(self, url, timeout=None):
        assert url.endswith("/api/ps")
        return SimpleNamespace(status_code=200, json=lambda: {"models": self.ps_models})


def _judge(ps_models=()):
    api = SimpleNamespace(session=_Session(list(ps_models)), base_url="http://ollama")
    logs = []
    return lj.OllamaJudge("gemma", "gemma4:31b", api, log=logs.append), logs


def _gpus(monkeypatch, free_mb):
    monkeypatch.setattr(ol, "query_gpus", lambda: [ol.GpuInfo(0, "RTX 3090", 24576, 24576 - free_mb, free_mb)])


def test_fallback_is_off_by_default(monkeypatch):
    monkeypatch.delenv("BRAND_STUDY_GPU_FALLBACK", raising=False)
    _gpus(monkeypatch, 500)
    judge, _ = _judge()
    assert judge._use_cpu() is False


@pytest.mark.parametrize("free_mb,expected", [(500, True), (23000, False)])
def test_busy_gpu_runs_on_cpu(monkeypatch, free_mb, expected):
    monkeypatch.setenv("BRAND_STUDY_GPU_FALLBACK", "cpu")
    _gpus(monkeypatch, free_mb)
    judge, logs = _judge()
    assert judge._use_cpu() is expected
    assert logs == [f"gemma: running on the {'CPU' if expected else 'GPU'}"
                    + (" (GPU busy; switches back once it has room)" if expected else "")]


def test_model_already_on_gpu_stays_there(monkeypatch):
    # Our own loaded model uses most of the card, so free memory alone would wrongly say "busy".
    monkeypatch.setenv("BRAND_STUDY_GPU_FALLBACK", "cpu")
    _gpus(monkeypatch, 500)
    judge, _ = _judge([{"model": "gemma4:31b", "size_vram": 20_000_000_000}])
    assert judge._use_cpu() is False


def test_switch_is_logged_once(monkeypatch):
    monkeypatch.setenv("BRAND_STUDY_GPU_FALLBACK", "cpu")
    _gpus(monkeypatch, 500)
    judge, logs = _judge()
    judge._use_cpu()
    judge._use_cpu()
    assert len(logs) == 1
