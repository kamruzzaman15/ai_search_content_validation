from __future__ import annotations
import pytest
from geo_experiment import models


class API:
    base_url = "http://localhost:11434"
    def __init__(self, installed=False, fail=None):
        self.installed, self.fail = installed, fail
        self.pulls = self.unloads = self.deletes = 0
    def version(self):
        if self.fail == "version": raise RuntimeError("offline")
        return "1"
    def list_tags(self):
        if self.fail == "list": raise RuntimeError("list failed")
        return {"gemma4:31b"} if self.installed else set()
    def pull(self, tag):
        self.pulls += 1
        if self.fail == "pull": raise RuntimeError("pull failed")
        self.installed = True
    def unload(self, tag): self.unloads += 1
    def delete(self, tag):
        self.deletes += 1
        self.installed = False


def test_failed_startup_does_not_touch_model(tmp_path):
    for phase in ("version", "list"):
        api = API(installed=True, fail=phase)
        with pytest.raises(RuntimeError):
            with models.model_session("gemma4:31b", api=api, output_dir=tmp_path): pass
        assert api.pulls == api.unloads == api.deletes == 0


def test_failed_pull_deletes_without_unload(tmp_path, monkeypatch):
    api = API(fail="pull")
    monkeypatch.setattr(models, "disk_check_paths", lambda: [tmp_path])
    monkeypatch.setattr(models, "free_disk_gb", lambda _path: 100)
    with pytest.raises(RuntimeError, match="pull failed"):
        with models.model_session("gemma4:31b", api=api, output_dir=tmp_path): pass
    assert (api.pulls, api.unloads, api.deletes) == (1, 0, 1)


def test_preinstalled_unloaded_not_deleted(tmp_path, monkeypatch):
    api = API(installed=True)
    monkeypatch.setattr(models, "unload_and_confirm", lambda api, tag: api.unload(tag) or True)
    with pytest.raises(ValueError, match="original"):
        with models.model_session("gemma4:31b", api=api, output_dir=tmp_path):
            raise ValueError("original")
    assert api.unloads == 1 and api.deletes == 0


def test_interrupted_pull_keeps_exit_and_cleans_owned_tag(tmp_path, monkeypatch):
    api = API()
    def interrupted(_tag):
        api.pulls += 1
        raise SystemExit(143)
    api.pull = interrupted
    monkeypatch.setattr(models, "disk_check_paths", lambda: [tmp_path])
    monkeypatch.setattr(models, "free_disk_gb", lambda _path: 100)
    with pytest.raises(SystemExit) as exc:
        with models.model_session("gemma4:31b", api=api, output_dir=tmp_path):
            pass
    assert exc.value.code == 143
    assert (api.pulls, api.unloads, api.deletes) == (1, 0, 1)


def test_cleanup_failure_keeps_original_exception(tmp_path, monkeypatch):
    api = API(installed=True)
    monkeypatch.setattr(models, "unload_and_confirm", lambda *_: (_ for _ in ()).throw(RuntimeError("unload failed")))
    with pytest.raises(ValueError, match="original"):
        with models.model_session("gemma4:31b", api=api, output_dir=tmp_path):
            raise ValueError("original")
    assert api.deletes == 0


def test_delete_verification_uses_cli_fallback(tmp_path, monkeypatch):
    api = API()
    monkeypatch.setattr(models, "disk_check_paths", lambda: [tmp_path])
    monkeypatch.setattr(models, "free_disk_gb", lambda _path: 100)
    monkeypatch.setattr(models, "unload_and_confirm", lambda *_args: True)
    def delete_without_removing(_tag):
        api.deletes += 1
    api.delete = delete_without_removing
    called = []
    def remove(_tag, _url):
        called.append(1)
        api.installed = False
        return True
    monkeypatch.setattr(models, "cli_rm", remove)
    with models.model_session("gemma4:31b", api=api, output_dir=tmp_path):
        pass
    assert api.deletes == 1 and called == [1]


def test_residency_gate_blocks_unconfirmed_unload(tmp_path, monkeypatch):
    api = API(installed=True)
    monkeypatch.setattr(models, "part1_lock_live", lambda: False)
    monkeypatch.setattr(models, "loaded_models", lambda _api: {"gemma4:31b"})
    monkeypatch.setattr(models, "unload_and_confirm", lambda *_: False)
    with pytest.raises(models.ResidencyBlocked):
        models.residency_gate("rank", api=api, output_dir=tmp_path)


def test_release_torch_cuda_clears_cublas_workspace(monkeypatch):
    # The cuBLAS workspace stays allocated after encoders are deleted and used to trip the evaluate gate.
    import sys, types
    calls = []
    fake = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: calls.append("empty")),
        _C=types.SimpleNamespace(_cuda_clearCublasWorkspaces=lambda: calls.append("cublas")))
    monkeypatch.setitem(sys.modules, "torch", fake)
    models.release_torch_cuda()
    assert calls == ["cublas", "empty"]
