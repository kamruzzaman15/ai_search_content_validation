from types import SimpleNamespace

import pytest

from src import llm_client


class _Stream:
    def __init__(self, message, calls, kwargs):
        self.message, self.calls, self.kwargs = message, calls, kwargs

    def __enter__(self):
        self.calls.append(self.kwargs)
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


def _fake_client(message, calls):
    stream = lambda **kwargs: _Stream(message, calls, kwargs)
    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))


def _message(stop_reason="end_turn", blocks=None, stop_details=None):
    blocks = blocks if blocks is not None else [SimpleNamespace(type="thinking", thinking=""),
                                                SimpleNamespace(type="text", text=" hello ")]
    return SimpleNamespace(stop_reason=stop_reason, content=blocks, stop_details=stop_details)


@pytest.fixture
def calls(monkeypatch):
    calls = []
    monkeypatch.setattr(llm_client, "_ANTHROPIC_CLIENT", None)
    return calls


def test_routing():
    assert llm_client._is_anthropic_model("claude-opus-5-6")
    assert not llm_client._is_ollama_model("claude-opus-5-6")
    assert llm_client._is_ollama_model("gemma:latest")
    assert not llm_client._is_ollama_model("Qwen/Qwen3-8B")


def test_claude_call_returns_text_only(monkeypatch, calls):
    monkeypatch.setattr(llm_client, "_anthropic_client", lambda: _fake_client(_message(), calls))
    out = llm_client.call_llm("hi", model="claude-opus-5-6", max_new_tokens=2048, temperature=0.3)
    assert out == "hello"
    sent = calls[0]
    assert "temperature" not in sent
    assert sent["max_tokens"] == 2048 + 8000
    assert sent["output_config"] == {"effort": "medium"}
    assert sent["fallbacks"] == "default" and sent["betas"] == ["server-side-fallback-2026-07-01"]


def test_no_fallback_for_models_without_it(monkeypatch, calls):
    monkeypatch.setattr(llm_client, "_anthropic_client", lambda: _fake_client(_message(), calls))
    llm_client.call_llm("hi", model="claude-haiku-5-5")
    assert "fallbacks" not in calls[0] and "betas" not in calls[0]


def test_refusal_raises_once(monkeypatch, calls):
    msg = _message("refusal", [], SimpleNamespace(category="cyber"))
    monkeypatch.setattr(llm_client, "_anthropic_client", lambda: _fake_client(msg, calls))
    with pytest.raises(llm_client.ClaudeRefusal, match="cyber"):
        llm_client.call_llm("hi", model="claude-opus-5-6")
    assert len(calls) == 1


def test_max_tokens_raises(monkeypatch, calls):
    monkeypatch.setattr(llm_client, "_anthropic_client", lambda: _fake_client(_message("max_tokens"), calls))
    with pytest.raises(RuntimeError, match="max_tokens"):
        llm_client.call_llm("hi", model="claude-opus-5-6")


def test_cli_routing_and_call(monkeypatch):
    asked = []

    class FakeJudge:
        def ask(self, system, user, output_format="text"):
            asked.append((system, user))
            return " ok \n"

    monkeypatch.setattr(llm_client, "_cli_judge", lambda name: asked.append(name) or FakeJudge())
    assert llm_client._is_cli_model("cli:claude-opus-5-6")
    assert not llm_client._is_ollama_model("cli:claude-opus-5-6")
    assert not llm_client._is_anthropic_model("cli:claude-opus-5-6")
    assert llm_client.call_llm("hello", model="cli:claude-opus-5-6") == "ok"
    assert asked[0] == "claude-opus-5-6" and asked[1][1] == "hello"
    assert llm_client.call_llm("x", model="cli:") == "ok"
    assert asked[2] == llm_client.DEFAULT_CLAUDE_MODEL
