from __future__ import annotations
import json
import os
import requests
from brand_study.llm_judges import ClaudeJudge, find_claude_binary
from geo_experiment.budget import RequestBudget, ContextOverflow, truncation_guard
from geo_experiment.hashing import request_sha, call_key
from geo_experiment.store import JsonlStore
from geo_experiment import config


class ModelGone(RuntimeError):
    pass


class OutputTruncated(ValueError):
    pass


class LLMCallStore:
    def __init__(self, path):
        self.store = JsonlStore(path)

    def call(self, model, messages, options, schema, prompt_version, sample_id, send, budget=None):
        budget = budget or RequestBudget(config.QWEN_NUM_CTX if model != config.CLAUDE else config.CLAUDE_INPUT_LIMIT)
        reserve = options.get("num_predict", 1024)
        estimated = budget.check(messages, schema, reserve)
        sha = request_sha(model, messages, options, schema, prompt_version)
        key = call_key(sha, sample_id)
        old = self.store.effective(key)
        if old and old.get("status") == "ok":
            return old
        if old and old.get("status") == "failed" and old.get("error_kind") == "OutputTruncated":
            raise OutputTruncated(old.get("error", "output_truncated"))
        try:
            raw, meta = send(model, messages, options, schema)
            if truncation_guard(meta, options.get("num_ctx", config.QWEN_NUM_CTX)):
                raise OutputTruncated("output_truncated")
            if schema is not None:
                from src.llm_client import parse_json_response
                try:
                    parsed = parse_json_response(raw)
                except ValueError as exc:
                    if model.startswith("claude") and raw.strip() and not raw.strip().endswith(("}", "]", "```")):
                        raise OutputTruncated("output_truncated: incomplete Claude JSON") from exc
                    raise
                if not isinstance(parsed, dict):
                    raise ValueError("expected a JSON object")
            row = {"key": key, "request_sha": sha, "sample_id": sample_id,
                   "status": "ok", "raw": raw, "meta": meta, "est_input_tokens": estimated,
                   "budget": budget.limit, "token_counter": budget.counter_id}
        except Exception as exc:
            previous_attempts = (old or {}).get("attempts", 0)
            truncated = isinstance(exc, OutputTruncated)
            row = {"key": key, "request_sha": sha, "sample_id": sample_id,
                   "status": "failed" if truncated and previous_attempts >= 1 else "error",
                   "error_kind": type(exc).__name__, "error": str(exc),
                   "est_input_tokens": estimated, "budget": budget.limit,
                   "token_counter": budget.counter_id}
            self.store.append(row)
            raise
        return self.store.append(row)


def ollama_send(model, messages, options, schema=None, session=None):
    session = session or requests
    base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    payload = {"model": model, "messages": messages, "stream": False, "think": False,
               "options": dict(options), "keep_alive": "30m"}
    if os.environ.get("OLLAMA_NUM_BATCH"):
        # Smaller prompt batches lower peak GPU power on a shared card. Not part of the request hash.
        payload["options"]["num_batch"] = int(os.environ["OLLAMA_NUM_BATCH"])
    if schema:
        payload["format"] = schema
    response = session.post(base + "/api/chat", json=payload, timeout=int(os.environ.get("OLLAMA_READ_TIMEOUT_S", "900")))
    if response.status_code == 404:
        raise ModelGone(model)
    if response.status_code == 400 and "think" in response.text.lower():
        payload.pop("think")
        response = session.post(base + "/api/chat", json=payload, timeout=int(os.environ.get("OLLAMA_READ_TIMEOUT_S", "900")))
    response.raise_for_status()
    data = response.json()
    return data.get("message", {}).get("content", ""), {k: data.get(k) for k in ("done_reason", "prompt_eval_count", "eval_count")}


def claude_send(judge, model, messages, options, schema=None):
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    user = "\n".join(m["content"] for m in messages if m["role"] == "user")
    return judge.ask(system, user, output_format="text"), {}


def make_claude(output_dir):
    return ClaudeJudge("geo_experiment", config.CLAUDE, find_claude_binary(),
                       limit_log=output_dir / "usage_limits.log")
