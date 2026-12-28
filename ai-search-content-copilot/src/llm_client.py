from __future__ import annotations
import json
import os
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar

_CALL_CACHE = ContextVar("call_cache", default=None)


class OllamaModelGone(RuntimeError):
    pass


@contextmanager
def use_call_cache(path):
    """Cache successful pipeline calls, including Ollama response metadata."""
    from geo_experiment.store import JsonlStore
    token = _CALL_CACHE.set(JsonlStore(path))
    try:
        yield
    finally:
        _CALL_CACHE.reset(token)


class ClaudeRefusal(RuntimeError):
    pass


DEFAULT_CLAUDE_MODEL = "claude-opus-5-6"
# Models that accept the server-side refusal fallback (`fallbacks="default"`).
_CLAUDE_FALLBACK_MODELS = ("claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-6",
                           "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1")
_ANTHROPIC_CLIENT = None


CLI_PREFIX = "cli:"
_CLI_SYSTEM = "Follow the user's instructions exactly and return only the requested output."
_CLI_JUDGES: dict = {}


def _is_anthropic_model(model: str) -> bool:
    return model.startswith("claude-")


def _is_cli_model(model: str) -> bool:
    return model.startswith(CLI_PREFIX)


def _is_ollama_model(model: str) -> bool:
    return "/" not in model and not _is_anthropic_model(model) and not _is_cli_model(model)


def _cli_judge(name: str):
    if name not in _CLI_JUDGES:
        import atexit
        from pathlib import Path
        from brand_study.llm_judges import ClaudeJudge, find_claude_binary
        log = Path(__file__).resolve().parents[1] / "outputs" / "copilot" / "claude_cli_usage_limits.log"
        judge = ClaudeJudge("copilot", name, find_claude_binary(),
                            effort=os.environ.get("CLAUDE_EFFORT", "medium"), limit_log=log)
        atexit.register(judge.close)
        _CLI_JUDGES[name] = judge
    return _CLI_JUDGES[name]


def _call_claude_cli(prompt: str, model: str) -> str:
    """Claude through the local Claude Code CLI (`claude -p`) on the user's own login, with all tools off and
    an empty working directory. For local runs only: the CLI has no max-token or temperature setting."""
    name = model[len(CLI_PREFIX):] or DEFAULT_CLAUDE_MODEL
    return _cli_judge(name).ask(_CLI_SYSTEM, prompt).strip()


def _anthropic_client():
    global _ANTHROPIC_CLIENT
    if _ANTHROPIC_CLIENT is None:
        import anthropic
        # Credentials come from ANTHROPIC_API_KEY (or an `ant auth login` profile). The SDK retries on its own.
        _ANTHROPIC_CLIENT = anthropic.Anthropic(timeout=float(os.environ.get("LLM_TIMEOUT_S", "600")))
    return _ANTHROPIC_CLIENT


def _call_anthropic(prompt: str, model: str, max_new_tokens: int) -> str:
    """Claude via the Messages API. Current Claude models reject temperature and always think, so
    temperature is not sent and max_tokens leaves room for thinking on top of the visible answer."""
    kwargs = {
        "model": model,
        "max_tokens": max_new_tokens + int(os.environ.get("CLAUDE_THINKING_HEADROOM", "8000")),
        "messages": [{"role": "user", "content": prompt}],
        "output_config": {"effort": os.environ.get("CLAUDE_EFFORT", "medium")},
    }
    if model in _CLAUDE_FALLBACK_MODELS:
        # On a safety refusal the API re-runs the request on a fallback model in the same call.
        kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    # Streaming avoids HTTP timeouts on long outputs; the SDK assembles the final message.
    with _anthropic_client().beta.messages.stream(**kwargs) as stream:
        message = stream.get_final_message()
    if message.stop_reason == "refusal":
        category = getattr(message.stop_details, "category", None) if message.stop_details else None
        raise ClaudeRefusal(f"{model} declined the request (category: {category})")
    text = "".join(block.text for block in message.content if block.type == "text").strip()
    if message.stop_reason == "max_tokens":
        raise RuntimeError(f"{model} hit max_tokens ({kwargs['max_tokens']}); raise max_new_tokens "
                           "or CLAUDE_THINKING_HEADROOM")
    return text


def _call_ollama(prompt: str, model: str, max_new_tokens: int, temperature: float) -> str:
    import requests as _req
    base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    # Use the native /api/chat endpoint so we can pass think:false.
    # Qwen3 and other reasoning models consume tokens on internal thinking before
    # writing the answer; disabling it gives faster, more predictable structured output.
    payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "think": False,
            "stream": False,
            "options": {
                "num_predict": max_new_tokens,
                "temperature": temperature,
            },
        }
    if os.environ.get("OLLAMA_NUM_CTX"):
        payload["options"]["num_ctx"] = int(os.environ["OLLAMA_NUM_CTX"])
    if os.environ.get("OLLAMA_SEED"):
        payload["options"]["seed"] = int(os.environ["OLLAMA_SEED"])
    if os.environ.get("OLLAMA_KEEP_ALIVE"):
        payload["keep_alive"] = os.environ["OLLAMA_KEEP_ALIVE"]
    cache = _CALL_CACHE.get()
    if cache is not None:
        from geo_experiment.hashing import canon_sha
        request_key = canon_sha(payload)
    if os.environ.get("OLLAMA_NUM_BATCH"):
        # Smaller prompt batches lower peak GPU power on a shared card; set after the cache key so cached
        # results stay valid.
        payload["options"]["num_batch"] = int(os.environ["OLLAMA_NUM_BATCH"])
    resp = _req.post(
        f"{base}/api/chat",
        json=payload,
        timeout=int(os.environ.get("LLM_TIMEOUT_S", "300")),
    )
    if resp.status_code == 400 and "think" in resp.text.lower():
        payload.pop("think", None)
        resp = _req.post(
            f"{base}/api/chat",
            json=payload,
            timeout=int(os.environ.get("LLM_TIMEOUT_S", "300")),
        )
    if resp.status_code == 404:
        raise OllamaModelGone(model)
    resp.raise_for_status()
    data = resp.json()
    text = data["message"]["content"].strip()
    if cache is not None:
        cache.append({"key": request_key, "status": "ok", "response": text,
                      "meta": {k: data.get(k) for k in ("done_reason", "prompt_eval_count", "eval_count")}})
    return text


def _call_huggingface(prompt: str, model: str, token: str, max_new_tokens: int, temperature: float) -> str:
    from huggingface_hub import InferenceClient
    client = InferenceClient(token=token)
    response = client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        model=model,
        max_tokens=max_new_tokens,
        temperature=temperature,
    )
    return response.choices[0].message.content.strip()


def call_llm(
    prompt: str,
    model: str | None = None,
    token: str | None = None,
    max_new_tokens: int = 2048,
    temperature: float = 0.3,
    retries: int = 3,
) -> str:
    model = model or os.environ.get("GENERATOR_MODEL", "gemma:latest")
    tok = token or os.environ.get("HF_TOKEN", "")

    cache = _CALL_CACHE.get()
    if cache is not None and _is_ollama_model(model):
        from geo_experiment.hashing import canon_sha
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
                   "think": False, "stream": False,
                   "options": {"num_predict": max_new_tokens, "temperature": temperature}}
        if os.environ.get("OLLAMA_NUM_CTX"):
            payload["options"]["num_ctx"] = int(os.environ["OLLAMA_NUM_CTX"])
        if os.environ.get("OLLAMA_SEED"):
            payload["options"]["seed"] = int(os.environ["OLLAMA_SEED"])
        if os.environ.get("OLLAMA_KEEP_ALIVE"):
            payload["keep_alive"] = os.environ["OLLAMA_KEEP_ALIVE"]
        old = cache.effective(canon_sha(payload))
        if old and old.get("status") == "ok":
            return old["response"]

    if _is_cli_model(model):
        # ClaudeJudge already waits out usage limits and retries flag problems itself.
        return _call_claude_cli(prompt, model)
    if _is_anthropic_model(model):
        # The Anthropic SDK already retries transient errors; a refusal or max_tokens stop would repeat.
        return _call_anthropic(prompt, model, max_new_tokens)

    for attempt in range(retries):
        try:
            if _is_ollama_model(model):
                return _call_ollama(prompt, model, max_new_tokens, temperature)
            else:
                return _call_huggingface(prompt, model, tok, max_new_tokens, temperature)
        except Exception as exc:
            if isinstance(exc, OllamaModelGone):
                raise
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"LLM call failed after {retries} attempts: {exc}") from exc
    return ""


def extract_json_from_response(text: str) -> str:
    """Pull the first JSON object or array out of a model response."""
    # Try fenced code block first
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        return fence.group(1).strip()

    # Find whichever comes first: [ or { — so arrays aren't eaten by object search
    pos_obj   = text.find("{")
    pos_array = text.find("[")

    if pos_obj == -1 and pos_array == -1:
        return text

    if pos_array == -1 or (pos_obj != -1 and pos_obj < pos_array):
        pairs = [("{", "}")]
    elif pos_obj == -1 or (pos_array != -1 and pos_array < pos_obj):
        pairs = [("[", "]")]
    else:
        pairs = [("{", "}")]

    for opener, closer in pairs:
        start = text.find(opener)
        if start == -1:
            continue
        depth = 0
        for i, ch in enumerate(text[start:], start):
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]

    return text


def parse_json_response(text: str) -> dict | list:
    raw = extract_json_from_response(text)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse JSON from model response: {exc}\n\nRaw:\n{raw}") from exc
