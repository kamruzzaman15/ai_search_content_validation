from __future__ import annotations
import hashlib
import json


def canon_sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode()).hexdigest()


def request_sha(model_tag, messages, gen_options, schema=None, prompt_version="v1") -> str:
    return canon_sha([model_tag, messages, gen_options, schema, prompt_version])


def call_key(sha: str, sample_id: str = "s0") -> str:
    return f"{sha}:{sample_id}"
