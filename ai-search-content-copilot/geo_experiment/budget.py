from __future__ import annotations
import math
import json
from geo_experiment.config import BYTES_PER_TOKEN_EST, BUDGET_SAFETY, QWEN_NUM_CTX

_LOCAL_TOKENIZER = None
_LOCAL_TOKENIZER_ID = None


def use_local_tokenizer(name):
    """Opt into a tokenizer already present on disk; never download one."""
    global _LOCAL_TOKENIZER, _LOCAL_TOKENIZER_ID
    from transformers import AutoTokenizer
    _LOCAL_TOKENIZER = AutoTokenizer.from_pretrained(name, local_files_only=True)
    _LOCAL_TOKENIZER_ID = name


class ContextOverflow(ValueError):
    pass


class RequestBudget:
    def __init__(self, context_limit=QWEN_NUM_CTX, bytes_per_token=BYTES_PER_TOKEN_EST):
        self.limit = math.floor(context_limit * BUDGET_SAFETY)
        self.bytes_per_token = bytes_per_token
        self.tokenizer = _LOCAL_TOKENIZER if context_limit == QWEN_NUM_CTX else None
        self.counter_id = _LOCAL_TOKENIZER_ID if self.tokenizer is not None else f"bytes:{bytes_per_token}"

    def tokens(self, value):
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(str(value), add_special_tokens=False))
        return math.ceil(len(str(value).encode("utf-8")) / self.bytes_per_token)

    def check(self, messages, schema=None, reserve=1024, evidence=None):
        count = 256 + self.tokens(messages) + self.tokens(schema or "")
        if evidence is not None and self.tokenizer is None:
            # An absence verdict requires the whole evidence window to fit.
            # Average bytes/token is not a safe upper bound for arbitrary text.
            encoded = json.dumps(evidence, ensure_ascii=False).encode("utf-8")
            count += max(0, len(encoded) - self.tokens(encoded.decode("utf-8")))
        if count + reserve > self.limit:
            raise ContextOverflow(f"request needs {count + reserve} tokens, budget {self.limit}")
        return count


def truncation_guard(meta, num_ctx=QWEN_NUM_CTX):
    prompt = meta.get("prompt_eval_count") or 0
    output = meta.get("eval_count") or 0
    return meta.get("done_reason") == "length" or (prompt and prompt + output >= num_ctx - 32)
