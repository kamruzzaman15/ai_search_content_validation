from __future__ import annotations
import os
from pathlib import Path
from brand_study.config import LLM_JUDGES

OUTPUT_DIR = Path(os.environ.get("GEO_EXPERIMENT_OUTPUT_DIR", Path(__file__).resolve().parents[1] / "outputs" / "geo_experiment"))
GEMMA = os.environ.get("GEO_REWRITER_MODEL", "gemma4:31b")
# "compact" (first run): rewriters see a capped page excerpt. "preserve" (follow-up): they see the full page
# and must keep its facts and roughly its length. "additive": the original page is kept verbatim and the model only
# writes a lead summary, key facts and an FAQ around it; B uses Gemma and C uses Claude with the same prompt.
# Use a separate GEO_EXPERIMENT_OUTPUT_DIR for each mode.
REWRITE_MODE = os.environ.get("GEO_REWRITE_MODE", "compact")
# Gemma context for rewrites. Preserve mode sends the whole page and asks for a long answer, so it needs more.
REWRITE_NUM_CTX = int(os.environ.get("GEO_REWRITE_NUM_CTX", 24576 if REWRITE_MODE == "preserve" else 16384))
QWEN = LLM_JUDGES["qwen"][1]
CLAUDE = LLM_JUDGES["claude"][1]
SEED = 20261112
N_PAGES = 30
REPEATS = 3
MAX_ATTEMPTS = 3
QWEN_NUM_CTX = 16384
CLAUDE_INPUT_LIMIT = 150000
BUDGET_SAFETY = .85
BYTES_PER_TOKEN_EST = 2.5
MAX_SCAN_REQUESTS = 24
MAX_INCOMPLETE_SHARE = .2
PRIMARY_FAMILY = [f"{m}:{c}" for m, contrasts in (
    ("geo_cited_retrieved", ("C-A", "C-B", "B-A")),
    ("rank_rr_cross", ("C-A", "C-B", "B-A")),
    ("seo_score_content", ("C-A", "C-B", "B-A")),
    ("claims_n_rejected", ("C-B",))) for c in contrasts]
