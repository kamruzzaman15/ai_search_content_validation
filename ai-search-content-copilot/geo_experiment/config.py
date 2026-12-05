from __future__ import annotations
import os
from pathlib import Path
from brand_study.config import LLM_JUDGES

OUTPUT_DIR = Path(os.environ.get("GEO_EXPERIMENT_OUTPUT_DIR", Path(__file__).resolve().parents[1] / "outputs" / "geo_experiment"))
GEMMA = os.environ.get("GEO_REWRITER_MODEL", "gemma4:31b")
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
