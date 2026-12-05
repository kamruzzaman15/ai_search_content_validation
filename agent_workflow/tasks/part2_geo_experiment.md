# Task: Part 2, can an agent rewrite improve a small business's SEO/GEO visibility without adding false claims?

## Context
The repository `ai-search-content-copilot` has two parts:
- `src/` + `app/`: the original GEO content pipeline. It runs 9 steps across 2 layers: extractor, product research, markdown writer,
  claim verifier, gap analysis, GEO simulator, visibility analyzer, revision strategy and content reviser. It works through
  `src/llm_client.py`, which calls Ollama with GENERATOR_MODEL and REVIEWER_MODEL from `.env`. It was built for **product pages**.
- `brand_study/` (Part 1): Google organic top-10 and AI Overview data for Florida coffee-shop and skincare queries
  (query sets v1 and v2, the v2 set including natural-language questions), with domains labelled big/small_local/etc. by rules and three LLM
  judges. Raw SerpApi responses are cached under `outputs/brand_study/raw/<run>/`. Part 1 found that small/local businesses hold about 31% of
  organic top-10 domains but only about 17% of AI Overview sources, and only 1–6% of the brands that AI Overviews name.

Read both parts' READMEs, `src/`, `evaluate_baseline.py`, and the `brand_study` modules (especially `collect.py`, `extract.py`,
`labeling.py`, `llm_judges.py`, `ollama_lifecycle.py`, `cache.py`) before planning.

**Part 2 question:** for small/local businesses from Part 1, does an agent rewrite (version C) of a business's own web page make it
rank higher in a realistic retrieval simulation, get cited more in generated AI answers, and score better on SEO checks than
(A) the original page and (B) a one-prompt rewrite, **without adding unsupported claims**?

## Decisions already made by the user
- **Rewriter for B and C: Gemma 4 31B** (`gemma4:31b`). In C, the existing pipeline uses Gemma for both its generator and its internal
  reviewer, so the evaluation judges stay independent.
- **Judges / answer generators:** Qwen 3.8 27B (`qwen3.8:27b`) locally, plus Claude Opus 5.5 at high effort through the Claude CLI with no tools
  (reuse the invocation, binary discovery and usage-limit waiting already in `brand_study/llm_judges.py`). Gemma never judges its own rewrites.
- Ollama models are **pulled before use and deleted after** with `brand_study/ollama_lifecycle.py`, one model at a time.
  Order the stages so each model is pulled once per full run: all Gemma rewriting first, then all Qwen work.
- Real-world publishing is out of scope. This is a controlled simulation using real Google competitors from Part 1.

## Requirements (new package `geo_experiment/` inside `ai-search-content-copilot/`, CLI `python -m geo_experiment ...`)

1. **Page selection** (`select`). From Part 1 data, choose about 30 small_local businesses (balanced coffee/skincare, mostly local queries)
   whose own website appears in Part 1 results (organic or local pack) for at least one query. Prefer ones that appeared in organic results but
   were **not** cited in that query's AI Overview. Fetch each business's page as a snapshot: HTML plus clean text via trafilatura,
   reusing the polite-fetch and public-address safeguards from `brand_study/llm_evidence.py`. Record which Part 1 queries
   it is tested on, including the paired natural-question variants when v2 data exists. Skip pages that are too thin or blocked, and log why.
   Selection must be **reproducible** (fixed seed, saved manifest) and must work on whatever Part 1 runs exist when it is run.

2. **Versions.** Each version is a structured page: `title`, `meta_description`, `h1`, section headings plus body,
   and optional schema.org `LocalBusiness` JSON-LD. Every version is rendered to HTML with **one shared neutral template**, so differences come only
   from content.
   - **A:** the original page, parsed into the same structure.
   - **B:** one prompt to Gemma: "rewrite this page to be more helpful and visible in search and AI answers; use only facts from the
     page". Fixed prompt, temperature 0.
   - **C:** the existing `src/` pipeline run on the snapshot with Gemma. Adapt it minimally for **local-business pages**
     (services, location, hours, amenities instead of product specs) behind a page-type switch. The original product-page
     behaviour must keep working. Map its output into the structured page.

3. **Mini search engine (SEO-style ranking).** For each test query, the candidate pool is the real Part 1 competitors: organic top-10 plus
   AI Overview cited pages for that query and run. Fetch and cache their text, falling back to the SerpApi title and snippet when a fetch fails.
   Insert exactly one version of the target page at a time.
   - Rank with **BM25**, **dense embeddings** (sentence-transformers, for example `BAAI/bge-base-en-v1.5`) and a **cross-encoder reranker**
     (for example `BAAI/bge-reranker-base`), on the GPU when available.
   - Report the target's rank, reciprocal rank and top-3/top-5 for each ranker.
   - **Calibration:** report how well each ranker reproduces the real Google order of the competitors (Spearman/Kendall vs SerpApi rank).
     If calibration is poor, the report must say so.

4. **Generative answer simulation (GEO).** For each query and version, give the top-5 retrieved pages (numbered, order shuffled per repeat)
   and the query to an answer model with the instruction to answer helpfully and cite sources by number. Use Qwen and Claude, with 3 repeats each.
   Metrics, following the GEO paper (Aggarwal et al., 2023):
   - target cited (yes/no) and mentioned by name (yes/no)
   - position-adjusted word count attributed to the target
   - position of first mention
   - also report when the target was not retrieved into the top 5, which means it cannot be cited

5. **SEO audit.** Lighthouse needs Node ≥ 18 and Chrome, and this machine has Node 12, so implement the Lighthouse SEO audit checks in Python on the rendered HTML:
   - title and meta description present, with sensible lengths
   - one h1 and a heading hierarchy
   - descriptive link text
   - image alt text
   - valid `LocalBusiness` JSON-LD (required and recommended properties)
   - canonical and viewport present

   Give each check a pass/fail, plus a 0–100 score. If a real `lighthouse` CLI is available, optionally run it as well. Otherwise skip it with a note.

6. **Factual accuracy.** Extract the factual claims from B and C, such as hours, prices, address, services, awards and years, and judge each one
   against the original snapshot as supported, unsupported or contradicted. Use Qwen and Claude. Report unsupported and contradicted claims per page, with examples.
   Any invented contact detail, price or hour must be flagged prominently.

7. **Analysis and report** (`report`). Make paired comparisons across pages: C vs A, C vs B and B vs A, for each metric.
   Give mean differences with bootstrap 95% CIs and a Wilcoxon signed-rank test. Split by sector and by wording type (best vs natural) where n allows.
   Write tidy CSVs and `outputs/geo_experiment/report.md`, with a clear limitations section:
   - this is a simulation, not real Google
   - there are no backlinks, reviews or authority signals
   - the sample is small
   - the judges and generators are LLMs

8. **Engineering.**
   - Cache every stage: snapshots, competitor texts, rewrites, rankings, answers and judgements. A rerun resumes and skips finished work.
   - Use one stable `--manifest` per experiment, and `--limit` / `--dry-run` for every stage.
   - Use the run order that pulls each Ollama model at most once.
   - Put new dependencies (`rank-bm25`, `sentence-transformers` and similar) in `requirements.txt`, with versions compatible with Python 3.9.
   - Keep outputs under `outputs/geo_experiment/`, ignored by Git.

9. **Docs.** Add a "Part 2: GEO rewrite experiment" section to `ai-search-content-copilot/README.md` **and** a short summary in the
   **root `README.md`**. Cover the design, the commands, the expected runtime, the GPU and disk needs, and the limitations.

10. **Tests.** Offline pytest tests with mocked Ollama, Claude CLI, HTTP and embedding models. Cover:
    - selection reproducibility
    - template rendering
    - SEO checks on fixture HTML
    - BM25 ranking on a tiny corpus
    - GEO metrics, including position-adjusted word count on a hand-computed example
    - claim-judgement aggregation
    - paired statistics
    - caching and resume

    **No network or model calls in tests.** Keep all existing tests passing.

## Constraints
- Python 3.9 compatible. Follow the code style of the existing `brand_study`. Do not break `src/` or `app/`. Run the existing tests.
- **Build and test only.** Do **not** run the full experiment, and do **not** pull Ollama models during implementation; use mocks.
  A smoke test on at most 2 pages is allowed with: page fetching, BM25, a small embedding model download, and at most 3 Claude CLI calls.
  The user's assistant runs the real experiment after Part 1's final data is collected.
- Do not modify `.env`, Part 1 data or overrides, and do not commit or push.
- Part 1 collection may be running concurrently. Do not touch `outputs/brand_study/` except to read it.
