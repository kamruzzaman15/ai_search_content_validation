# AI Search Content Copilot

> A two-layer agentic pipeline that turns any public product webpage into structured, fact-grounded, AI-search-ready content — then tests and iteratively improves it using a GEO feedback loop.

---

## What This Is

**AI Search Content Copilot** is a human-in-the-loop agentic system for product content teams. Give it any public product page URL — it extracts and structures the product knowledge, drafts a reviewable markdown content file, audits every claim for factual support, and then runs a second optimization layer that simulates how generative AI search systems would represent the content and applies targeted revisions to improve coverage.

The app opens in **Add-only** mode (the default): it keeps the original page word for word and adds a summary, key facts and an FAQ built only from page facts, then audits every added claim. Two rewrite modes remain for comparison: a **Sequential** pipeline (two separate stages you control) and a **LangGraph** pipeline (one end-to-end run with an automatic iterative refinement loop).

The core principle: **the goal is not to game AI search rankings. The goal is to build content that is more explicit, structured, grounded, and measurable** — so that when AI systems encounter it, they can represent the product accurately.

---

## Demo

```
Input:  Any public product or business page URL
Output (Add-only, default): the original page plus fact-checked additions,
        a claim audit of the additions, and simulated AI-search coverage
        before vs after, in 5 tabs
Output (Sequential / LangGraph): 13-tab Streamlit UI with structured facts,
        markdown draft, claim audit, content gaps, GEO coverage scores,
        revised content, baseline comparison, and multi-product history
```

---

## Add-only Mode (default)

Our own experiments decided the default. In the 30-page GEO experiment (Part 2, below), rewriting pages raised SEO audit scores but **lowered** how often simulated AI answers cited them (A 76% → C 45%), and the rewrites invented facts. Keeping the original page and only adding to it was the one variant with no visibility loss (A 76%, Claude additions 82%; not significant). So the app now does that by default:

1. **Extract** the page (`src/webpage_extractor.py`).
2. **Add** (`src/agents/additive_enhancer_agent.py`): one call writes a name, title tag, meta description, a 2–4 sentence summary, up to 8 key facts and a 3–6 question FAQ, using only facts on the page (and any internal notes you paste).
3. **Number check**: a deterministic gate (the same one as the Part 2 additive run) drops any added sentence whose numbers — prices, doses, hours, phone numbers, years — do not appear on the page.
4. **Audit**: the claim verifier checks every added claim against the original page.
5. **Simulate**: six customer questions are answered from the original page and from the enhanced page, with a 0–10 coverage score each. The score is self-assessed by the answering model, so it is a rough internal signal.

The result is the untouched original page with the additions on top, downloadable as Markdown. A live run with the Claude CLI backend on a saved coffee-shop page (549 words): 8 key facts and 6 FAQ answers were added; the number check removed nothing; the audit found 22 of 23 added claims supported and 0 unsupported; simulated coverage went from 7.3 to 7.5. That is one page, not an evaluation.

---

## Architecture

### Two pipeline modes

```
┌─────────────────────────────────────────────────────────────────────┐
│  SEQUENTIAL MODE                                                      │
│  Button 1 → Layer 1   Button 2 → Layer 2 (optional, one pass)       │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  LANGGRAPH MODE                                                       │
│  One button → both layers, automatic iterative loop                  │
│                                                                       │
│  simulate_geo ──▶ should_continue? ──▶ "revise"                      │
│       ▲                    │               │                          │
│       │                    ▼               ▼                          │
│       │                  "end"     analyze_visibility                 │
│       │                    │               │                          │
│       │                   END      select_strategies                  │
│       │                                    │                          │
│       └────────────── revise_content ◀─────┘                         │
│                                                                       │
│  Stops when: max_iterations OR coverage_threshold OR plateau          │
└─────────────────────────────────────────────────────────────────────┘
```

### Full pipeline — 9 agents across 2 layers

```
Product URL
    │
    ▼
[1] Webpage Extractor
    requests + BeautifulSoup + trafilatura
    Playwright fallback for JS-heavy pages
    → Evidence Bundle JSON
    │
    ▼
[2] Product Research Agent          qwen2.5:latest
    Extracts structured facts from evidence only
    Attaches source quotes to every point
    → product_facts.json
    │
    ▼
[3] Markdown Writer Agent           qwen2.5:latest
    Writes 8-section markdown from facts only
    Cannot invent claims not present in facts
    → product_context.md
    │
    ▼
[4] Claim Verifier Agent            llama3.1:8b-instruct-q4_K_M
    Independent model audits every claim
    Labels: supported / partially_supported /
            unsupported / needs_internal_confirmation
    → claim_audit.json
    │
    ▼
[5] Gap Analysis Agent              qwen2.5:latest
    Identifies missing info and unclear claims
    Generates expert interview questions
    → content_gaps.json + inventory_row.json

    ── Layer 2 begins ──────────────────────────────────────────────

    ▼
[6] GEO Simulator                   qwen2.5:latest
    Simulates RAG-style answers to eval questions
    using only the markdown as context (0–10 score)
    → sim_results (before)
    │
    ▼
[7] Visibility Analyzer             qwen2.5:latest
    Compares simulated answers to full product facts
    Types: missing_fact / weak_coverage /
           ambiguous_claim / no_differentiator / poor_structure
    → visibility_gaps (prioritized)
    │
    ▼
[8] Revision Strategy Selector      qwen2.5:latest
    Picks content-specific strategies per gap:
    add_specificity / surface_differentiators /
    add_faq / clarify_ambiguous /
    improve_use_case_depth / consolidate_evidence /
    add_structured_summary
    → selected_strategies
    │
    ▼
[9] Content Reviser                 qwen2.5:latest
    Applies strategies → improved markdown
    Strictly evidence-grounded, cannot invent claims
    → revised_markdown
    │
    ▼
    simulate_geo again → check stopping conditions → loop or END
```

---

## Two-Model Design

| Model | Role | Why |
|---|---|---|
| `qwen2.5:latest` | Generator / Writer / Analyzer | Strong instruction following; handles all production and analysis steps |
| `llama3.1:8b-instruct-q4_K_M` | Independent Reviewer | Different model for claim auditing prevents self-confirmation bias |

Both run locally via **Ollama** with `think: false` passed through the native `/api/chat` endpoint for fast, deterministic structured output. A Hugging Face Inference API backend is also supported. A **Claude API** backend (any `claude-*` model ID, default `claude-opus-5-6`) runs the same pipeline with no GPU, and a **Claude CLI** backend (`cli:` prefix) runs it through the local Claude Code CLI.

---

## Agent Communication

Agents communicate through **direct Python function calls orchestrated by the Streamlit app** (Sequential mode) or **LangGraph state passing** (LangGraph mode).

There is no message bus, shared memory system, or inter-agent HTTP protocol. Each agent's output is a Pydantic-validated model passed directly as input to the next step.

In LangGraph mode, state is a typed `GEOState` dict that flows through the graph. The `coverage_history` field uses `Annotated[list, operator.add]` so each simulation appends its score automatically — the loop's history builds up across iterations without manual accumulation.

### LangGraph stopping conditions

The loop exits when **any one** of these fires:

```python
if iteration >= max_iterations:       return "end"   # hard stop (default: 3)
if coverage_history[-1] >= threshold: return "end"   # target reached (default: 7.5/10)
if improvement < min_improvement:     return "end"   # plateau (default: 0.5 pts)
return "revise"                                       # loop back
```

---

## Why Not One-Shot?

A naive approach sends page text directly to an LLM and asks it to write markdown. This project deliberately rejects that:

| Problem with one-shot | How this system solves it |
|---|---|
| No transparency — where did facts come from? | Evidence bundle keeps all source quotes; every extracted fact has an attached snippet |
| Hallucination risk | Research agent instructed to return empty rather than invent; claim verifier catches anything that slips through |
| No claim accountability | Independent reviewer model (llama3.1) audits every non-trivial claim |
| No structure enforcement | Pydantic schemas validate all outputs |
| Hard to evaluate | Automated quality checks + one-shot baseline comparison built in |
| No iterative improvement | LangGraph feedback loop revises content until coverage plateaus |

**Measured result on tested product pages:**
- One-shot LLM: ~37% unsupported claims
- Agentic pipeline: ~0% unsupported claims

---

## Streamlit UI — 13 Tabs

Select **Sequential** or **LangGraph** at the top of the sidebar. Works with any public product URL.

| Tab | Contents |
|---|---|
| Extracted Evidence | Evidence bundle: paragraphs, bullets, headings, tables, JSON-LD |
| Product Facts | Structured facts JSON with source quotes per point |
| Markdown Draft | Side-by-side preview and raw markdown |
| Claim Audit | Per-claim status, risk level, recommended action, progress bar |
| Content Gaps | Missing sections, unclear claims, expert interview questions |
| Inventory Row | One-row tracking record: file status, claim review status, next step |
| Evaluation Questions | 8 auto-generated product questions for downstream testing |
| **GEO Simulation** | **Per-question before/after coverage score table + side-by-side simulated answers** |
| Visibility Gaps | Typed, prioritized gaps with the question that exposed each one |
| Revision Strategies | Selected strategies with specific instructions |
| Revised Content | Improved markdown + full GEO report JSON download |
| **Baseline Comparison** | **One-shot LLM vs agentic pipeline: summary table, winner-by-metric, claim-level icons** |
| **Product History** | **Multi-product comparison table accumulated across runs, CSV download** |

### LangGraph-specific sidebar settings

When **LangGraph** mode is selected, three sliders appear:

| Setting | Default | Effect |
|---|---|---|
| Max revision iterations | 3 | Hard stop on the refinement loop |
| Coverage threshold | 7.5 / 10 | Stop early if avg score reaches this |
| Min improvement | 0.5 pts | Stop if last cycle gained less than this (plateau) |

---

## Evaluation Framework

### CLI — automated quality checks

```bash
python3 evaluate.py "<product_url>"
```

| Check | Target |
|---|---|
| Schema validity | All required fields populated |
| Field coverage | Ingredients, differentiators, use cases, philosophy found |
| Evidence grounding | ≥ 70% of facts have source quotes |
| Claim audit sanity | Supported ≥ 60%, unsupported ≤ 20% |

### CLI — baseline comparison

```bash
python3 evaluate_baseline.py "<product_url>"
```

Runs one-shot LLM and full agentic pipeline on the same URL, scores both with the reviewer model, prints a side-by-side table, and saves all outputs to `outputs/eval/`.

### In-app — three comparison views

**GEO Simulation tab (before vs after revision)**
- Coverage score (0–10) per question, before and after
- Delta column shows which questions improved
- Facts missed before vs after per question
- Side-by-side simulated answers

**Baseline Comparison tab (one-shot vs agentic)**
- Summary table: sections found, word count, supported %, unsupported %
- Winner-by-metric breakdown
- Claim-level icons side by side (✅ ⚠️ ❌)

**Product History tab (multi-product)**
- One row per completed run, accumulated in session
- GEO before/after columns auto-fill when GEO loop is run
- CSV download

> **Honest limitation on GEO scores:** Coverage scores are self-assessed by the same LLM performing the simulation. This is an internal proxy metric, not a live test against Google AI Overviews, ChatGPT, or Perplexity. The before/after delta is meaningful as a relative comparison. External validation requires testing against real search systems.

---

## Repository Structure

```
ai-search-content-copilot/
│
├── app/
│   └── streamlit_app.py              — Streamlit UI (13 tabs, Sequential + LangGraph modes)
│
├── src/
│   ├── webpage_extractor.py          — HTML fetch, BeautifulSoup, evidence bundle builder
│   ├── llm_client.py                 — Ollama (/api/chat) + HuggingFace router with retry
│   ├── schemas.py                    — All Pydantic models (Layer 1 + Layer 2)
│   ├── pipeline_state.py             — GEOState TypedDict for LangGraph
│   ├── pipeline_langgraph.py         — LangGraph graph: nodes, conditional edge, compiled graph
│   └── agents/
│       ├── product_research_agent.py     — Layer 1: extracts structured facts
│       ├── markdown_writer_agent.py      — Layer 1: writes 8-section markdown
│       ├── claim_verifier_agent.py       — Layer 1: audits claims (reviewer model)
│       ├── gap_analysis_agent.py         — Layer 1: finds gaps, generates expert questions
│       ├── geo_simulator_agent.py        — Layer 2: RAG simulation per eval question
│       ├── visibility_analyzer_agent.py  — Layer 2: identifies typed, prioritized gaps
│       ├── revision_strategy_agent.py    — Layer 2: selects content-specific strategies
│       ├── content_reviser_agent.py      — Layer 2: applies strategies, evidence-grounded
│       └── additive_enhancer_agent.py    — Add-only mode: summary, key facts, FAQ from page facts + number check
│
├── brand_study/                      — Part 1: brand visibility study (Google organic vs AI Overviews)
│   ├── collect.py / serpapi_client.py    — SerpApi collection with cache and budget guard
│   ├── extract.py / labeling.py          — Brand/domain extraction and big-vs-small labeling
│   ├── analyze.py / report.py            — Tidy CSVs and report.md
│   ├── ollama_lifecycle.py               — Pull → use → delete helper for Ollama models
│   └── data/                             — Query set, brand rules, label overrides
│
├── geo_experiment/                   — Part 2: A/B/C GEO rewrite experiment (mini search engine, answer simulation, SEO audit, fact check)
│   ├── select.py / competitors.py        — Pick small businesses from Part 1; fetch their real competitors
│   ├── rewrite.py / render.py            — B (one prompt) and C (agent pipeline) rewrites; same HTML template for A/B/C
│   ├── rank.py / geo.py                  — BM25, dense and cross-encoder ranking; Qwen/Claude answers and GEO metrics
│   ├── seo.py / claims.py                — Python SEO audit; claim extraction and fact check
│   └── analysis.py / report.py           — Paired comparisons, bootstrap CIs, Wilcoxon + Holm
│
├── tests/test_brand_study/           — Offline tests with mocked SerpApi responses
├── tests/test_geo_experiment/        — Offline tests for Part 2 (mocked models)
│
├── evaluate.py                       — CLI: automated quality checks
├── evaluate_baseline.py              — CLI: one-shot vs agentic comparison
│
├── outputs/
│   ├── eval/                         — Saved markdown and audit files from CLI runs
│   ├── brand_study/                  — SerpApi cache and study results (not committed)
│   └── geo_experiment/               — Part 2 snapshots, rewrites, rankings and report (not committed)
│
├── .env                              — Model config (Ollama URL + model names) and SERPAPI_API_KEY
├── .env.example
└── requirements.txt
```

---

## Setup

### Prerequisites

- Python 3.9+
- [Ollama](https://ollama.ai) installed and running

### Pull the models

```bash
ollama pull qwen2.5:latest
ollama pull llama3.1:8b-instruct-q4_K_M
```

### Install Python dependencies

```bash
pip install -r requirements.txt
```

### Configure `.env`

```bash
OLLAMA_BASE_URL=http://localhost:11434
GENERATOR_MODEL=qwen2.5:latest
REVIEWER_MODEL=llama3.1:8b-instruct-q4_K_M
HF_TOKEN=          # only needed for Hugging Face backend
ANTHROPIC_API_KEY= # only needed for the Claude API backend (or use `ant auth login`)
SERPAPI_API_KEY=   # only needed for the brand visibility study (see below)
```

### Run the app

```bash
python3 -m streamlit run app/streamlit_app.py --server.port 8501 --server.headless true
```

Open **http://localhost:8501** in your browser.

### Claude API backend (no GPU)

Choose **Claude API** under *Model Backend* in the sidebar, or set a `claude-*` model in `.env`:

```bash
GENERATOR_MODEL=claude-opus-5-6
REVIEWER_MODEL=claude-opus-5-6
ANTHROPIC_API_KEY=   # or: ant auth login, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

- Calls go through the official `anthropic` SDK (`src/llm_client.py`). Any model ID starting with `claude-` is routed there; other IDs keep the Ollama / Hugging Face routing.
- Current Claude models always think and reject `temperature`, so the agents' temperature is not sent. `max_tokens` is the agent's limit plus `CLAUDE_THINKING_HEADROOM` (default 8000) for thinking. `CLAUDE_EFFORT` sets the effort level (default `medium`).
- Safety refusals use the server-side fallback (`fallbacks="default"`) on models that support it. A refusal that remains, or a `max_tokens` stop, raises an error instead of returning partial text.
- Claude Opus 5.6 requires 30-day data retention on the Anthropic organization; use `claude-opus-5-5` under zero data retention.

### Claude CLI backend (local, uses your Claude login)

Choose **Claude CLI (local)** in the sidebar, or prefix the model with `cli:` in `.env` (`GENERATOR_MODEL=cli:claude-opus-5-6`). Each call runs `claude -p` through the same `ClaudeJudge` wrapper the brand study uses: all tools off, an empty working directory outside the repo, and automatic waits when the subscription's usage limit is hit (logged to `outputs/copilot/claude_cli_usage_limits.log`). `CLAUDE_EFFORT` applies here too.

- **Setup:** run `claude` once and log in with `/login`. The binary is found on `PATH`, at `CLAUDE_BIN`, or in the VS Code extension folder.
- **Speed:** about 2 s for a trivial prompt and about 10 s for one research-agent call on a real page, since every call starts a CLI process.
- **Local use only.** It runs under your personal Claude login, so it is for development and experiments on your own machine, not for a deployed app that serves other people. Use the Claude API backend for that.

> **Remote server via VSCode:** forward port 8501 in the Ports tab, then open http://localhost:8501 locally.

> **Keep alive across disconnects:**
> ```bash
> tmux new -s copilot
> python3 -m streamlit run app/streamlit_app.py --server.port 8501 --server.headless true
> # Ctrl+B then D to detach
> # tmux attach -t copilot to return
> ```

### Run CLI evaluation

```bash
python3 evaluate.py "https://example.com/products/my-product"
python3 evaluate_baseline.py "https://example.com/products/my-product"
```

---

## Pydantic Schemas

### Layer 1

| Schema | Purpose |
|---|---|
| `EvidenceBundle` | Structured webpage extraction output |
| `ProductFacts` | Structured product knowledge with evidence quotes |
| `ClaimAudit` | Per-claim audit with status, risk, and recommended action |
| `ContentGaps` | Missing sections, unclear claims, expert questions |
| `InventoryRow` | One-row content tracking record per product |
| `EvaluationQuestions` | Auto-generated question set for downstream testing |

### Layer 2

| Schema | Purpose |
|---|---|
| `GEOSimResult` | Simulated answer per question with coverage score and facts surfaced/missed |
| `VisibilityGap` | One typed, prioritized content gap identified from simulation results |
| `RevisionStrategy` | One targeted revision with a concrete instruction for the writer |
| `GEOFeedbackReport` | Full Layer 2 output: sim results before/after, gaps, strategies, revised markdown |

### LangGraph

| Schema | Purpose |
|---|---|
| `GEOState` | TypedDict passed through all graph nodes; `coverage_history` uses `operator.add` for automatic list accumulation across iterations |

---

## Research Foundation

| Paper | Connection to this project |
|---|---|
| **GEO** (Aggarwal et al.) | Framework for measuring content visibility in generative engines; motivation for the evaluation design |
| **AutoGEO** | LLMs learning generative engine preferences; the revision strategy taxonomy (add_specificity, add_faq, surface_differentiators, etc.) is directly inspired by AutoGEO's strategy inventory |
| **AgenticGEO** | Adaptive multi-step optimization with feedback-driven refinement; the LangGraph iterative loop architecture mirrors this design |
| **SAGEO Arena** | Full-pipeline evaluation (retrieval + reranking + generation); influenced the decision to simulate complete RAG-style answers rather than just scoring text quality |

---

## Responsible Use

Hard constraints baked into every agent:

1. Agents extract **only from provided evidence** — they cannot invent claims
2. A **separate reviewer model** (llama3.1) audits every non-trivial claim independently
3. Uncertain or unverifiable claims are **escalated, not smoothed over**
4. The content reviser is **explicitly forbidden** from adding claims not already in the product facts
5. The gap analysis generates **questions for human experts** — it does not fill gaps with guesses
6. Coverage scores are presented as **internal proxies**, not real-world ranking signals

---

## Example Results

Tested on a Life's Abundance canned cat food product page:

| System | Sections Found | Supported Claims | Unsupported Claims |
|---|---|---|---|
| One-shot LLM | 8/8 | 63.2% | 36.8% |
| Agentic Pipeline | 8/8 | **81.8%** | **0.0%** |

LangGraph run on same page:

| Metric | Value |
|---|---|
| GEO coverage before revision | 7.12 / 10 |
| GEO coverage after 1 revision cycle | 7.25 / 10 |
| Loop exit reason | Plateau detected (improvement 0.13 < threshold 0.5) |

---

## Brand Visibility Study (Part 1)

A self-contained study module in `brand_study/`, separate from the GEO pipeline in `src/`. It asks one question:
**are small/local businesses less visible than big brands in Google's organic top 10 and in Google AI Overviews?**
It covers two sectors (coffee shops, skincare) and one location (Florida, US). The only data source is Google
results through [SerpApi](https://serpapi.com): the organic top 10, the AI Overview (AIO) and, for description
only, the local pack.

### Results (v2 query set, 2 runs, collected 2026-11-12/13)

Labels: 766 of 879 LLM-judged items were unanimous (87%) and used; the 113 others stay unlabeled (about 7% of report
items), so small-business shares are lower bounds. Full tables: `outputs/brand_study/results_v2/report.md` (v1:
`results/report.md`); both are git-ignored and regenerated by `analyze`.

| Share of… | Organic top 10 | AIO cited sources | Businesses named in AIO text |
|---|---|---|---|
| Small/local | 21–23% | 13–15% | 3–5% |
| Big brand | 4–5% | 5% | 65–68% |
| Marketplace/retailer | 5–6% | 13–15% | 8–10% |

- AIO rate 86–88% (100% of broad queries, 71–76% of local ones).
- Natural-language questions always got an AIO (100% vs 79% for paired "best …" queries in v2_run1, +21 pp,
  95% CI [+7.5, +34.6]); they did not significantly change small/local shares.
- 43–81% of AIO sources also appear in the organic top 10; run-to-run Jaccard is 0.28–0.46 for AIO sources and
  0.21–0.39 for organic domains.
- The local pack (95–96% of local queries) is about 80% small/local businesses.
- v1 (50 queries, 2026-11-11) shows the same pattern: small/local 28–30% organic, 15–16% AIO sources, 1–6% of named businesses.

### Design

| Step | Module | What it does |
|---|---|---|
| Queries | `data/queries_v1.csv`, `data/queries_v2.csv`, `queries.py` | v1: 50 versioned queries (25 coffee, 25 skincare), broad and Florida-local, over Miami, Tampa, Orlando, Jacksonville, St. Petersburg and Fort Lauderdale. v2: the same 50 rows unchanged plus 50 wording variants (see [Query wording (v2)](#query-wording-v2)), with the columns `wording_type` (`best`, `natural_question`, `price`, `specific_need`, `advice`, `other`) and `pair_id`. Broad queries use `location=Florida,United States`, and local queries use the city. Ids are never reused: if a query's text changes, it gets a new id |
| Run manifest | `runs.py`, `outputs/brand_study/run_manifest.json` | Records which query file each run was collected with (also stamped into every cached `_meta`). `collect` refuses to continue a run with a different query set; run1/run2, collected before the manifest existed, are inferred as v1 when every cached query matches it |
| Collection | `collect.py`, `serpapi_client.py`, `cache.py`, `budget.py` | `engine=google`, `gl=us`, `hl=en`, desktop, `no_cache=true`. When the AIO comes back only as a `page_token`, the `google_ai_overview` follow-up is made immediately, because the token expires within about a minute. Every raw response is cached under `outputs/brand_study/raw/<run>/` |
| Extraction | `extract.py`, `domains.py`, `entities.py` | Organic domains with rank, AIO cited sources, AIO brand mentions and local-pack places. Domains are normalised (`www.`/`m.` stripped, Google redirects unwrapped, hosting-platform subdomains such as `*.square.site` kept whole) |
| Labeling | `labeling.py`, `data/brand_rules_v1.csv`, `data/label_overrides.csv` | Transparent rules plus your overrides |
| LLM labeling (optional) | `llm_evidence.py`, `llm_judges.py`, `llm_aggregate.py`, `llm_validation.py`, `data/llm_label_overrides.csv` (generated) | Three independent LLM judges label what the rules leave `unknown`. Only unanimous labels are used, disagreements go to you, and a blinded human sample measures the judges' accuracy and big-brand bias (see [LLM labeling](#llm-labeling-optional-after-the-last-collection-run)) |
| Analysis | `analyze.py`, `wording.py`, `report.py` | Tidy CSVs plus `report.md` in `outputs/brand_study/results/` (or `--out-dir`), including the "Does wording matter?" section |

SerpApi field names and billing facts, with sources, are recorded in `brand_study/SERPAPI_NOTES.md`.

### Categories and the big-vs-small test

| Category | Meaning |
|---|---|
| `big_brand` | National or global chains and brands, including national service chains |
| `small_local` | Small or independent businesses. For local queries: independent local businesses, including Florida-only chains. For broad product queries: small or independent brands |
| `marketplace_retailer` | Amazon, Walmart, Target, Sephora, Ulta, CVS, delivery apps, Google Shopping panels cited by AIOs (`shopping.google.com`) and similar |
| `directory_media_other` | Yelp, Tripadvisor, Reddit, social media, publishers, `.gov`/`.edu` |
| `not_a_brand` | Ingredients and attributes (retinol, wifi, ...). Excluded from headline numbers |
| `unknown` | Not labeled yet. Never silently counted as small: it appears in the bounds and the unresolved share |

A brand or business is `big_brand` if **any** of these holds, and `small_local` only if none does:
**(a) ownership:** it is majority-owned by a public company or a multinational group;
**(b) distribution:** it is sold nationally through major US retailers;
**(c) footprint:** it has locations in several US states or franchises nationally.
Each seeded `big_brand` rule records which criterion applies in its `basis` column.

Label precedence: override → exact domain rule → parent-domain rule → name rule → hosting-platform heuristic
(`small_local`) → `.gov`/`.edu` (`directory_media_other`) → LLM label (optional, only for rows still unknown after
every rule and override path) → `unknown`. Brand names that are also common words
have an `ambiguous` mode in the rule file:
- `case`: case-sensitive match ("The Ordinary" matches, "an ordinary moisturizer" does not);
- `case_mid`: case-sensitive, and not at the start of a sentence, list item, heading or cell ("sold at Target" matches, "Target dark spots" does not);
- `candidate`: produces an unconfirmed candidate only (a lone "illy"). Only an override can confirm it.

An AIO mention is *confirmed* by a dictionary match, by a name rule or override, or by matching a local-pack
business for the same query (`local_pack_name`). Unconfirmed candidates are left out of the point estimate but
are counted in the bounds.

### Query wording (v2)

38 of the 50 v1 queries start with "best", which may favour well-known brands. Query set v2
(`data/queries_v2.csv`, 100 rows) tests whether **question wording** changes which businesses appear, while keeping
the topic fixed:

- **38 natural-language questions**, one per v1 "best …" query, with the same topic, sector, city and query type
  (`pair_id` points to the v1 id). Examples: "best coffee shop in Tampa" → "where can I get good coffee in Tampa?";
  "best moisturizer for oily skin" → "what moisturizer should I use if my skin gets oily?". No brand names, and each
  local question names its city, so the location is the same as its partner's (broad → Florida, local → city).
- **12 other wordings** across sectors and broad/local: price ("affordable …", "… under $20"), specific need
  ("… for sensitive skin", "… with outdoor seating") and advice ("how to choose …"). These are not topic-matched.
- The 50 v1 rows are unchanged (same ids) and tagged `best`, `specific_need` or `other`. `queries_v1.csv` stays as it
  is, so run1/run2 remain reproducible. `check-queries` validates the tags: allowed types, `best` exactly when the
  text starts with "best ", every `pair_id` points to a `best` query with the same sector, city and query type, each
  best query has at most one natural partner, and no normalised duplicates.

**Collection.** The whole v2 set is collected in two new runs, `v2_run1` and `v2_run2` (≥ 12 h apart). Within a run,
each natural question is searched right after its best partner, so both members of a pair are collected seconds
apart; the plan warns if a selection or a budget stop splits a pair, and the report shows the gap. run1/run2 are not
re-collected.

**Analysis.** The report's "Does wording matter?" section shows (1) visibility by `wording_type`: small/local vs big
shares on organic results, AIO sources and AIO mentions, plus the AIO rate, and the same for best and natural
questions split by sector and by query type; (2) a **paired comparison** inside each run: per pair, natural − best
for the small/local share on each surface (same per-query statistic as the headline tables) and for AIO shown, then
the mean difference with a paired-t 95% CI over pairs, sign counts and n. AIO surfaces need an AI Overview on both
sides, so n is smaller there. With both v2 runs, a pooled row averages each pair over the runs first, so a pair counts
once. Splits with fewer than 8 pairs show means only. A v1-only report still shows the by-wording table (best vs
other) and says that there are no pairs.

### Setup

```bash
pip install -r requirements.txt -r requirements-dev.txt
# put SERPAPI_API_KEY=... in .env or the shell; the key is never printed, logged or cached
python -m pytest tests -q      # offline; no network is used in the tests
```

### Steps

All commands run from `ai-search-content-copilot/`.

1. `python -m brand_study check-queries`: validates the query file and prints counts.
2. `python -m brand_study account`: shows the remaining searches (free Account API).
3. `python -m brand_study collect --run run1 --dry-run`: shows the plan, the study total so far, the cap and the estimate. Spends nothing.
4. `python -m brand_study collect --run run1`: asks for confirmation, then collects. Add `--yes` for non-interactive use.
5. At least 12–24 h later: `python -m brand_study collect --run run2`. It refuses to start within 12 h of run1 unless you pass `--force-spacing`.
6. Optional, after the **last** collection run: label the remaining unknowns with three LLM judges (see [LLM labeling](#llm-labeling-optional-after-the-last-collection-run)).
7. `python -m brand_study analyze`. The first pass is a **labeling pass**, so expect a PROVISIONAL banner.
8. Open `outputs/brand_study/results/labels_to_review.csv`. Copy the corrections you agree with into `brand_study/data/label_overrides.csv` (`key_type,key,category,note`). Suggestions (`small_local` for local-pack websites and names, `not_a_brand` for ingredient-like headings) are never applied automatically. An AIO product name (for example "Minimalist 10% Vitamin B5 Gel Face Moisturizer") appears under its full normalised key. Either override that key, or add a `name` rule for the brand to `brand_rules_v1.csv`, so that every product from that brand is matched.
9. Re-run `analyze` until the banner clears or the bounds are tight enough.
10. `python -m brand_study scan-leaks`: checks the output folder for the API key. It prints file names and a count only.

**Query wording runs (v2).** The query file is chosen per run: `--queries v1`, `v2` or a path. Without `--queries`,
`collect` uses the file recorded for the run, else v2 for `v2_*` runs and v1 for the rest. The first search of a run
records its query file in `outputs/brand_study/run_manifest.json`; a later `collect` of that run with another query
set is refused (exit 3, also in a dry run, before any search), for example `collect --run run1 --queries v2`.

```bash
python -m brand_study check-queries --queries v2             # 100 queries, wording counts, 38 pairs (0 searches)
python -m brand_study collect --run v2_run1 --dry-run        # ≤ 210 planned
python -m brand_study collect --run v2_run1                  # query file recorded automatically
# ≥ 12 h later (refused earlier without --force-spacing)
python -m brand_study collect --run v2_run2
python -m brand_study llm-label --runs run1,run2,v2_run1,v2_run2 --judge-new-only --fetch-only
python -m brand_study llm-label --runs run1,run2,v2_run1,v2_run2 --judge-new-only --dry-run
python -m brand_study llm-label --runs run1,run2,v2_run1,v2_run2 --judge-new-only
python -m brand_study analyze                                         # v1 report (results/)
python -m brand_study analyze --runs v2_run1,v2_run2 --out-dir outputs/brand_study/results_v2
```

`analyze`, `llm-label` and `llm-sample` load each run's own query file, so one command can cover v1 and v2 runs.

Useful `collect` options: `--sector`, `--query-ids a,b`, `--limit N`, `--max-new N` (hard limit for this
invocation), `--retries` (default 1), `--retry-failed-aio --query-ids ...` (re-requests cached searches whose AIO
follow-up failed, and moves the old files to `_superseded/`).

### Cost in SerpApi searches

| What | SerpApi searches |
|---|---|
| Account API, `--dry-run`, `analyze`, `check-queries`, `scan-leaks` | 0 |
| Each v1 run (run1, run2) | 50 main searches plus at most 50 AIO follow-ups. The guard plans for this plus 10 retry headroom (≤ 110) |
| Each v2 run (v2_run1, v2_run2) | 100 main searches plus at most 100 follow-ups plus 10 headroom (≤ 210 planned; about 220 with extra retries) |
| Full study (2 v1 + 2 v2 runs) | ≤ 220 for the v1 runs plus ≤ about 420 for the v2 runs, plus smoke tests, against a study-wide cap of 800 |
| `--retry-failed-aio` | ≤ 2 attempts per main search and ≤ 2 per follow-up for each listed query, within the same cap |
| Smoke test | ≤ 4 (`--max-new 4 --retries 0`) |
| Hard guarantee | Ledger attempts never exceed `--study-cap` or the account's remaining searches |

How the budget works:
- `--study-cap` (default 800, env `BRAND_STUDY_CAP`) covers the **whole study**: every run, including smoke tests and earlier invocations. It is counted from `outputs/brand_study/ledger.jsonl`, which has one line per HTTP attempt. Every attempt counts as spent, even when SerpApi probably did not bill it.
- Before collecting, the free Account API is called. A run is refused if the estimate is above the cap or above the remaining searches. During the run, each attempt is charged before it is sent, and a main search starts only if one search is left over for its possible follow-up.
- A cached `(run, query, request)` is never re-requested. Failed main searches are not cached, so they can be retried. Failed AIO follow-ups *are* cached as failures, because their token has already expired.
- After a run, the summary shows logical requests, attempts, retries and the Account API usage delta.

### Outputs

`outputs/brand_study/results/` holds `query_status.csv`, `organic_results.csv`, `aio_references.csv`,
`aio_mentions.csv`, `local_pack.csv`, `summary_by_segment.csv` (long format, with `bound_low`, `bound_high`,
`unresolved_share` and `provisional`), `overlap_by_query.csv`, `stability_by_query.csv` (Jaccard run1 vs run2),
`labels_to_review.csv` and `report.md`. The wording analysis adds `summary_by_wording.csv` (same long format plus
`wording_type`), `wording_pairs.csv` (one row per run × pair: best and natural values and the difference for each
metric, and the gap in minutes) and `wording_paired_summary.csv` (mean difference, 95% CI, sign counts and n per run,
scope and metric). `query_status.csv` has `wording_type`, `pair_id` and `queries_file` columns. The run manifest is
`outputs/brand_study/run_manifest.json`. `analyze --out-dir DIR` writes all of these to DIR instead of `results/`.
Everything under `outputs/brand_study/` is ignored by Git.
The optional LLM step adds `llm_disagreements.csv`, `llm_validation_sample.csv`, `llm_validation.md` and
`llm_validation_overrides_snippet.csv` to `results/`, its cache under `outputs/brand_study/llm_labels/`, and the
generated `brand_study/data/llm_label_overrides.csv` (tracked, so the labels used are reviewable).

### Limitations

- **Observational only:** one geography, specific points in time, SerpApi's simulated location and device, and no login or personalisation. AI Overviews are non-deterministic, and cells are small (10–25 queries), so CIs are wide.
- Domain-level labels undercount small businesses, which appear mostly inside directories, listicles and the local pack. Cited pages are not scraped.
- Before labels are reviewed, the small-business share of AIO mentions is biased down. The bounds show how far it could move, and the upper bound is loose.
- Social profiles are labeled as directories, even when they belong to a small business.
- Mention detection is dictionary-based plus list-title candidates.
- Optional LLM labels can share the LLMs' preference for global brands over local ones. Their accuracy and the bias test rest on a small blinded human sample (default 50 items), so the confidence intervals are wide. See [LLM labeling](#llm-labeling-optional-after-the-last-collection-run).
- **Wording (v2):** v2 runs are collected days after the v1 runs, so v1-vs-v2 comparisons mix wording with time effects. The paired comparison inside each v2 run (both members collected seconds apart) does not have this problem.
- Wording cells are small: at most 38 pairs per run, and fewer on the AIO surfaces. Price, specific-need and advice wordings are not topic-matched and have 4–6 queries each, so they are descriptive only. The questions were written by the study author, not sampled from real users. No multiple-comparison correction is applied.
- `llm-label --judge-new-only` keeps votes made on older evidence for already-judged items (marked `stale_evidence`).

### LLM labeling (optional, after the last collection run)

After the rules and your overrides, some domains and entities are still `unknown` (298 after run1: 283 domains
and 15 entities). `llm-label` asks three independent judges to classify each one, with one shared prompt that
contains the study's category definitions and the big-vs-small operational test:

| Judge | Backend | Model |
|---|---|---|
| `gemma` | Ollama, downloaded before use and deleted afterwards | `gemma4:31b` (about 20.4 GB) |
| `qwen` | Ollama, downloaded before use and deleted afterwards | `qwen3.8:27b` (about 17.7 GB) |
| `claude` | Claude Code CLI in print mode, high effort, no tools | `claude-opus-5-5` |

The two Ollama tags were verified in the Ollama registry on 2026-11-10. Override them with `BRAND_STUDY_GEMMA_TAG` /
`BRAND_STUDY_QWEN_TAG` (and the Claude model with `BRAND_STUDY_CLAUDE_MODEL`). The Part 2 `JUDGE_MODEL` setting is
separate and unchanged.

**How it works**

- **Evidence, not names.** Small businesses are mostly unknown to LLMs, so each item gets an evidence record from data already collected: example URLs, titles and snippets, the queries, sectors and surfaces it appeared in, local-pack places and AIO text. With `--fetch` (the default), each selected domain's homepage is fetched once: the title, meta description and up to 1,500 characters of visible text. The fetch uses a timeout, a clear User-Agent, at most 3 manual redirects with a public-IP check on every hop, no retries and no robots.txt check, and it is cached under `llm_labels/fetch/`. Failures are recorded and are not fatal. Scraped text is passed to the judges as clearly delimited, untrusted data.
- **Judges are independent** and never see each other's answers. Items go in batches of 12. Each answer is strict JSON (`category`, `confidence`, one-sentence `reason`). A malformed batch is retried once for the bad items, and anything still invalid is recorded as an abstention. The Ollama models run at temperature 0, one after the other; a model is only pulled when it has pending work. Claude runs from an empty temporary directory outside the repository with `--tools ""` and the isolation flags the installed CLI supports (probed from `--help` and recorded on every vote). On a usage limit it waits until the stated reset time (or polls every 15 minutes, at most 6 hours per wait) and retries. A generic rate-limit, quota or HTTP 429 message that states no reset time is retried for at most 24 polls (about 6 hours) and then stops the run with an error, so a persistent non-limit failure cannot stall it for days.
- **Shared GPU (opt-in).** With `BRAND_STUDY_GPU_FALLBACK=cpu`, each Ollama batch runs on the GPU when it has room for the model (`BRAND_STUDY_GPU_MIN_FREE_MB`, default 22000) or the model is already loaded there, and otherwise on the CPU (`num_gpu: 0`, read timeout 1 h, threads capped by `BRAND_STUDY_CPU_THREADS`). A switch is logged once. Off by default.
- **Caching and resume.** Every answer is stored in `llm_labels/votes_<judge>.jsonl`, keyed by judge, model, prompt version, item and evidence hash, so a rerun skips finished work and an interrupted run resumes.
- **Aggregation.** 3 of 3 agreeing (not `unknown`) → accepted into the generated `brand_study/data/llm_label_overrides.csv` (`key_type,key,category,note`, with the votes in the note; do not edit it). Anything else (2 of 3, no majority, an abstention, or a conflict with a candidate rule) → `results/llm_disagreements.csv` with all votes, confidences and reasons, for you to resolve **by adding rows to `label_overrides.csv`**. `--accept majority` also accepts 2-of-3 labels.
- **Precedence: human override > rules > LLM fallback.** An LLM label only fills a row that is still `unknown` after every rule and override path, so it never beats a rule or a human label. For the items the LLM step labels (which the rules leave unknown), this gives the same result as "human > LLM > rules". The report's "Labeling coverage" section shows how many rows came from rules, human overrides and the LLM judges, and states the LLM share. An LLM label can also confirm a candidate-only AIO mention whose rule category it matches; this is reported separately (`llm_confirm`).

**Steps** (from `ai-search-content-copilot/`, after the last collection run)

1. `python -m brand_study llm-label --fetch-only` — fetch the homepages (about 5–10 min) and write `llm_labels/items.jsonl`. Like every live `llm-label` run, it asks for confirmation before the first request (`--yes` for non-interactive use).
2. `python -m brand_study llm-label --dry-run` — counts per judge, pull status, Claude flags, and `llm_labels/dry_run_prompt.txt`. Calls no model.
3. `python -m brand_study llm-label` — runs gemma → qwen → claude and aggregates. Asks for confirmation before any homepage request or model call (`--yes` for non-interactive use). When Claude has pending work, the Claude CLI is located and probed before that prompt, so the plan shows its isolation flags and a missing or unsuitable CLI stops the run before any fetch or Ollama download. Useful options: `--judges claude`, `--limit 3` (trial run: never writes the accepted file), `--retry-abstentions`, `--aggregate-only` (always the full item set; cannot be combined with `--limit`). A transport error or HTTP 5xx from Ollama is retried once after 30 s; a second failure stops the run and deletes the model, and finished batches stay cached.
4. `python -m brand_study llm-sample` — draws a blinded, stratified sample of 50 items (fixed seed) into `results/llm_validation_sample.csv`. Fill `human_category` (and optionally `human_note`) **before** you open `llm_disagreements.csv`, and do not open `llm_labels/validation_snapshot.json`. Saving the file from Excel or LibreOffice is fine (BOM, CRLF, padded `#` lines and Excel's Windows-1252 "CSV (comma delimited)" are all read); keep the comma separator, and do not add, rename or reorder `sample_id`s. The sample scores the acceptance policy `llm-label` actually applied (read from the `# policy=` line of `llm_label_overrides.csv`); an `--accept` that differs from it is refused.
5. `python -m brand_study llm-agreement` — writes `results/llm_validation.md` and `results/llm_validation_overrides_snippet.csv`. If the bias check is inconclusive, `llm-sample --extend 30` adds items (existing labels are kept); label them and run `llm-agreement` again. Items you have since resolved in `label_overrides.csv` stay eligible for the extension (their evidence comes from `llm_labels/items.jsonl`), so each stratum is still drawn at random. Rows you leave blank are treated as missing at random within their stratum (weights use only the answered rows) and the report flags the results as preliminary; label every row before relying on them.
6. Append the snippet rows you agree with to `label_overrides.csv` (your labels then win everywhere).
7. Resolve `llm_disagreements.csv` by adding rows to `label_overrides.csv`.
8. `python -m brand_study llm-label --aggregate-only`, then `python -m brand_study analyze`.

`analyze` uses the accepted file automatically. `--no-llm-labels` ignores it, and `--llm-overrides PATH` (or env
`BRAND_STUDY_LLM_OVERRIDES`) points to another file.

**Runs.** Label once, after the last collection run. Items first seen in a later run, and items whose evidence
changes, become pending. Until `llm-label` finishes again, the previous accepted file stays in use, and `analyze`
and the report warn when the runs being analysed are not all in its `runs=` header (a v2-only report built from
labels over all four runs does not warn). `--reuse-stale-votes` aggregates with each item's newest vote instead
(marked `stale_evidence`).

Adding runs (for example the v2 runs) gives some already-judged items a third URL, query or snippet and so a new
evidence hash. `--judge-new-only` keeps each judge's earlier vote for those items (marked `stale_evidence`; it
implies `--reuse-stale-votes`) and judges only items no judge has seen; the dry run prints how many earlier votes
are kept and for how many the evidence changed. New domains are fetched once, and cached homepages are reused. The
validation sample stays frozen (v2-only items are not in it).

**Validation and the bias test, in plain words.** The sample is stratified by the judges' majority category
(big, small, other) and whether they agreed, so it deliberately over-represents some groups. `llm-agreement` reports
per-judge accuracy and Cohen's κ, the accuracy of the labels aggregation actually accepted (frozen in the snapshot;
a unanimous vote sent to you because it conflicts with a candidate rule does not count) and of all unanimous-vote
items, pairwise agreement and Fleiss' κ,
and confusion matrices. The **big-brand bias check** is one test decided before you label: "the judges move
businesses you call small to big more often than the reverse" (one-sided, α = 0.05). It uses a sample-weighted
estimate (the weighted net shift) with a stratified bootstrap, because the raw counts from a stratified sample can
show an asymmetry that does not exist, or hide one that does. It needs at least 5 big↔small disagreements with you
to give any verdict. With 50 items, only a fairly strong bias is detectable. The unweighted McNemar numbers are shown
for description only.

**Cost and time** (estimates; the first real run will confirm them)

| Step | Estimate |
|---|---|
| Homepage fetch, about 283 domains | 5–10 min |
| Batches | 298 / 12 ≈ 25 per judge, plus a few small retries. A batch with only some items pending (e.g. after `--retry-abstentions`) is resent whole, so within one run over the same selection every judge sees byte-identical batches; this costs extra Claude usage for the already-answered items. Batches are built from the selection, so votes from a `--limit` trial (or a `--judges` subset run with a different `--limit`) were made with different batch neighbours than a later full run; for strictly identical prompts across judges, do trials in a scratch output directory or run every judge over the same selection |
| Gemma 4 31B | about 20 GB download (5–20 min), then about 0.5–2 h |
| Qwen 3.8 27B | about 18 GB download, similar time |
| Claude Opus 5.5, high effort | about 25 CLI calls of about 8–10k input tokens each, about 0.5–1.5 h. This counts against your Claude plan's usage limits; the run waits automatically when it hits one |
| Total | about 2–5 h of wall time. Your time: the 50 sample items plus the disagreements, about 30–60 min plus the disagreement count (`--extend 30` adds about 20 min) |
| Labeling before run2 | means another pull of both models and a partial rerun later |

**Limitations**

- LLMs may favour global brands over local ones, and all three judges can share that bias. The validation can show it, but with 50 items its power is limited, the CIs are wide, and the percentile bootstrap can undercover with small strata.
- Claude cannot run at temperature 0, and its isolation is limited to the flags the installed CLI supports (the user-level `CLAUDE.md`/auto-memory cannot be switched off without breaking the login, so the CLI may add a little context of its own; `--claude-diagnose` shows the token counts).
- Evidence comes from data already collected plus a single homepage (at most 3 redirects, no robots.txt check; a DNS-rebinding gap remains between the IP check and the request).
- LLM labels can confirm candidate AIO mentions (reported separately). An entity whose candidate rules differ between sectors always goes to you.
- Ollama tags can be re-pushed. The model digests and the Claude CLI version are recorded on every vote.

### Ollama model lifecycle helper (for Part 2)

`brand_study/ollama_lifecycle.py` downloads a model just before use and deletes it afterwards, to save space on
the shared disk:

```python
from brand_study import config
from brand_study.ollama_lifecycle import ollama_model

with ollama_model(config.REWRITER_MODEL) as tag:
    ...  # use the model through OLLAMA_BASE_URL
# deleted here, also after errors, Ctrl+C and SIGTERM
```

Safety rules:
- **A model that was already present is never deleted.** Only a model the helper pulled itself in this run is removed.
- Before pulling, it checks free disk space at the models directory and refuses if less than the margin (default 10 GB) would remain. If a models folder doesn't exist yet or can't be read, it measures the nearest existing parent folder instead, which may be on a different filesystem. On a shared server, set `BRAND_STUDY_OLLAMA_MODELS_DIR` to the server's models directory so the right disk is checked. If no directory can be checked, it refuses unless `allow_unknown_disk=True`.
- It reports free GPU memory with `nvidia-smi` and warns loudly when it is below 24 GB, for example because another job holds about 20 GB. Pass `strict_gpu=True` to refuse instead.
- It deletes through the HTTP API (`DELETE /api/delete`). If that fails and the model is still listed, it falls back to `ollama rm`, with `OLLAMA_HOST` derived from `OLLAMA_BASE_URL` (this overrides any inherited `OLLAMA_HOST`). If no CLI host can be derived (a proxy path prefix, or credentials in the URL), the fallback is disabled and the exact manual command is printed.
- Limits: if someone else pulls the same tag during your run, it is deleted too. On a remote server, the disk and GPU checks describe this machine only.

Part 2 uses `gemma4:31b` for rewrites, `qwen3.8:27b` for local answers and judging, and Claude Opus 5.5 through the CLI. The experimental package reads the verified tags from `brand_study.config.LLM_JUDGES`; the older `STUDY_JUDGE_MODEL` placeholder is not used by Part 2.

---

## Part 2: GEO rewrite experiment

`geo_experiment/` compares three versions of a small local business page selected from Part 1: A is the saved original, B is one fixed Gemma prompt, and C is the existing nine-step agent pipeline in local-business mode. Each version is rendered with the same HTML template. The candidate pool for each query contains the real Part 1 organic top ten and AI Overview sources, with the target's original domain removed. Pages are never published.

Selection freezes the current Part 1 runs in `outputs/geo_experiment/candidates.json` and `pools_all.json`, so later collection cannot change an experiment in progress. A fixed seed balances coffee and skincare and favors local queries, organic appearances and pages not cited in the same AI Overview. Fetched HTML and extracted text are saved under `snapshots/`; thin or unavailable pages are logged. The fetcher checks public DNS addresses, redirect hops and robots.txt. Competitor fetch failures use the SerpApi snippet.

Run the stages in order, keeping the same manifest path throughout:

```bash
python -m geo_experiment select --n 30 --seed 20261112 --dry-run
python -m geo_experiment select --n 30 --seed 20261112
python -m geo_experiment competitors
python -m geo_experiment rewrite --variants B,C
python -m geo_experiment render
python -m geo_experiment rank --rankers bm25,dense,cross
python -m geo_experiment evaluate --models qwen,claude --tasks answers,claims
python -m geo_experiment report
python -m geo_experiment status
```

`python -m geo_experiment run-all` resumes stages from the frozen manifest. Every stage accepts `--manifest`, `--limit` and `--dry-run`. `rewrite` uses Gemma 4 31B for both pipeline roles; `evaluate` uses Qwen 3.8 27B and Claude Opus 5.5 at high effort through the existing no-tools Claude CLI integration. Qwen also extracts claims. A model already installed is unloaded but never deleted. A model pulled by this experiment is unloaded and deleted, including after a failed pull; failed startup before acquisition does neither. The two Ollama tags are used in sequence, with a residency gate before encoder and Qwen stages. An exact-request cache includes the answer repeat ID, keeping distinct repeats while allowing identical contexts within one repeat to share a call.

`select`, `rewrite`, `evaluate` and `run-all` ask for confirmation before network or model work. Pass `--yes` for unattended runs. If an owned Ollama tag cannot be removed through the API or CLI, the command prints a manual `ollama rm` instruction.

`evaluate` saves its answer design in `outputs/geo_experiment/evaluation_design.json` (models, repeats, modes and retrieval ranker). A later standalone `report` reads this design, so its expected-cell denominator matches the simulation that ran; report flags can override it. The fetch cache decodes HTML from the response bytes using a declared charset or HTML encoding detection, and snapshot HTML is written atomically. If a claim-extraction section remains malformed after one repair, claims recovered from the other sections are still judged and shown in the report. The incomplete extraction is excluded from page-wide factual comparisons.

Ranking uses BM25, a dense sentence transformer and a cross-encoder, reporting target rank, reciprocal rank and top-three/top-five rates. Calibration compares each ranker with observed Google organic order; a poor calibration warning limits the interpretation of simulated rank gains. Answer simulation uses the actual retrieved top five, shuffled deterministically per repeat, and records when the target is absent. A Python SEO audit checks title, meta description, headings, link text, image alt text, `LocalBusiness` JSON-LD, canonical and viewport. It reports both all-check and content-only scores.

The JSON-LD parser finds local-business entities across multiple script blocks and `@graph`, including coffee shop and beauty business subtypes. Grouped answer citations such as `[1, 3]` count for citation presence and first-citation position; the reference PAWC calculation still uses its original single-source bracket parser. The report shows counts of both citation forms. Rank cache keys depend on the scoring model, not the CPU/GPU device, so `evaluate` can reuse rankings produced with a different device flag.

Claim review compares B and C with the full original snapshot. Qwen and Claude each judge extracted atomic claims. Short sources are judged in full; longer sources use a likely-evidence pass followed by a complete passage scan for claims still lacking support. A positive verdict needs a quote found in the snapshot. An absence verdict is accepted only after every source passage was covered for that claim by a budget-checked request; incomplete coverage stays unresolved. Contact, price and hour claims that are not fully supported are highlighted, and a separate pattern check flags hard facts the claim extractor missed. Requests use a conservative UTF-8 byte token estimate (2.5 bytes/token), a 0.85 context safety factor and reserved output tokens. The post-call truncation guard is a backstop because Ollama's prompt token count can under-report KV-cache reuse.

Visible text split by inline HTML tags is joined into block passages before quote checking. A retains extractor-only text that its HTML parser misses, and the report records its word coverage before and after augmentation. Pass-1 claims are packed into budgeted requests with prioritized contact and hard-value evidence; Claude uses the full source directly when it fits one window. The evaluate dry run includes estimated pass-1 calls. An invalid positive evidence quote remains unresolved even if a later scan finds no support. Rendered Markdown creates links, emphasis, lists and simple tables, so link-text auditing reflects actual links.

`evaluate --qwen-tokenizer NAME` uses a locally cached Hugging Face tokenizer for Qwen request budgets; it never downloads one. Malformed judge JSON gets one repair request, then smaller claim batches. A single claim whose response remains malformed stays unresolved. Malformed responses are never cached as successful calls. `render --lighthouse auto` attempts an installed Lighthouse CLI when Node is at least 18; the Python audit remains the comparable score, and CLI failures are recorded as skips.

The position-adjusted word count follows the [GEO reference implementation](https://github.com/GEO-optim/GEO/blob/main/src/utils.py): a sentence's eligible word count is split across its citations and multiplied by `exp(-i/(N-1))` for zero-based sentence index `i`; a single sentence has weight 1. Out-of-range citations are ignored. The raw target count and normalized share are recorded. With zero total citation weight, the reference returns equal shares for every source. The [paper's equation](https://arxiv.org/html/2311.09735v3) uses a different denominator; the code convention is the primary reported metric.

The report compares C−A, C−B and B−A on valid cells matched separately for each contrast. The unit is the page. Within a page, answer repeats are averaged within queries, then queries within each model, then Qwen and Claude with equal weight. Coverage uses the expected design cells. Page differences receive a bootstrap 95% interval and Wilcoxon signed-rank test; the ten primary tests use Holm correction. Tidy CSVs and `report.md` are written under `outputs/geo_experiment/`.

Descriptive paired results also cover citation and mention position, PAWC share, and splits by sector, wording, answer model, ranker, retrieval mode, page stratum, snippet-free contexts and nonempty answers.

### Results (30 pages, run finished 2026-12-09)

The rewrites **raised SEO audit scores but lowered visibility in the simulated AI answers.** The agent pipeline (C) did worst.

| | A (original) | B (one prompt) | C (agent pipeline) |
|---|---:|---:|---:|
| Cited in the simulated AI answer | **76%** | 59% | 45% |
| Business mentioned in the answer | **50%** | 36% | 28% |
| In the cross-encoder top 3 | **43%** | 28% | 18% |
| SEO content score vs A | — | **+10** | **+15** |
| Median visible words | **859** | 301 | 188 |

- **C vs A:** citation rate is 29 points lower (95% CI −45 to −13, Holm p = 0.036) and cross-encoder reciprocal rank is lower (Holm p = 0.002). The SEO content score is 15 points higher (Holm p < 0.001).
- **C vs B:** C is not significantly different on citation (Holm p = 0.19). Its SEO content score is 5 points higher (Holm p = 0.033).
- **Likely cause:** the rewrites kept about a quarter to a third of the original text and lost detail that retrieval and answers depend on. This is a reading of the word counts, not a tested cause.
- **Fact check:** both rewrites added claims the original did not support. The check flagged 15 possibly invented hard facts in B and 14 in C (hours, prices, years of experience), and 72 unsupported or disputed claims overall. C had slightly fewer rejected claims than B, which is not significant.
- **Coverage:** 918 answers (459 Qwen, 459 Claude); 2 Qwen answers were truncated twice and excluded.
- **Caveat:** the rankers match Google's real organic order poorly on these pools (mean Spearman −0.09 to 0.06), so rank differences are rough.

The full tables are in `outputs/geo_experiment/report.md`. That folder is not committed.

### Follow-up: content-preserving rewrites (run finished 2026-12-10)

In the first run, both rewriters worked from a page excerpt: at most 30 paragraphs, 50 bullets and 3,000 characters of text. That cut 17 of the 30 pages. C's writer also rebuilt the page from extracted facts alone. The follow-up asks whether rewrites still lose visibility when they keep the whole page. It runs the same 30 pages, competitors and version A with `GEO_REWRITE_MODE=preserve`:

- B and C receive the whole page.
- The prompts require keeping every fact and at least the original word count, and they add a summary and an FAQ from page facts.
- C's writer and reviser also see the original page text.
- Gemma's context is 24,576 tokens (`GEO_REWRITE_NUM_CTX`).

Results go to `outputs/geo_experiment_preserve/`. The default mode (`compact`) reproduces the first run.

**Results.** Keeping the whole page removed most of the visibility loss, but neither rewrite beat the original, and both added more unsupported facts.

| | A (original) | B (one prompt) | C (agent pipeline) |
|---|---:|---:|---:|
| Cited in the simulated AI answer | **76%** | 70% | 67% |
| Business mentioned in the answer | **50%** | 42% | 47% |
| In the cross-encoder top 3 | **43%** | 34% | 29% |
| SEO content score vs A | — | +6 | **+15** |
| Length vs A (median visible words) | 1.0× | 0.9× | 1.2× |

- **Visibility:** no citation, mention or rank difference is significant (all Holm p = 1.0). C vs A citation is 7 points lower (95% CI −19 to +4), against 29 points lower in the first run, where B and C kept about 0.3× and 0.2× of A's words.
- **SEO:** C's content score is 15 points above A and 9 above B (both Holm p < 0.001). B vs A is +6 (Holm p = 0.12).
- **Fact check:** possibly invented hard facts rose to 41 in B and 57 in C (15 and 14 in the first run). The judges rejected 26 claims in B and 58 in C. Longer rewrites gave the models more room to add details the page does not state.
- **Coverage and caveat:** 918 answers (459 Qwen, 459 Claude). Ranker calibration against Google's organic order is still poor (mean Spearman −0.09 to 0.06).

The full tables are in `outputs/geo_experiment_preserve/report.md`, which is committed; the rest of that folder is not.

### Second follow-up: additive rewrites (run finished 2026-12-27)

`GEO_REWRITE_MODE=additive` keeps page A verbatim and only adds a lead summary, up to 8 key facts, an FAQ and metadata, all from one prompt. B is written by Gemma 4 31B and C by Claude with the same prompt, so this variant compares models, not the agent pipeline. A fact gate drops any added sentence whose numbers (prices, phones, hours, years) do not appear on the original page, and JSON-LD keeps only values found on the page. Because Claude also answers and judges, read the per-model splits for self-preference.

**Results.** Adding content around the untouched page is the first variant that did not lose visibility. Claude's additions (C) scored highest, but no difference is significant.

| | A (original) | B (Gemma adds) | C (Claude adds) |
|---|---:|---:|---:|
| Cited in the simulated AI answer | 76% | 74% | **82%** |
| Business mentioned in the answer | **50%** | 46% | 49% |
| In the cross-encoder top 5 | 77% | 75% | **82%** |
| SEO content score vs A | — | **+13** | +12 |
| Length vs A (median visible words) | 1.0× | 1.3× | 1.5× |

- **Visibility:** C vs A citation is 7.5 points higher (95% CI −3 to +19, Holm p = 1.0). B vs A is −1 point. Cross-encoder reciprocal rank does not differ significantly.
- **SEO:** both additive versions gain 12–13 points over A (Holm p < 0.001), about as much as the full rewrites.
- **Fact check:** the judges rejected 17 claims in B and 15 in C, against 26 and 58 in the preserve run. The report's "possibly invented hard facts" count (B 64, C 82) includes hard-fact claims the judges marked uncertain, not only rejected ones, so it is higher than the rejected count.
- **Coverage:** 918 answer rows (459 Qwen, 459 Claude). 4 Qwen answers were excluded: 2 truncated twice, and 2 truncated once whose retry was skipped because the shared GPU was busy. The retry would have sent an identical request (temperature 0, fixed seed), so it would very likely have truncated again.
- **Comparison across runs:** the three runs share pages, competitors, queries and version A, so A's numbers are identical. Only B and C changed.

The full tables are in `outputs/geo_experiment_additive/report.md`, which is committed; the rest of that folder is not.

Re-run or resume with:

```bash
GEO_EXPERIMENT_OUTPUT_DIR=outputs/geo_experiment_additive GEO_REWRITE_MODE=additive \
    python -m geo_experiment run-all --yes --accept-fallback
```

```bash
GEO_EXPERIMENT_OUTPUT_DIR=outputs/geo_experiment_preserve GEO_REWRITE_MODE=preserve \
    python -m geo_experiment run-all --yes --accept-fallback
```

Copy the frozen inputs into the new folder first: `manifest.json`, `candidates.json`, `pools_all.json`, `queries_all.json`, `competitors.jsonl`, `snapshots/` and `versions/*/A.*`. Then only B and C are rewritten. Copying `llm_calls/qwen.jsonl` and `llm_calls/claude.jsonl` lets the version A answers come from the cache. In the copilot pipeline, the same behaviour is the `preserve_content` state flag for `local_business` pages. Product pages are unchanged.

### Run notes

- **BM25** uses a built-in Lucene-style formula (k1 = 1.5, b = 0.75, IDF `log(1 + ...)`). `rank_bm25`'s `BM25Okapi` gives zero or negative IDF to a term found in half or more of the documents. That is common in pools of about ten pages, so the package was removed.
- **GPU cleanup:** after the rank stage, the cuBLAS workspace (about 8 MB) stays allocated after the encoders are deleted. `models.release_torch_cuda()` clears it so the residency check before Qwen passes in the same `run-all` process.
- **Slow or shared GPUs:** `OLLAMA_READ_TIMEOUT_S` (default 900) sets the Ollama read timeout. `OLLAMA_NUM_BATCH` sends a smaller `num_batch` to lower peak GPU power. Neither changes request cache keys, in Part 2 or in the copilot's `llm_client`.
- **Truncated answers:** an answer that hits its output limit is retried once. If it truncates again, it is marked `failed` and excluded instead of blocking the evaluate stage.

**Runtime and resources:** a full 30-page run can take many hours because it involves hundreds of generated answers and two independent claim reviews. Plan for about 25 GB of free VRAM for each large Ollama model, one at a time, plus several GB for encoders, and tens of GB of disk for model pulls and HTML caches. A CPU run is possible but substantially slower. Run `--dry-run` and `--limit 2` first. Node 12 cannot run Lighthouse; the Python audit is always available. The optional Lighthouse CLI is not required.

**Limits:** this is a controlled simulation, not real Google ranking or AI Overview placement. It has no backlink, review or authority signals. The sample is small, pages can share queries, some competitor pages may be represented only by snippets, and the judges and answer generators are LLMs. The conclusion should be treated as exploratory, especially when ranker calibration is poor.

---

## Future Scope

### Near-term

- **Multi-iteration convergence tracking** — plot coverage score across all iterations to visualize where the loop plateaued and why
- **Revised markdown claim re-audit** — after content reviser produces improved markdown, re-run claim verifier to confirm no new unsupported claims were introduced
- **Persistent storage** — save run history and GEO reports to disk so comparisons survive session reloads
- **Batch processing** — accept a CSV of product URLs and run the full pipeline on each without manual tab-switching

### Medium-term

- **External GEO validation** — test structured markdown against real generative search systems (Perplexity API, SGE environments) to validate whether internal coverage scores correlate with real-world visibility
- **Retrieval evaluation** — BM25 or embedding-based test: does retrieving from structured markdown outperform raw webpage text? Metrics: Recall@1, Recall@3, MRR
- **RAG answer quality evaluation** — LLM-as-judge scoring on correctness, completeness, groundedness, and differentiator quality
- **LangGraph human-in-the-loop checkpoint** — add `interrupt_before=["revise_content"]` so a human can approve or modify selected strategies before each revision cycle

### Longer-term

- **Competitor analysis layer** — structured comparison against publicly available competitor product pages with conservative sourcing and review gates
- **Strategy performance tracking** — log which revision strategies produced the highest coverage improvements; use to prioritize strategies for future runs
- **CMS export** — push approved content files to a headless CMS via API
- **Ablation study** — formally compare four variants (one-shot / extract+write / extract+write+verify / full system with LangGraph loop) on a fixed product set with human rubric scoring
