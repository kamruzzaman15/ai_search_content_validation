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

## Brand Visibility Study (Part 1)

An observational study in `ai-search-content-copilot/brand_study/` that measures whether **small/local businesses are less visible than big brands** in Google's organic top 10 and in **Google AI Overviews**.

- **Queries:** 50 commercial questions (v1), 25 about coffee shops and 25 about skincare, mixing broad and local queries across Florida cities, plus 50 wording variants (v2: 38 natural-language questions, each paired with a v1 "best …" query on the same topic, sector and city, and 12 price/need/advice wordings)
- **Data:** Google organic top 10 and AI Overviews via [SerpApi](https://serpapi.com), 2 runs per query set collected at different times (run1/run2 with v1, v2_run1/v2_run2 with the 100-query v2 set), with every response cached on disk. Each run records which query file it used, and a run cannot be continued with another one
- **Labels:** each brand or domain is labelled big brand, small/local business, marketplace/retailer, or directory/review/media. The labels are rule-based, and you can correct them in an overrides CSV
- **Results:**
  - big vs small visibility per sector and query type
  - overlap between AI Overview citations and the organic top 10
  - the share of queries with an AI Overview
  - run-to-run stability
  - does wording matter: visibility by wording type, and a paired natural-question vs "best" comparison inside each v2 run (mean difference with a 95% CI; cells are small)
- **Cost control:** a budget guard and a dry run (`--dry-run`). A v1 run is at most about 110 searches and a v2 run at most about 210, under a study-wide cap of 800
- **Time effects:** v2 runs are collected days after the v1 runs, so v1-vs-v2 comparisons mix wording with time; the paired comparison inside a v2 run does not
- **LLM labeling (optional):** after the last collection run, three LLM judges (Gemma 4 31B and Qwen 3.8 27B via Ollama, Claude Opus 5.5 via the Claude Code CLI) label the items the rules leave unknown, using evidence from the collected results and each site's homepage. Only unanimous labels fill gaps the rules leave (human overrides and rules always win), and disagreements go to the human. Accuracy and a pre-specified, sample-weighted big-brand bias test come from a blinded, stratified human sample, and the human labels are fed back into the overrides. About 2–5 h of wall time; LLMs may favour global brands, and a 50-item sample only detects a fairly strong bias

```bash
cd ai-search-content-copilot
python3 -m brand_study collect --run run1 --dry-run   # what it would spend (0 searches)
python3 -m brand_study collect --run run1             # later: --run run2
python3 -m brand_study check-queries --queries v2     # wording set v2: 100 queries, 38 pairs (0 searches)
python3 -m brand_study collect --run v2_run1          # v2 query file by default; later: --run v2_run2
python3 -m brand_study llm-label --dry-run            # optional LLM labeling: what it would do
python3 -m brand_study llm-label                      # three judges; then llm-sample / llm-agreement
python3 -m brand_study llm-label --runs run1,run2,v2_run1,v2_run2 --judge-new-only   # judge only new items
python3 -m brand_study analyze                        # CSVs + report.md (0 searches)
python3 -m brand_study analyze --runs v2_run1,v2_run2 --out-dir outputs/brand_study/results_v2
```

### Results (v2 query set, 100 Florida queries × 2 runs, collected 2026-11-12/13)

The three LLM judges labeled 879 items and agreed unanimously on 766 (87%); only those labels were used. The other 113 (2-of-3 or no majority) stay unlabeled, about 7% of the items in the report, so small-business shares are lower bounds (the report is marked provisional).

| Share of… | Google organic top 10 | AI Overview cited sources | Businesses named in AI Overview text |
|---|---|---|---|
| Small/local businesses | 21–23% | 13–15% | 3–5% |
| Big brands | 4–5% | 5% | 65–68% |
| Marketplaces/retailers | 5–6% | 13–15% | 8–10% |

- **AI Overviews appeared on 86–88% of queries:** every broad query and 71–76% of local ("… in Tampa") queries.
- **Small businesses lose ground in AI Overviews:** about 1 in 5 organic domains, about 1 in 7 AI Overview sources, and only 3–5% of the businesses the AI Overview text names. Two-thirds of the named businesses are big brands.
- **Marketplaces gain:** they are cited 2–3 times as often in AI Overviews as in the organic top 10.
- **Wording:** natural-language questions always triggered an AI Overview (100% vs 79% for "best …", run 1: +21 pp, 95% CI [+7.5, +34.6]). They did not significantly change small-business visibility.
- **Overlap and stability:** 43–81% of AI Overview sources also rank in the organic top 10. Between runs, AI Overview sources change about as much as the organic results (Jaccard 0.28–0.46 vs 0.21–0.39).
- **Local queries:** 95–96% show a map pack, and about 80% of its places are small/local businesses. It is a separate box, not part of the AI Overview.
- The v1 runs (50 queries, 2026-11-11) show the same pattern: 28–30% small/local in the organic results, 15–16% in AI Overview sources and 1–6% of named businesses.

Observational, one state, desktop, no personalisation, small cells; see the report's Limitations section.

It also includes an **Ollama model lifecycle helper** for Part 2. It downloads a model, uses it, and then deletes it, so it doesn't fill the shared disk.

The full documentation is in [ai-search-content-copilot/README.md](ai-search-content-copilot/README.md#brand-visibility-study-part-1).

---

## GEO Rewrite Experiment (Part 2)

`ai-search-content-copilot/geo_experiment/` asks whether an agent rewrite helps a small business. It selects about 30 small/local
businesses from Part 1 and compares three versions of each business's page, rendered with the same HTML template:

| Version | What it is |
|---|---|
| **A** | The original page |
| **B** | A one-prompt rewrite (Gemma 4 31B) |
| **C** | The nine-step agent pipeline in local-business mode (Gemma 4 31B) |

Each version is measured four ways:

- **Mini search engine:** the page competes with the **real** Google top 10 and AI Overview sources that Part 1 recorded for each query. It is ranked by BM25, a dense embedding model and a cross-encoder. A calibration check reports how closely each ranker reproduces Google's real order.
- **AI answer simulation:** Qwen 3.8 27B and Claude Opus 5.5 answer each query from the top 5 retrieved pages, with citations. The metrics follow the [GEO paper](https://arxiv.org/abs/2311.09735): whether the page is cited, whether the business is mentioned, and the position-adjusted word count.
- **SEO audit:** Lighthouse-style checks written in Python, covering title, meta description, headings, link text, alt text, `LocalBusiness` JSON-LD, canonical and viewport.
- **Fact check:** every claim in B and C is judged against the original page by Qwen and Claude. Invented contact details, prices and hours are highlighted.

The report gives paired C−A, C−B and B−A differences across pages, with bootstrap 95% intervals, Wilcoxon tests and Holm correction.

```bash
cd ai-search-content-copilot
python -m geo_experiment run-all --dry-run   # show the plan; every stage also has --limit
python -m geo_experiment run-all --yes       # select → competitors → rewrite → render → rank → evaluate → report
```

A full run takes many hours. It uses one large Ollama model at a time (about 25 GB of VRAM, or the CPU, much slower), and the models are pulled and deleted as in Part 1.
This is a **simulation**, not real Google ranking or AI Overview placement. It has no backlink, review or authority signals, the sample is small, and the judges are LLMs.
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

The full documentation is in [ai-search-content-copilot/README.md](ai-search-content-copilot/README.md#part-2-geo-rewrite-experiment).

---

## Agent Development Workflow

[`agent_workflow/`](agent_workflow/README.md) runs the Claude Code and Codex CLIs as a build team:

```
Planner ──▶ Plan reviewer        (up to 5 rounds until approved)
Implementer ──▶ Code reviewer    (up to 5 rounds until approved)
```

- Before a run starts, it asks which tool, model and thinking effort each role uses.
- Reviewers can only read files.
- When it hits a usage limit, it waits for the reset and continues.
- It never commits.

`brand_study` and `geo_experiment` were built with this workflow. The task briefs and approved plans are in `agent_workflow/tasks/`.
An interrupted run continues with `--resume <run folder>`, and `agent_workflow/resume_all.sh` restarts unfinished Part 1/Part 2 jobs after a reboot.

```bash
python3 agent_workflow/orchestrate.py --workdir ai-search-content-copilot
```

---

## Repository Structure

```
agent_workflow/                       — Plan → review → implement → review orchestrator (Claude Code / Codex)
│   ├── orchestrate.py
│   ├── resume_all.sh                 — Restart unfinished Part 1 / Part 2 jobs after a reboot
│   ├── roles.*.json                  — Role settings (tool, model, effort)
│   └── tasks/                        — Task briefs and approved plans
│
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
SERPAPI_API_KEY=   # only needed for the brand visibility study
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
