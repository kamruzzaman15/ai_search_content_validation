# Task: add natural-language and other query wordings to the brand study (query set v2)

## Context
`ai-search-content-copilot/brand_study/` measures whether small/local businesses are less visible than big brands in Google
organic results and Google AI Overviews (Florida; coffee shops and skincare). The current query set is
`brand_study/data/queries_v1.csv` (50 queries; columns `id,sector,query,query_type,city,notes`). Runs `run1` and `run2`
have been collected with v1, and LLM-judge labels exist (`brand_study/llm_*.py`, `data/llm_label_overrides.csv`).
**38 of the 50 v1 queries start with "best"**, which may favour well-known brands. Read the README section "Brand Visibility Study
(Part 1)", `queries.py`, `collect.py`, `analyze.py`, `report.py`, `config.py`, and the LLM labeling modules before planning.

Goal: test whether **question wording** changes which businesses appear, with a design that isolates wording from topic.

## Decisions already made by the user
- Add about **50 new queries**:
  - **About 38 natural-language questions**, each **paired with one existing v1 "best …" query** on the same topic,
    same sector, same city and same query_type. Examples:
    - "best coffee shop in Tampa" → "where can I get good coffee in Tampa?"
    - "best moisturizer for oily skin" → "what moisturizer should I use if my skin gets oily?"
    - "best dermatologist for acne in Tampa" → "who should I see in Tampa for acne treatment?"
    Make them sound like what a real person would type or say to an AI assistant. Vary phrasing ("where can I…", "what should I…",
    "who is good for…", "I need … any recommendations?") and do not make every question follow one template.
  - **About 12 other wording types** spread across sectors and broad/local: price ("affordable …", "… under $20"),
    specific need ("… for sensitive skin", "… with outdoor seating"), and advice ("how to choose …").
- Tag every query (v1 and v2) with a **`wording_type`** (`best`, `natural_question`, `price`, `specific_need`, `advice`, `other`)
  and a **`pair_id`** linking each natural question to its v1 "best" counterpart.
- The user does not need to review the questions. Write them carefully: realistic, Florida-appropriate, no brand names
  inside the questions, and no duplicates.

## Requirements
1. **Query file v2.** Create `brand_study/data/queries_v2.csv`, containing all 50 v1 queries unchanged (same ids) plus the new ones,
   with the new columns `wording_type` and `pair_id`. Keep `queries_v1.csv` unchanged so earlier runs remain reproducible. Extend
   `check-queries` validation: allowed wording types, every pair_id must point to an existing "best" query with matching
   sector, city and query_type, and the pair must be unique. Keep location handling consistent with v1 (broad → Florida; local → city).
2. **Collection design.** To compare paired wordings fairly, collect **both members of each pair at the same time**. New runs
   `v2_run1` and `v2_run2` collect the **whole v2 set (about 100 queries)** with the v2 file. Existing `run1`/`run2` stay as they are.
   The CLI must make it easy to choose the query file per run, and must stop a run from mixing query-file versions by mistake. Record which query file each run used.
   Expected cost is about 220 searches per run. **Raise the default study cap from 300 to 800** (config and docs).
3. **Analysis.** Add a "Does wording matter?" section to the report:
   - Visibility by `wording_type`: small/local vs big shares in organic, AIO sources and AIO mentions, plus AIO rate.
   - A **paired comparison** for best vs natural_question pairs within the same run: the per-pair difference in small/local share
     and in AIO presence, the mean difference with a bootstrap or paired-test 95% CI, and n pairs. State that the cells are small.
   - Split by sector and broad/local where n allows. Otherwise say so.
   - All existing sections keep working, both for v1-only runs and for v2 runs. A report can be produced for the v2 runs on their own.
4. **Labeling.** New domains and entities from the v2 runs must flow into the existing LLM-judge labeling. Cached votes for
   already-judged items are reused, so only new items are judged. No change to judge logic is needed beyond what the new
   runs require.
5. **Docs.** Update the README "Brand Visibility Study (Part 1)" section in `ai-search-content-copilot/README.md` **and** the short
   summary in the root `README.md`: the wording design, the new commands, the cost and the limitations. One limitation: v2 runs are collected
   days after v1 runs, so v1-vs-v2 comparisons mix time effects. The paired comparison within a v2 run does not have this problem.
6. **Tests.** Offline pytest tests for the query file validation, pairing, run/query-file consistency, the paired-difference
   statistics (check against a hand-computed example) and the report section. **No network.** Keep the existing 300 tests passing.

## Constraints
- Python 3.9 compatible. Follow the existing `brand_study` style. No new dependencies unless truly needed.
- **No live SerpApi searches during implementation**, except `collect --dry-run`, which makes none, and the free Account API.
  The user's assistant will run the collection after review.
- Do not modify `.env`, `queries_v1.csv`, existing run data, `label_overrides.csv` or `llm_label_overrides.csv`.
  Do not commit or push.
