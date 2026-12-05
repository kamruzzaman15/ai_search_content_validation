# Fix round for Part 2 (`geo_experiment/`), from the final code review

The Part 2 GEO rewrite experiment in `ai-search-content-copilot/geo_experiment/` was approved with these open issues.
Fix them in `geo_experiment/`, `src/` and the tests. Do not change the experiment design.

1. **Hard-fact warnings must not blame original pages.** `report.py` (around lines 75-78) collects "possibly invented" hard-fact
   warnings from every `claims_final` row, including version A when `--a-control` is used. Report only B and C, label each warning
   with its version, and print counts per version (not just the first 20 entries).
2. **Recompute claim results at analysis time.** `cli.py` (around line 606) stores claim categories and page-level claim metrics
   in `claims_final` and skips them once a row exists. Keep the cached raw judge verdicts, but derive the categories, the
   deterministic flags and the page-level metrics from them every time `report`/analysis runs, so a rule change takes effect without
   re-judging. Add a test that changes a categorisation rule and checks that the metrics change with no new model calls.
3. **Retry counter.** `store.py` (around lines 80-82) increments `attempts` on every append, including successful ones. Reset the
   count when the previous record for the key was `ok`, so a key re-run after a context change is not marked `exhausted` on its
   first real error. Add a test.
4. **Duplicate JSON-LD in the source passages.** `snapshot.py` (around lines 61-72) adds the business JSON-LD once on its own and again
   inside the full dump of all JSON-LD blocks, which is ordered differently, so de-duplication misses it. De-duplicate on
   canonical JSON (sorted keys) so every block appears once. Add a test.
5. **Real LangGraph path for version C.** `langgraph` is in `requirements.txt`. Install the project requirements in the current Python
   environment if they are missing (`pip install -r requirements.txt`). Then make the end-to-end local-business test for C also run under the real
   library with a mocked `call_llm`, with no model pull, and fix anything that breaks. Keep the fake-scheduler test for environments
   without langgraph.
6. **Plan-review leftovers. Verify these and fix if needed:**
   - (a) Claim requests that establish absence (an `unsupported` verdict) must not rely on an average-based token estimate as a guarantee.
     Use a conservative worst-case bound (for example 1 token per UTF-8 byte for the evidence part), or mark coverage
     unverified when the bound is exceeded. Add an adversarial fixture where the old estimator undercounts.
   - (b) Model unload success must mean explicit confirmation. Any exception while unloading or querying `/api/ps` must stop
     `run-all` with exit 5 (when no other exception is propagating), keeping completed work. Add tests for both exception paths.
7. **Smoke test.** After the fixes, run a real smoke test on **at most 2 pages**, with no Ollama pulls:
   - `select` with a limit
   - snapshots
   - competitors
   - BM25 and the small embedding ranker
   - SEO audit on version A
   - at most 3 Claude CLI calls in total

   Report the commands you ran and the output. Do not touch `outputs/brand_study/`. Part 1 labeling is running concurrently and uses the
   Ollama server and the CPU.

Constraints:
- Python 3.9.
- Keep all existing tests passing.
- Do not modify `.env`, `brand_study/` or the Part 1 outputs.
- Do not commit or push.
- Do not touch `agent_workflow/`.
- Do not edit the root `README.md`; the user's assistant will do that.
