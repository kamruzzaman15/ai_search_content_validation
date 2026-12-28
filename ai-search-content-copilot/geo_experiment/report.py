from __future__ import annotations
from collections import Counter
from pathlib import Path
from geo_experiment.analysis import analyse
from geo_experiment import config


DESIGN_TEXT = {
    "compact": "A is the original page; B is one Gemma prompt; C is the existing agent pipeline in local-business mode.",
    "preserve": ("A is the original page; B is one Gemma prompt and C is the agent pipeline, both given the full page "
                 "and told to keep its facts and length (preserve mode)."),
    "additive": ("A is the original page; B and C keep A verbatim and add a lead summary, key facts, an FAQ and "
                 "metadata from one prompt, written by Gemma 4 31B (B) and Claude Opus 5.5 (C). Added sentences with "
                 "numbers not on the original page are dropped. Claude also answers and judges, so check the "
                 "per-model splits for self-preference."),
}


def render_report(out, manifest, **options):
    data, summaries, pairs = analyse(out, manifest, **options)
    out = Path(out)
    lines = ["# Part 2: GEO rewrite experiment", "", f"Selected pages: {len(manifest['pages'])}.",
             "", "## Design", "", DESIGN_TEXT.get(config.REWRITE_MODE, DESIGN_TEXT["compact"]) + " All versions use one neutral HTML template. Competitors are frozen Part 1 organic and AI Overview pages. No page was published.",
             "", "## Paired results", "", "Differences are X−Y. Each contrast uses only cells valid for both versions. Coverage divides matched cells by expected cells. Query repeats are averaged before queries; Qwen and Claude receive equal weight.",
             "", "| Metric | Contrast | Eligible pages | Mean difference | 95% CI | Wilcoxon p | Holm p |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in summaries:
        fmt = lambda x: "NA" if x is None else f"{x:.3f}"
        lines.append(f"| {row['metric']} | {row['contrast']} | {row['n']} | {fmt(row['mean_difference'])} | {fmt(row['ci_low'])} to {fmt(row['ci_high'])} | {fmt(row['p'])} | {fmt(row['holm_p'])} |")
    lines += ["", "Wilcoxon p values outside the fixed primary family are descriptive and unadjusted.",
              "", "| Metric | Contrast | Expected pages | Eligible | Low coverage | Missing model | Mean coverage |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for row in summaries:
        coverage = row.get("mean_coverage")
        coverage_text = f"{coverage:.2f}" if coverage is not None else "NA"
        lines.append(f"| {row['metric']} | {row['contrast']} | {row.get('pages_expected', 0)} | "
                     f"{row.get('pages_eligible', 0)} | {row.get('excluded_low_coverage', 0)} | "
                     f"{row.get('excluded_missing_model', 0)} | {coverage_text} |")
    lines += ["", "SEO scores come from the Python HTML audit. Lighthouse CLI results are skipped when unavailable or unsupported; the per-page note is in `results/seo.csv`."]
    lines += ["", "Sector, wording and answer-model splits are in `results/paired_splits.csv`. The common-cell sensitivity across A, B and C is in `results/paired_triple_intersection.csv`; it uses the same cells for all three contrasts."]
    from geo_experiment.store import read_json
    a_coverage = [(p["page_id"], (read_json(out / "versions" / p["page_id"] / "A.json", {}) or {}).get("page", {}))
                  for p in manifest["pages"]]
    lines += ["", "## Original-page text coverage", "", "A includes extractor-only text when the HTML parser misses it. Coverage is the share of unique words in the snapshot's extracted text retained in A.",
              "", "| Page | Before augmentation | Final |", "|---|---:|---:|"]
    for page_id, page_data in a_coverage:
        before = page_data.get("original_text_coverage_before_augmentation")
        after = page_data.get("original_text_coverage")
        lines.append(f"| {page_id} | {before:.3f} | {after:.3f} |" if before is not None and after is not None else f"| {page_id} | NA | NA |")
    lines += ["", "## Version summaries", "", "| Version | Mean cross rank | Top 3 | Top 5 | Retrieved | Cited | Mentioned |", "|---|---:|---:|---:|---:|---:|---:|"]
    for version in ("A", "B", "C"):
        ranks = [r for r in data["rankings"] if r.get("version") == version and r.get("ranker") == "cross" and r.get("status") == "ok"]
        contexts = [r for r in data["contexts"] if r.get("version") == version and r.get("mode") == "retrieved"]
        answers = [r for name in ("answers_qwen", "answers_claude") for r in data[name]
                   if r.get("version") == version and r.get("mode") == "retrieved" and r.get("status") in ("ok", "empty")]
        mean = lambda values: f"{sum(values) / len(values):.3f}" if values else "NA"
        lines.append(f"| {version} | {mean([r['rank'] for r in ranks if r.get('rank')])} | "
                     f"{mean([r.get('top3', 0) for r in ranks])} | {mean([r.get('top5', 0) for r in ranks])} | "
                     f"{mean([int(r.get('retrieved', False)) for r in contexts])} | "
                     f"{mean([r.get('cited', 0) for r in answers])} | {mean([r.get('mentioned', 0) for r in answers])} |")
    lines += ["", "## Calibration", ""]
    quality = Counter(r.get("quality", "unknown") for r in data["calibration"])
    lines.append(", ".join(f"{k}: {v}" for k, v in quality.items()) or "Calibration could not be established.")
    lines += ["", "| Ranker | Organic pools | Mean Spearman | Mean Kendall | Verdicts |", "|---|---:|---:|---:|---|"]
    for ranker in ("bm25", "dense", "cross"):
        rows = [r for r in data["calibration"] if r.get("ranker") == ranker]
        sp = [r["spearman"] for r in rows if r.get("spearman") is not None]
        kt = [r["kendall"] for r in rows if r.get("kendall") is not None]
        mean = lambda xs: f"{sum(xs) / len(xs):.3f}" if xs else "NA"
        verdicts = Counter(r.get("quality", "unknown") for r in rows)
        lines.append(f"| {ranker} | {len(rows)} | {mean(sp)} | {mean(kt)} | "
                     + ", ".join(f"{key}: {n}" for key, n in sorted(verdicts.items())) + " |")
    if quality.get("poor") or quality.get("could not be established"):
        lines.append("Calibration is poor or could not be established for some pools; simulated rank changes should be treated cautiously.")
    lines += ["", "## Factual accuracy", ""]
    lines += ["| Page | Version | Extraction | Rejected | Uncertain | Incomplete claims | Incomplete sections |",
              "|---|---|---|---:|---:|---:|---:|"]
    for row in sorted(data["claims_final"], key=lambda r: (r.get("page_id", ""), r.get("version", ""))):
        if row.get("status") in ("ok", "incomplete"):
            lines.append(f"| {row.get('page_id')} | {row.get('version')} | {row.get('status')} | "
                         f"{row.get('claims_n_rejected')} | {row.get('claims_n_uncertain')} | "
                         f"{row.get('n_incomplete')} | {len(row.get('incomplete_sections', []))} |")
    mention_positions = [r["first_mention_pos"] for name in ("answers_qwen", "answers_claude")
                         for r in data[name] if r.get("status") == "ok" and r.get("first_mention_pos") is not None]
    if mention_positions:
        lines.append(f"Among {len(mention_positions)} answers mentioning the target, mean first-mention sentence: "
                     f"{sum(mention_positions) / len(mention_positions):.2f}.")
    warnings = [(row["version"], x) for row in data["claims_final"]
                if row.get("version") in ("B", "C") and row.get("status") in ("ok", "incomplete")
                for x in row.get("hard_fact_warnings", [])]
    warning_counts = Counter(version for version, _ in warnings)
    lines.append(f"⚠ Possibly invented hard facts in rewrites: B: {warning_counts['B']}; C: {warning_counts['C']}.")
    for version in ("B", "C"):
        for _, item in [pair for pair in warnings if pair[0] == version][:20]:
            lines.append(f"- {version} · {item.get('claim_id')}: {item.get('text')} ({item.get('category')})")
    lines.append("Full warning list: `results/claims_final.csv` (version A rows are the original-page control).")
    rejected = [(row["version"], x) for row in data["claims_final"]
                if row.get("version") in ("B", "C") and row.get("status") in ("ok", "incomplete")
                for x in row.get("claims", [])
                if x.get("category") in ("rejected", "disputed_qwen_rejects", "disputed_claude_rejects")]
    lines += ["", f"Unsupported, contradicted or disputed examples in rewrites: {len(rejected)} claims across completed pages."]
    for version, item in rejected[:20]:
        lines.append(f"- {version} · {item.get('claim_id')}: {item.get('text')} ({item.get('qwen')} / {item.get('claude')})")
    lines += ["", "## Completion", "", "| Stage | Records |", "|---|---:|"]
    for name, rows in data.items():
        lines.append(f"| {name} | {len(rows)} |")
    answer_rows = data["answers_qwen"] + data["answers_claude"]
    grouped = sum(r.get("grouped_citations", 0) for r in answer_rows if r.get("status") == "ok")
    singles = sum(r.get("single_citations", 0) for r in answer_rows if r.get("status") == "ok")
    lines.append(f"Citation forms: {singles} single-source brackets and {grouped} grouped brackets such as [1, 3]. Citation indicators count both sources while PAWC follows the reference parser.")
    distinct_keys = {r.get("call_key") for r in answer_rows if r.get("call_key")}
    lines += ["", f"Answer records: {len(answer_rows)}; distinct cached answer calls: {len(distinct_keys)}; shared records within repeats: {max(0, len(answer_rows) - len(distinct_keys))}."]
    judged = [r for name in ("qwen", "claude") for r in data[f"claims_judged_{name}"]]
    unresolved = Counter(reason for row in judged for value in row.get("judgements", {}).values()
                         if value.get("verdict") == "unresolved" for reason in value.get("uncovered_reasons", []))
    lines += ["", "## Context budget", "", "Claim evidence windows use a conservative UTF-8 byte bound; other requests use a UTF-8 byte estimate with a 0.85 safety factor. "
              + ("Unresolved claim coverage reasons: " + ", ".join(f"{k}: {v}" for k, v in unresolved.items()) if unresolved else "No unresolved claim coverage reasons were recorded.")]
    c_warnings = sum((read_json(out / "versions" / p["page_id"] / "C_pipeline.json", {}) or {}).get("c_context_warning", 0)
                     for p in manifest["pages"])
    lines.append(f"C pipeline calls with context warnings: {c_warnings}.")
    lines += ["", "## Limitations", "", "This is a retrieval and answer simulation, not a test of live Google rankings or AI Overviews. The rankers omit backlinks, reviews, authority and other production signals. The sample is small, and pages can share queries. Judges and answer generators are LLMs, so their outputs can be wrong or variable. Snippet-only competitor fallbacks provide less information than fetched pages. Low ranker calibration limits the meaning of rank gains."]
    path = out / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
