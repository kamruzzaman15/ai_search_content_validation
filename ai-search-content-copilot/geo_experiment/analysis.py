from __future__ import annotations
import csv
import json
from collections import defaultdict
from pathlib import Path
from geo_experiment import config
from geo_experiment.stats import page_difference, paired_summary, holm, triple_intersection, valid, matched_cell
from geo_experiment.store import JsonlStore, read_json, atomic_write_json


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def records(out):
    names = ("seo", "rankings", "calibration", "contexts", "answers_qwen", "answers_claude",
             "claims_extracted", "claims_judged_qwen", "claims_judged_claude")
    return {name: list(JsonlStore(out / f"{name}.jsonl").latest.values()) for name in names}


def current_claim_results(out, manifest, data):
    """Derive rule-dependent results from cached extraction and judge verdicts."""
    from geo_experiment.claims import partition, judge_cache_key
    from geo_experiment.hashing import canon_sha
    from geo_experiment.page import page_text
    from geo_experiment.snapshot import source_passages
    extracted = {row["key"]: row for row in data["claims_extracted"]}
    qwen = {row["key"]: row for row in data["claims_judged_qwen"]}
    claude = {row["key"]: row for row in data["claims_judged_claude"]}
    result = []
    for page in manifest["pages"]:
        page_id = page["page_id"]
        folder = out / "snapshots" / page_id
        try:
            html = (folder / "page.html").read_text(encoding="utf-8")
        except OSError:
            html = ""
        snapshot = read_json(folder / "snapshot.json", {}) or {}
        passages = source_passages(html, snapshot)
        original_text = "\n".join(p["text"] for p in passages)
        for version in ("A", "B", "C"):
            version_row = read_json(out / "versions" / page_id / f"{version}.json", {}) or {}
            if version_row.get("status") != "ok":
                continue
            page_data = version_row["page"]
            xkey = f"{page_id}:{version}:{canon_sha(page_data)}"
            source = extracted.get(xkey)
            if not source or source.get("status") not in ("ok", "incomplete"):
                continue
            jkey = judge_cache_key(xkey, source['claims_sha'])
            qrow, crow = qwen.get(jkey), claude.get(jkey)
            if not qrow or not crow or qrow.get("status") != "ok" or crow.get("status") != "ok":
                continue
            claims, summary = partition(source["claims"], qrow["judgements"], crow["judgements"],
                original_text, page_text(page_data) + "\n" +
                json.dumps(page_data.get("business", {}), ensure_ascii=False))
            if source["status"] == "incomplete":
                summary["claims_n_rejected"] = None
                summary["claims_n_uncertain"] = None
            result.append({"key": jkey, "status": source["status"], "page_id": page_id,
                "version": version, "claims": claims,
                "incomplete_sections": source.get("incomplete_sections", []), **summary})
    return result


def analyse(out, manifest, min_cell_coverage=.5, min_pairs=8, repeats=3, claude_repeats=3,
            bootstrap_reps=10000, answer_models=("qwen", "claude"), modes=("retrieved",), geo_ranker="cross"):
    out = Path(out)
    data = records(out)
    data["claims_final"] = current_claim_results(out, manifest, data)
    results_dir = out / "results"
    for name, rows in data.items():
        write_csv(results_dir / f"{name}.csv", rows)
    design = {"repeats": {"qwen": repeats, "claude": claude_repeats},
              "answer_models": list(answer_models),
              "modes": list(modes), "geo_ranker": geo_ranker,
              "min_cell_coverage": min_cell_coverage, "min_pairs": min_pairs,
              "bootstrap_reps": bootstrap_reps, "primary_family": config.PRIMARY_FAMILY}
    atomic_write_json(results_dir / "design.json", design)
    by_page = {p["page_id"]: p for p in manifest["pages"]}
    seo = defaultdict(dict)
    for row in data["seo"]:
        if row.get("status") == "ok":
            seo[row["page_id"]][row["version"]] = row
    claims = defaultdict(dict)
    for row in data["claims_final"]:
        if row.get("status") == "ok":
            claims[row["page_id"]][row["version"]] = row
    rank = defaultdict(lambda: defaultdict(dict))
    for row in data["rankings"]:
        if row.get("status") == "ok":
            rank[(row["page_id"], row["ranker"])][row["query_key"]][row["version"]] = row
    answers = {mode: defaultdict(lambda: defaultdict(dict)) for mode in ("retrieved", "forced")}
    for row in data["answers_qwen"] + data["answers_claude"]:
        if row.get("mode") in answers:
            key = (row["query_key"], row["answer_model"], row["repeat"])
            answers[row["mode"]][row["page_id"]][key][row["version"]] = row
    metrics = {
        "geo_cited_retrieved": (answers["retrieved"], "cited", answer_models),
        "geo_mentioned_retrieved": (answers["retrieved"], "mentioned", answer_models),
        "geo_pawc_retrieved": (answers["retrieved"], "pawc_target", answer_models),
        "geo_pawc_share_retrieved": (answers["retrieved"], "pawc_share", answer_models),
        "geo_first_cite_rr_retrieved": (answers["retrieved"], "first_cite_rr", answer_models),
        "geo_first_mention_rr_retrieved": (answers["retrieved"], "first_mention_rr", answer_models),
        "geo_cited_forced": (answers["forced"], "cited", answer_models),
        "geo_pawc_forced": (answers["forced"], "pawc_target", answer_models),
        "geo_pawc_share_forced": (answers["forced"], "pawc_share", answer_models),
        "geo_first_cite_rr_forced": (answers["forced"], "first_cite_rr", answer_models),
        "geo_first_mention_rr_forced": (answers["forced"], "first_mention_rr", answer_models),
        "rank_rr_cross": (rank, "rr", ()),
        "rank_rr_dense": (rank, "rr", ()),
        "rank_rr_bm25": (rank, "rr", ()),
        "seo_score_content": (seo, "seo_score_content", ()),
        "seo_score_all": (seo, "seo_score_all", ()),
        "claims_n_rejected": (claims, "claims_n_rejected", ()),
        "claims_n_uncertain": (claims, "claims_n_uncertain", ()),
    }
    pair_rows, cell_rows, summaries = [], [], []
    for metric_id, (source, field, required) in metrics.items():
        for contrast in ("C-A", "C-B", "B-A"):
            differences = []
            excluded = defaultdict(int)
            coverage_values = []
            for page_id, page in by_page.items():
                if metric_id.startswith("geo_"):
                    expected = [(q["key"], model, r) for q in page["queries"]
                                for model, n in ((m, repeats if m == "qwen" else claude_repeats) for m in answer_models)
                                for r in range(n)]
                    cells = source[page_id]
                elif metric_id.startswith("rank_"):
                    ranker = metric_id.rsplit("_", 1)[-1]
                    expected = [q["key"] for q in page["queries"]]
                    cells = source[(page_id, ranker)]
                else:
                    expected = [page_id]
                    cells = {page_id: source[page_id]}
                result = page_difference(cells, contrast, field, expected, min_cell_coverage, required)
                coverage_values.append(result["coverage"])
                excluded[result["reason"]] += 1
                if result["difference"] is not None:
                    differences.append(result["difference"])
                pair_rows.append({"metric": metric_id, "contrast": contrast, "page_id": page_id,
                    "sector": page["sector"], "difference": result["difference"],
                    "coverage": result["coverage"], "matched": result["matched"],
                    "expected": len(expected), "eligibility_reason": result["reason"],
                    "model_components": result.get("model_components", {})})
                x, y = contrast.split("-")
                for cell in expected:
                    versions = cells.get(cell, {})
                    a, b = versions.get(x), versions.get(y)
                    cell_rows.append({"metric": metric_id, "contrast": contrast, "page_id": page_id,
                        "cell": str(cell), "x_valid": valid(a, field), "y_valid": valid(b, field),
                        "matched": matched_cell(a, b, field)})
            summary = paired_summary(differences, bootstrap_reps, min_pairs=min_pairs)
            summaries.append({"metric": metric_id, "contrast": contrast, **summary,
                "pages_expected": len(by_page), "pages_eligible": excluded["eligible"],
                "excluded_low_coverage": excluded["low_coverage"], "excluded_missing_model": excluded["missing_model"],
                "mean_coverage": sum(coverage_values) / len(coverage_values) if coverage_values else None})
    adjusted = holm({f"{r['metric']}:{r['contrast']}": r["p"] for r in summaries})
    for row in summaries:
        row["holm_p"] = adjusted.get(f"{row['metric']}:{row['contrast']}")
    write_csv(results_dir / "pairs_pages.csv", pair_rows)
    write_csv(results_dir / "pairs_cells.csv", cell_rows)
    write_csv(results_dir / "paired_summary.csv", summaries)
    write_csv(results_dir / "retrieval.csv", [{k: row.get(k) for k in (
        "page_id", "query_key", "version", "mode", "repeat", "geo_ranker", "retrieved", "target_slot",
        "n_docs", "n_snippet_docs")} for row in data["contexts"]])
    split_rows = []
    for split_type in ("sector", "wording_type", "answer_model", "ranker", "mode", "stratum", "snippet_free", "empty_free"):
        values = {"sector": ("coffee", "skincare"), "wording_type": ("best", "natural_question"),
                  "answer_model": answer_models, "ranker": ("bm25", "dense", "cross"),
                  "mode": modes, "stratum": tuple(sorted({p.get("page_type", "local_business") for p in by_page.values()})),
                  "snippet_free": (True,), "empty_free": (True,)}[split_type]
        for value in values:
            for metric_id, (source, field, required) in metrics.items():
                if split_type == "answer_model" and not metric_id.startswith("geo_"):
                    continue
                if split_type in ("snippet_free", "empty_free", "mode") and not metric_id.startswith("geo_"):
                    continue
                if split_type == "mode" and not metric_id.endswith("_" + value):
                    continue
                if split_type == "ranker" and metric_id != "rank_rr_" + value:
                    continue
                if split_type == "wording_type" and not (metric_id.startswith("geo_") or metric_id.startswith("rank_")):
                    continue
                for contrast in ("C-A", "C-B", "B-A"):
                    ds = []
                    for page_id, page in by_page.items():
                        if split_type == "sector" and page["sector"] != value:
                            continue
                        if split_type == "stratum" and page.get("page_type", "local_business") != value:
                            continue
                        queries = [q for q in page["queries"] if split_type != "wording_type" or q.get("wording_type") == value]
                        if metric_id.startswith("geo_"):
                            models = (value,) if split_type == "answer_model" else answer_models
                            expected = [(q["key"], model, r) for q in queries for model in models
                                        for r in range(repeats if model == "qwen" else claude_repeats)]
                            cells = source[page_id]
                            needed = models
                            if split_type in ("snippet_free", "empty_free"):
                                cells = {cell: {version: row for version, row in versions.items()
                                        if (split_type != "snippet_free" or row.get("n_snippet_docs", 0) == 0)
                                        and (split_type != "empty_free" or row.get("status") != "empty")}
                                         for cell, versions in cells.items()}
                        elif metric_id.startswith("rank_"):
                            expected = [q["key"] for q in queries]
                            cells = source[(page_id, metric_id.rsplit("_", 1)[-1])]
                            needed = ()
                        else:
                            expected = [page_id]
                            cells = {page_id: source[page_id]}
                            needed = ()
                        result = page_difference(cells, contrast, field, expected, min_cell_coverage, needed)
                        if result["difference"] is not None:
                            ds.append(result["difference"])
                    if ds:
                        split_rows.append({"split_type": split_type, "split_value": value,
                            "metric": metric_id, "contrast": contrast,
                            **paired_summary(ds, bootstrap_reps, min_pairs=min_pairs)})
    write_csv(results_dir / "paired_splits.csv", split_rows)
    triple_rows = []
    for metric_id, (source, field, required) in metrics.items():
        if metric_id.startswith("claims_"):
            continue
        grouped = defaultdict(list)
        for page_id, page in by_page.items():
            if metric_id.startswith("geo_"):
                expected = [(q["key"], model, r) for q in page["queries"]
                            for model, n in ((m, repeats if m == "qwen" else claude_repeats) for m in answer_models)
                            for r in range(n)]
                cells = source[page_id]
            elif metric_id.startswith("rank_"):
                expected = [q["key"] for q in page["queries"]]
                cells = source[(page_id, metric_id.rsplit("_", 1)[-1])]
            else:
                expected = [page_id]
                cells = {page_id: source[page_id]}
            triple = triple_intersection(cells, field, expected, min_cell_coverage, required)
            for contrast, result in triple.items():
                if result["difference"] is not None:
                    grouped[contrast].append(result["difference"])
        for contrast, ds in grouped.items():
            triple_rows.append({"metric": metric_id, "contrast": contrast,
                                **paired_summary(ds, bootstrap_reps, min_pairs=min_pairs)})
    write_csv(results_dir / "paired_triple_intersection.csv", triple_rows)
    return data, summaries, pair_rows
