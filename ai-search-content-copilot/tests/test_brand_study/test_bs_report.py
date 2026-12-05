from __future__ import annotations

import re

import pandas as pd

from bs_helpers import fx, q, write_wrap
from brand_study import analyze
from brand_study.labeling import Labeler, load_rules
from brand_study.report import build_report, headline_provisional, md_table, write_report


def _report(tmp_path, fixture, query, overrides=None, threshold=0.10):
    root = tmp_path / "raw"
    write_wrap(root, "run1", query, "search", fx(fixture))
    labeler = Labeler(load_rules(), overrides or {})
    fr = analyze.run_analysis([query], ["run1", "run2"], labeler, root=root, out_dir=tmp_path / "res",
                              threshold=threshold, ledger_rows=[{"kind": "search", "reason": "normal"}])
    return fr, build_report(fr, ["run1", "run2"], ledger_rows=[{"kind": "search", "reason": "normal"}],
                            threshold=threshold)


def test_md_table():
    t = md_table(pd.DataFrame({"a": [1.0, float("nan")], "b": ["x|y", True]}))
    assert t.splitlines()[0] == "| a | b |"
    assert "| 1.00 | x\\|y |" in t and "| n/a | yes |" in t
    assert md_table(pd.DataFrame()) == "_(no rows)_"


def test_report_provisional_banner_and_sections(tmp_path):
    fr, text = _report(tmp_path, "search_inline_aio.json", q())
    assert headline_provisional(fr["summary_by_segment"])
    assert text.startswith("> **PROVISIONAL:")
    assert "observational, not causal" in text
    assert "Operational test" in text and "**small_local**" in text
    assert "undercount small businesses" in text
    assert "run2 not collected yet" in text
    assert "SerpApi searches used (ledger attempts, whole study): 1" in text
    for section in ("## AI Overview rate", "## Big vs small/local visibility", "## Overlap", "## Local pack",
                    "## Labeling coverage", "## Limitations", "## Method notes"):
        assert section in text
    path = write_report(text, tmp_path / "res")
    assert path.read_text(encoding="utf-8") == text


def test_report_without_banner_when_resolved(tmp_path):
    query = q("cof_b_01", "best coffee beans for espresso", "coffee", "broad")
    fr, text = _report(tmp_path, "search_no_aio.json", query, {("domain", "smallroaster.com"): "small_local"})
    assert not headline_provisional(fr["summary_by_segment"])
    assert "PROVISIONAL" not in text.split("## Big vs small")[0]
    assert "observational, not causal" in text


def test_label_origin_grouping():
    from brand_study.report import label_origin
    assert label_origin("override") == "human" and label_origin("local_pack_website:override") == "human"
    assert label_origin("llm_unanimous") == "llm" and label_origin("llm_majority") == "llm"
    assert label_origin("local_pack_website:llm_unanimous") == "llm"
    assert label_origin("llm_unanimous_confirm") == "llm_confirm"
    for s in ("domain_rule", "parent_domain_rule", "name_rule", "platform_hosted", "tld",
              "local_pack_website:domain_rule"):
        assert label_origin(s) == "rules"
    assert label_origin("none") == "unlabeled" and label_origin("unconfirmed") == "unlabeled"


def test_llm_share_sentence():
    from collections import Counter
    from brand_study.report import llm_share_sentence
    t = llm_share_sentence(Counter({"rules": 6, "llm": 3, "llm_confirm": 1, "unlabeled": 10}),
                           {"policy": "unanimous", "prompt_version": "v1-abc"})
    assert t.startswith("40.0% of labeled rows (20.0% of all rows) came from the LLM judges: 30.0% labelled by the "
                        "LLM and 10.0% rule categories confirmed by the LLM (policy: unanimous, prompt v1-abc).")


def test_report_llm_disclaimer_and_coverage(tmp_path):
    root = tmp_path / "raw"
    query = q()
    write_wrap(root, "run1", query, "search", fx("search_inline_aio.json"))
    rules = load_rules()
    plain = analyze.run_analysis([query], ["run1"], Labeler(rules), root=root, out_dir=tmp_path / "a", ledger_rows=[])
    text0 = build_report(plain, ["run1"], ledger_rows=[])
    assert "**LLM labels:" not in text0 and "LLM labels loaded (`llm_label_overrides.csv`): 0" in text0
    assert "0.0% of labeled rows" in text0 and "| total |" in text0
    llm = {("domain", "indiecafe.com"): ("small_local", "llm_unanimous")}
    fr = analyze.run_analysis([query], ["run1"], Labeler(rules, {}, llm), root=root, out_dir=tmp_path / "b",
                              ledger_rows=[])
    text = build_report(fr, ["run1"], ledger_rows=[], llm_overrides_count=1,
                        llm_meta={"policy": "unanimous", "prompt_version": "v1-x",
                                  "validation_summary": "accepted-label accuracy 0.90 (n=18, policy unanimous); "
                                                        "big-brand bias (accepted LLM labels): no evidence of "
                                                        "big-brand bias",
                                  "runs_note": "the LLM labels were made from runs run1 but runs run1,run2 are being "
                                               "analysed"})
    head = text.split("## Category definitions")[0]
    assert "**LLM labels: 1 LLM labels" in head and "big-brand bias" in head
    m = re.search(r"decided the label of (\d+) rows", head)
    assert m and int(m.group(1)) > 0
    assert "accepted-label accuracy 0.90" in head and "made from runs run1" in head
    assert "came from the LLM judges" in text and "WARNING: the LLM labels were made" in text
    assert "small blinded human sample" in text
    # Review round 3: a loaded LLM label that a human override now beats is reported as loaded, not as applied.
    fr2 = analyze.run_analysis([query], ["run1"], Labeler(rules, {("domain", "indiecafe.com"): "small_local"}, llm),
                               root=root, out_dir=tmp_path / "c", ledger_rows=[])
    head2 = build_report(fr2, ["run1"], ledger_rows=[], llm_overrides_count=1).split("## Category definitions")[0]
    assert "**LLM labels: 1 LLM labels" in head2 and "decided the label of 0 rows" in head2


# --- Does wording matter? (query set v2) -----------------------------------------------------

def _v2_frames(tmp_path, runs_queries, name="w"):
    """runs_queries: run -> [(Query, fixture, collected_at)]."""
    root = tmp_path / f"raw_{name}"
    for run, items in runs_queries.items():
        for query, fixture, ts in items:
            write_wrap(root, run, query, "search", fx(fixture), collected_at=ts)
    qmap = {run: [x[0] for x in items] for run, items in runs_queries.items()}
    runs = list(runs_queries)
    fr = analyze.run_analysis(qmap, runs, Labeler(load_rules()), root=root, out_dir=tmp_path / f"res_{name}",
                              ledger_rows=[])
    return fr, runs


def _v2q():
    from brand_study.queries import load_queries
    return {x.id: x for x in load_queries("v2", warn=False)}


def test_report_wording_section_with_pairs(tmp_path):
    v2 = _v2q()
    fr, runs = _v2_frames(tmp_path, {"v2_run1": [
        (v2["cof_l_01"], "search_inline_aio.json", "2026-11-12T12:00:00Z"),
        (v2["cof_l_nq01"], "search_no_aio.json", "2026-11-12T12:00:20Z"),
        (v2["skn_b_01"], "search_no_aio.json", "2026-11-12T12:01:00Z"),
        (v2["skn_b_nq01"], "search_inline_aio.json", "2026-11-12T12:01:15Z"),
        (v2["skn_b_pr01"], "search_no_aio.json", "2026-11-12T12:02:00Z")]})
    assert len(fr["wording_pairs"]) == 2
    text = build_report(fr, runs, queries_file="v2_run1=queries_v2.csv", ledger_rows=[])
    sec = text.split("## Does wording matter?")[1].split("## Overlap")[0]
    assert "**Cells are small: 38 pairs per run at most" in sec
    assert "### Visibility by wording type" in sec and "| v2_run1 all/all | natural_question | 2 |" in sec
    assert "| v2_run1 all/all | price | 1 |" in sec and "price n=1" in sec
    assert "### Paired comparison (natural - best, same run)" in sec and "| n pairs |" in sec
    assert "| v2_run1 | AIO shown | 2 | 50.0% | 50.0% | +0.0 pp |" in sec
    assert "descriptive only" in sec  # splits with n < 8
    assert "Pair timing, v2_run1: median gap between pair members 0.3 min; 0 of 2 pairs" in sec
    assert "Query files: v2_run1=queries_v2.csv" in text
    assert "Wording cells are small" in text.split("## Limitations")[1]
    assert "days after the v1 runs" not in text  # v2 runs only: no time-effect warning


def test_report_wording_section_v1_only(tmp_path):
    fr, text = _report(tmp_path, "search_inline_aio.json", q())
    assert "## Does wording matter?" in text
    assert "No natural-question pairs in these runs (collected with queries_v1.csv)" in text
    assert "| run1 all/all | untagged | 1 |" in text  # a hand-built query not tagged via queries_v2.csv
    for section in ("## AI Overview rate", "## Big vs small/local visibility", "## Run-to-run stability",
                    "## Local pack", "## Labeling coverage", "## Limitations", "## Method notes"):
        assert section in text
    assert text.index("## Big vs small") < text.index("## Does wording matter?") < text.index("## Overlap")


def test_report_mixed_v1_v2_runs_adds_time_effect_limitation(tmp_path):
    from brand_study.queries import load_queries
    v1 = {x.id: x for x in load_queries("v1", warn=False)}
    v2 = _v2q()
    fr, runs = _v2_frames(tmp_path, {
        "run1": [(v1["cof_l_01"], "search_inline_aio.json", "2026-11-01T12:00:00Z")],
        "v2_run1": [(v2["cof_l_01"], "search_inline_aio.json", "2026-11-12T12:00:00Z"),
                    (v2["cof_l_nq01"], "search_no_aio.json", "2026-11-12T12:00:20Z")]}, name="mixed")
    assert set(fr["wording_pairs"]["run"]) == {"v2_run1"}
    assert not fr["stability_by_query"].empty  # run1 vs v2_run1 on the shared id; no KeyError on the rest
    text = build_report(fr, runs, ledger_rows=[])
    sec = text.split("## Does wording matter?")[1].split("## Overlap")[0]
    assert "**Warning: runs collected with v1 and v2 query files are analysed together." in sec
    lim = text.split("## Limitations")[1]
    assert "v2 runs were collected days after the v1 runs" in lim and "does not have this problem" in lim


def test_stability_table_skips_ids_missing_in_second_run(tmp_path):
    v2 = _v2q()
    fr, _ = _v2_frames(tmp_path, {
        "v2_run1": [(v2["cof_l_01"], "search_no_aio.json", "2026-11-12T12:00:00Z"),
                    (v2["cof_l_nq01"], "search_no_aio.json", "2026-11-12T12:00:20Z")],
        "v2_run2": [(v2["cof_l_01"], "search_no_aio.json", "2026-11-13T12:00:00Z")]}, name="stab")
    st = fr["query_status"]
    st2 = st[~((st["run"] == "v2_run2") & (st["query_id"] == "cof_l_nq01"))]
    tab = analyze.stability_table(st2, fr["organic_results"], fr["aio_references"], fr["aio_mentions"],
                                  "v2_run1", "v2_run2")
    assert list(tab["query_id"]) == ["cof_l_01"]


def test_report_old_frames_without_wording_keys(tmp_path):
    fr, _ = _report(tmp_path, "search_inline_aio.json", q())
    old = {k: v for k, v in fr.items() if k not in ("summary_by_wording", "wording_pairs", "wording_paired_summary")}
    text = build_report(old, ["run1", "run2"], ledger_rows=[])
    assert "_wording analysis not available_" in text and "## Method notes" in text
