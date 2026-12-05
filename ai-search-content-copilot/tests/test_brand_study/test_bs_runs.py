"""Run manifest and run/query-file consistency (query set v2). Offline: FakeSession only."""
from __future__ import annotations
import inspect
import json
from datetime import datetime, timedelta, timezone

import pytest

from bs_helpers import FakeSession, fx, q, search_key, write_wrap
from brand_study import cache, cli, collect, config
from brand_study import runs as rr
from brand_study.config import ConfigError
from brand_study.queries import load_queries, query_set_digest


def call(argv, session=None, isatty=False, answers=("y",)):
    lines = []
    it = iter(answers)
    code = cli.main(argv, load_env=False, session_factory=(lambda: session) if session else None,
                    out=lines.append, isatty=lambda: isatty, sleep_fn=lambda s: None, input_fn=lambda p: next(it))
    return code, "\n".join(lines)


@pytest.fixture
def v1():
    return {x.id: x for x in load_queries("v1", warn=False)}


@pytest.fixture
def v2():
    return {x.id: x for x in load_queries("v2", warn=False)}


def manifest():
    p = config.run_manifest_path()
    return json.loads(p.read_text()) if p.exists() else {}


def test_default_cap_is_800():
    assert '"BRAND_STUDY_CAP", "800"' in inspect.getsource(config)
    if "BRAND_STUDY_CAP" not in __import__("os").environ:
        assert config.DEFAULT_STUDY_CAP == 800


def test_collect_records_query_file_after_confirmation(v2):
    s = FakeSession({search_key(v2["cof_l_01"]): [(200, fx("search_no_aio.json"))]})
    code, text = call(["collect", "--run", "v2_run1", "--query-ids", "cof_l_01", "--retries", "0", "--yes"], s)
    assert code == 0, text
    assert "query file: queries_v2.csv (100 queries" in text and "will record on first search" in text
    m = manifest()["v2_run1"]
    assert m["queries_file"] == "queries_v2.csv" and m["n_queries"] == 100 and m["source"] == "collect"
    assert m["query_set_digest"] == query_set_digest(list(v2.values()))
    assert m["queries_path"] == "brand_study/data/queries_v2.csv"
    meta = cache.read_cached(cache.cache_path("v2_run1", "cof_l_01", "search"))["_meta"]
    assert meta["queries_file"] == "queries_v2.csv" and meta["query_set_digest"] == m["query_set_digest"]
    # a second invocation finds the record
    code, text = call(["collect", "--run", "v2_run1", "--dry-run", "--no-account"])
    assert code == 0 and "run v2_run1: recorded" in text


def test_dry_run_and_cancel_record_nothing(v2):
    code, text = call(["collect", "--run", "v2_run1", "--dry-run", "--no-account"])
    assert code == 0 and "query file: queries_v2.csv" in text
    assert "DRY RUN: would spend <= 210 searches" in text and "of cap 800" in text
    assert not config.run_manifest_path().exists()
    s = FakeSession()
    code, text = call(["collect", "--run", "v2_run1", "--query-ids", "cof_l_01"], s, isatty=True, answers=("n",))
    assert code == 2 and "cancelled" in text and s.paid_calls() == []
    assert not config.run_manifest_path().exists()


def test_refuses_switching_query_file(v2):
    s = FakeSession({search_key(v2["cof_l_01"]): [(200, fx("search_no_aio.json"))]})
    assert call(["collect", "--run", "v2_run1", "--query-ids", "cof_l_01", "--retries", "0", "--yes"], s)[0] == 0
    n_paid = len(s.paid_calls())
    for argv in (["collect", "--run", "v2_run1", "--queries", "v1", "--dry-run", "--no-account"],
                 ["collect", "--run", "v2_run1", "--queries", "v1", "--query-ids", "cof_l_01", "--yes"]):
        code, text = call(argv, s)
        assert code == 3 and "was collected with queries_v2.csv (100 queries)" in text
        assert "refusing to collect it with queries_v1.csv" in text
    assert len(s.paid_calls()) == n_paid


def test_legacy_run1_inferred_and_v2_refused(v1):
    write_wrap(config.raw_dir(), "run1", v1["cof_l_01"], "search", fx("search_no_aio.json"))
    rec = rr.recorded_for("run1")
    assert rec["queries_file"] == "queries_v1.csv" and rec["source"] == "legacy_inferred"
    s = FakeSession()
    code, text = call(["collect", "--run", "run1", "--queries", "v2", "--dry-run", "--no-account"], s)
    assert code == 3 and "refusing" in text and s.paid_calls() == []
    code, text = call(["collect", "--run", "run1", "--dry-run", "--no-account"], s)
    assert code == 0 and "recorded (legacy, inferred)" in text and "would spend <= 108" in text
    assert not config.run_manifest_path().exists()


def test_legacy_inference_needs_exact_v1_match():
    write_wrap(config.raw_dir(), "run1", q("cof_l_01", "some other text in Tampa"), "search", fx("search_no_aio.json"))
    assert rr.recorded_for("run1") is None
    write_wrap(config.raw_dir(), "custom", q(), "search", fx("search_no_aio.json"))
    assert rr.recorded_for("custom") is None  # not a legacy run label


def test_record_recovered_from_cache_meta(v2):
    s = FakeSession({search_key(v2["cof_l_01"]): [(200, fx("search_no_aio.json"))]})
    assert call(["collect", "--run", "v2_run1", "--query-ids", "cof_l_01", "--retries", "0", "--yes"], s)[0] == 0
    config.run_manifest_path().unlink()
    rec = rr.recorded_for("v2_run1")
    assert rec["queries_file"] == "queries_v2.csv" and rec["source"] == "cache_meta"
    with pytest.raises(ConfigError, match="refusing"):
        rr.check_collect("v2_run1", config.DEFAULT_QUERIES, list(load_queries("v1", warn=False)))


def test_corrupt_manifest_is_an_error():
    p = config.run_manifest_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{not json")
    with pytest.raises(ConfigError, match="not valid JSON"):
        rr.recorded_for("run1")


def test_default_resolution():
    assert rr.resolve_for_run("v2_run1").name == "queries_v2.csv"
    assert rr.resolve_for_run("v2_extra").name == "queries_v2.csv"
    assert rr.resolve_for_run("run1").name == "queries_v1.csv"
    assert rr.resolve_for_run("smoke").name == "queries_v1.csv"
    assert rr.resolve_for_run("run1", "v2").name == "queries_v2.csv"
    code, text = call(["collect", "--run", "run1", "--dry-run", "--no-account"])
    assert code == 0 and "query file: queries_v1.csv (50 queries" in text and "would spend <= 110" in text


def test_spacing_uses_run_sequences(v2):
    newest = datetime(2026, 11, 12, 12, tzinfo=timezone.utc)
    write_wrap(config.raw_dir(), "v2_run1", v2["cof_l_01"], "search", fx("search_no_aio.json"),
               collected_at="2026-11-12T12:00:00Z")
    msg = collect.spacing_problem("v2_run2", 12, now=newest + timedelta(hours=2))
    assert msg and "v2_run1" in msg and "force-spacing" in msg
    assert collect.spacing_problem("v2_run2", 12, now=newest + timedelta(hours=13)) is None
    write_wrap(config.raw_dir(), "run2", v2["cof_l_01"], "search", fx("search_no_aio.json"),
               collected_at="2026-11-12T12:00:00Z")
    assert collect.spacing_problem("v2_run1", 12, now=newest + timedelta(hours=1)) is None
    assert collect.previous_in_sequence("run2") == "run1" and collect.previous_in_sequence("smoke") is None


def test_plan_keeps_pairs_adjacent_and_warns_on_split(v2):
    qs = list(load_queries("v2", warn=False))
    plan = collect.build_plan(qs, "v2_run1", sector="coffee")
    ids = [it.query.id for it in plan]
    assert ids.index("cof_b_nq01") == ids.index("cof_b_01") + 1
    assert ids.index("cof_l_nq12") == ids.index("cof_l_12") + 1
    assert not any(it.warnings for it in plan)
    plan = collect.build_plan(qs, "v2_run1", query_ids=["cof_b_nq01"])
    assert plan[0].warnings == ["pair split: cof_b_nq01 planned without cof_b_01 (not selected)"]
    write_wrap(config.raw_dir(), "v2_run1", v2["cof_b_01"], "search", fx("search_no_aio.json"),
               collected_at="2026-11-12T08:00:00Z")
    plan = collect.build_plan(qs, "v2_run1", query_ids=["cof_b_01", "cof_b_nq01"])
    assert [it.action for it in plan] == ["skip", "search"]
    assert plan[1].warnings == ["pair split: cof_b_nq01 planned without cof_b_01 (cached 2026-11-12T08:00:00Z)"]
    assert "WARNING: 1 pair(s) split" in collect.format_plan(plan)


def test_queries_by_run(v1, tmp_path):
    write_wrap(config.raw_dir(), "run1", v1["cof_l_01"], "search", fx("search_no_aio.json"))
    by_run, labels = rr.queries_by_run(["run1", "v2_run1"])
    assert len(by_run["run1"]) == 50 and len(by_run["v2_run1"]) == 100
    assert labels == {"run1": "queries_v1.csv (legacy, inferred)", "v2_run1": "queries_v2.csv"}
    tags = {x.id: x.wording_type for x in by_run["run1"]}  # enriched from queries_v2.csv
    assert tags["cof_l_01"] == "best" and tags["cof_b_05"] == "other" and tags["cof_l_13"] == "specific_need"
    # an explicit v2 file for run1: restricted to run1's 50 recorded ids
    by_run, _ = rr.queries_by_run(["run1"], "v2")
    assert len(by_run["run1"]) == 50 and not any(x.pair_id for x in by_run["run1"])
    # an explicit file that changes a recorded query is refused
    bad = tmp_path / "bad.csv"
    text = config.DEFAULT_QUERIES.read_text().replace("best coffee shop in Tampa,", "coffee shops Tampa,")
    bad.write_text(text)
    with pytest.raises(ConfigError, match="does not contain the same query"):
        rr.queries_by_run(["run1"], str(bad))
    union = rr.union_queries(rr.queries_by_run(["run1", "v2_run1"])[0])
    assert len(union) == 100


def test_union_queries_conflict():
    with pytest.raises(ConfigError, match="different texts"):
        rr.union_queries({"a": [q()], "b": [q(text="other text in Tampa")]})


def test_analyze_v2_runs_to_out_dir(v2, tmp_path):
    s = FakeSession({search_key(v2["cof_l_01"]): [(200, fx("search_inline_aio.json"))],
                     search_key(v2["cof_l_nq01"]): [(200, fx("search_no_aio.json"))]})
    code, text = call(["collect", "--run", "v2_run1", "--query-ids", "cof_l_01,cof_l_nq01", "--retries", "0",
                       "--yes"], s)
    assert code == 0, text
    assert [c["q"] for c in s.paid_calls()] == ["best coffee shop in Tampa", "where can I get good coffee in Tampa?"]
    out = tmp_path / "results_v2"
    code, text = call(["analyze", "--runs", "v2_run1,v2_run2", "--out-dir", str(out)])
    assert code == 0, text
    report = (out / "report.md").read_text()
    for name in ("summary_by_wording.csv", "wording_pairs.csv", "wording_paired_summary.csv", "query_status.csv"):
        assert (out / name).exists()
    assert not (config.results_dir() / "report.md").exists()
    assert "Query files: v2_run1=queries_v2.csv, v2_run2=queries_v2.csv" in report
    assert "## Does wording matter?" in report and "v2_run1: 2 of 100 queries collected" in report
    assert "| v2_run1 | organic small/local share | 1 |" in report
