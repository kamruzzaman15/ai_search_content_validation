"""Wording analysis (query set v2): paired statistics, pairs and the by-wording summary. Offline."""
from __future__ import annotations
import math

import pandas as pd
import pytest

from brand_study import wording

NAN = float("nan")


def test_paired_stats_hand_computed():
    # mean 0.25; deviations .25 -.25 -.5 .5 -> SS .625, var .208333, sd .456435; se .228218; t(3) 3.182446
    st = wording.paired_stats([0.5, 0.0, -0.25, 0.75])
    assert st["n"] == 4 and st["mean"] == pytest.approx(0.25)
    assert st["sd"] == pytest.approx(0.456435, abs=1e-6)
    assert st["ci_low"] == pytest.approx(-0.4763, abs=1e-3) and st["ci_high"] == pytest.approx(0.9763, abs=1e-3)
    assert (st["n_pos"], st["n_neg"], st["n_zero"]) == (2, 1, 1)


def test_paired_stats_degenerate_and_nan():
    st = wording.paired_stats([0.2, 0.2])
    assert st["ci_low"] == pytest.approx(0.2) and st["ci_high"] == pytest.approx(0.2)
    one = wording.paired_stats([0.3])
    assert one["n"] == 1 and one["mean"] == pytest.approx(0.3) and math.isnan(one["ci_low"])
    assert wording.paired_stats([NAN, 0.1, None, 0.3])["n"] == 2
    empty = wording.paired_stats([])
    assert empty["n"] == 0 and math.isnan(empty["mean"])


def test_t_crit975():
    assert wording.t_crit975(3) == pytest.approx(3.182, abs=2e-3)
    assert wording.t_crit975(10) == pytest.approx(2.228, abs=2e-3)
    assert wording.t_crit975(60) == pytest.approx(2.000, abs=2e-3)
    assert wording.t_crit975(31) == pytest.approx(2.0395, abs=2e-3)
    assert math.isnan(wording.t_crit975(0))


# --- hand-built frames ---------------------------------------------------------------------

def _status_row(run, qid, wt, pair, aio, ts, sector="coffee", qtype="local", outcome="ok"):
    return {"run": run, "query_id": qid, "sector": sector, "query_type": qtype, "city": "Tampa",
            "location": "Tampa,Florida,United States", "collected_at": ts, "superseded": False, "supersedes": "",
            "search_outcome": outcome, "aio_status": aio, "aio_detail": "", "n_organic": 0, "n_organic_domains": 0,
            "has_local_pack": False, "n_local_pack": 0, "n_aio_refs": 0, "wording_type": wt, "pair_id": pair,
            "queries_file": "queries_v2.csv"}


def _org(run, qid, cats):
    return [{"run": run, "query_id": qid, "rank": i + 1, "root_domain": f"{qid}-{run}-{i}.com", "category": c}
            for i, c in enumerate(cats)]


def _ref(run, qid, cats):
    return [{"run": run, "query_id": qid, "ref_index": i, "root_domain": f"r{qid}-{i}.com", "category": c}
            for i, c in enumerate(cats)]


def frames_two_pairs(second_run: bool = False):
    S, B = "small_local", "big_brand"
    status = [
        _status_row("v2_run1", "a_b", "best", "", "absent", "2026-11-12T12:00:00Z"),
        _status_row("v2_run1", "a_n", "natural_question", "a_b", "present_inline", "2026-11-12T12:00:30Z"),
        _status_row("v2_run1", "b_b", "best", "", "present_inline", "2026-11-12T12:01:00Z"),
        _status_row("v2_run1", "b_n", "natural_question", "b_b", "present_inline", "2026-11-12T13:31:00Z"),
        _status_row("v2_run1", "c_p", "price", "", "absent", "2026-11-12T12:02:00Z"),
    ]
    organic = (_org("v2_run1", "a_b", [S, B, B, B]) + _org("v2_run1", "a_n", [S, S, B, B])
               + _org("v2_run1", "b_b", [B, B]) + _org("v2_run1", "b_n", [S, B]) + _org("v2_run1", "c_p", [S]))
    refs = _ref("v2_run1", "b_b", [S]) + _ref("v2_run1", "b_n", [S, B]) + _ref("v2_run1", "a_n", [S])
    if second_run:
        status += [
            _status_row("v2_run2", "a_b", "best", "", "present_inline", "2026-11-13T12:00:00Z"),
            _status_row("v2_run2", "a_n", "natural_question", "a_b", "present_inline", "2026-11-13T12:00:20Z"),
            _status_row("v2_run2", "b_b", "best", "", "absent", "2026-11-13T12:01:00Z"),
            _status_row("v2_run2", "b_n", "natural_question", "b_b", "absent", "2026-11-13T12:01:20Z"),
        ]
        organic += (_org("v2_run2", "a_b", [B, B, B, B]) + _org("v2_run2", "a_n", [B, B, B, B])
                    + _org("v2_run2", "b_b", [S, B]) + _org("v2_run2", "b_n", [S, B]))
    mentions = pd.DataFrame(columns=["run", "query_id", "entity", "entity_norm", "category", "confirmed"])
    return {"query_status": pd.DataFrame(status), "organic_results": pd.DataFrame(organic),
            "aio_references": pd.DataFrame(refs), "aio_mentions": mentions,
            "local_pack": pd.DataFrame(columns=["run", "query_id", "category"])}


def _summ(summary, run, metric, sector="all", qtype="all"):
    s = summary[(summary["run"] == run) & (summary["metric"] == metric) & (summary["sector"] == sector)
                & (summary["query_type"] == qtype)]
    assert len(s) == 1
    return s.iloc[0]


def test_paired_wording_hand_example():
    pairs, summary = wording.paired_wording(frames_two_pairs(), ["v2_run1"])
    assert list(pairs["pair_id"]) == ["a_b", "b_b"] and list(pairs["natural_id"]) == ["a_n", "b_n"]
    a, b = pairs.iloc[0], pairs.iloc[1]
    # organic small share: A 1/4 -> 2/4 (+0.25); B 0/2 -> 1/2 (+0.5)
    assert (a["organic_small_best"], a["organic_small_natural"], a["organic_small_diff"]) == (0.25, 0.5, 0.25)
    assert b["organic_small_diff"] == pytest.approx(0.5)
    # AIO presence: A absent -> present (+1), B present -> present (0)
    assert a["aio_present_diff"] == 1.0 and b["aio_present_diff"] == 0.0
    # AIO sources: A's best side has no AIO -> dropped; B 1/1 -> 1/2 (-0.5)
    assert math.isnan(a["aio_ref_small_diff"]) and b["aio_ref_small_diff"] == pytest.approx(-0.5)
    assert a["gap_minutes"] == pytest.approx(0.5) and b["gap_minutes"] == pytest.approx(90.0)
    org = _summ(summary, "v2_run1", "organic_small")
    assert org["n_pairs"] == 2 and org["mean_diff"] == pytest.approx(0.375)
    assert org["mean_best"] == pytest.approx(0.125) and org["mean_natural"] == pytest.approx(0.5)
    assert (org["n_natural_higher"], org["n_best_higher"], org["n_tied"]) == (2, 0, 0)
    # paired t with n=2: 0.375 +- 12.7062 * sd(0.25, 0.5)/sqrt(2)
    half = 12.7062 * (0.125 * math.sqrt(2)) / math.sqrt(2)
    assert org["ci_low"] == pytest.approx(0.375 - half, abs=1e-6)
    ref = _summ(summary, "v2_run1", "aio_ref_small")
    assert ref["n_pairs"] == 1 and math.isnan(ref["ci_low"]) and ref["note"].startswith("n<2")
    pres = _summ(summary, "v2_run1", "aio_present")
    assert pres["mean_diff"] == pytest.approx(0.5)
    # splits with fewer than WORDING_MIN_PAIRS pairs: descriptive only (no CI)
    split = _summ(summary, "v2_run1", "organic_small", "coffee", "local")
    assert split["note"] == "n<8: descriptive only" and math.isnan(split["ci_low"])
    assert "v2 runs (pair mean)" not in set(summary["run"])  # one run only


def test_paired_wording_pooled_over_runs():
    pairs, summary = wording.paired_wording(frames_two_pairs(second_run=True), ["v2_run1", "v2_run2"])
    assert len(pairs) == 4
    pooled = _summ(summary, wording.POOLED_RUN, "organic_small")
    # per pair: A mean(0.25, 0) = 0.125; B mean(0.5, 0) = 0.25 -> mean 0.1875 over n=2 pairs (not 4 rows)
    assert pooled["n_pairs"] == 2 and pooled["mean_diff"] == pytest.approx(0.1875)
    # AIO presence: A (+1 in run1, 0 in run2) -> 0.5; B (0, 0) -> 0
    assert _summ(summary, wording.POOLED_RUN, "aio_present")["mean_diff"] == pytest.approx(0.25)


def test_paired_wording_without_pairs_or_tags():
    fr = frames_two_pairs()
    fr["query_status"] = fr["query_status"].drop(columns=["wording_type", "pair_id"])
    pairs, summary = wording.paired_wording(fr, ["v2_run1"])
    assert pairs.empty and summary.empty and list(summary.columns) == wording.PAIRED_SUMMARY_COLUMNS
    assert wording.summarize_wording(fr, ["v2_run1"]).empty


def test_summarize_wording_counts_and_shares():
    sw = wording.summarize_wording(frames_two_pairs(), ["v2_run1"])
    sel = sw[(sw["sector"] == "all") & (sw["query_type"] == "all") & (sw["surface"] == "organic")
             & (sw["category"] == "small_local") & (sw["metric"] == "domain_share")]
    by = {r.wording_type: r for r in sel.itertuples()}
    assert set(by) == {"best", "natural_question", "price"}
    assert by["best"].n_queries == 2 and by["best"].value == pytest.approx(0.125)
    assert by["natural_question"].value == pytest.approx(0.5) and by["price"].value == pytest.approx(1.0)
    rate = sw[(sw["metric"] == "aio_rate") & (sw["sector"] == "all") & (sw["query_type"] == "all")]
    rates = dict(zip(rate["wording_type"], rate["value"]))
    assert rates["best"] == pytest.approx(0.5) and rates["natural_question"] == pytest.approx(1.0)
