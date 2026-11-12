"""Does question wording change which businesses appear? (query set v2)

Two views:
- `summarize_wording`: the usual visibility metrics split by `wording_type`. Different wording types cover
  different topics (only best <-> natural_question pairs hold the topic constant), so this is descriptive.
- `paired_wording`: each natural question against its v1 "best" partner, collected in the same run seconds
  apart. Per pair: natural - best for the small/local share on each surface and for AIO presence; then the mean
  difference with a paired-t 95% CI over pairs. With two or more runs, a pooled row averages each pair's
  per-run differences first, so the pair stays the unit (no pseudo-replication).
"""
from __future__ import annotations
import math
from datetime import datetime, timezone

import pandas as pd

from brand_study import config
from brand_study.analyze import (NAN, PRESENT, SHOWN, SUMMARY_COLUMNS, _aio_rate_rows, _domain_items,
                                 _mention_items, _per_query, _segment_status, _segments, _surface_rows)

WORDING_ORDER = config.WORDING_TYPES + ("untagged",)
METRICS = ("organic_small", "aio_ref_small", "aio_mention_small", "aio_present")
METRIC_LABELS = {"organic_small": "organic small/local share", "aio_ref_small": "AIO sources small/local share",
                 "aio_mention_small": "AIO mentions small/local share", "aio_present": "AIO shown"}
PAIR_COLUMNS = (["run", "pair_id", "natural_id", "sector", "query_type", "city", "gap_minutes"]
                + [f"{m}_{side}" for m in METRICS for side in ("best", "natural", "diff")])
PAIRED_SUMMARY_COLUMNS = ["run", "sector", "query_type", "metric", "n_pairs", "mean_best", "mean_natural",
                          "mean_diff", "ci_low", "ci_high", "n_natural_higher", "n_best_higher", "n_tied", "note"]
POOLED_RUN = "v2 runs (pair mean)"
OK_OUTCOMES = ("ok", "no_results")
TIE_EPS = 1e-12

# Two-sided 95% critical values of Student's t (df 1-30).
_T975 = (12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281,
         2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860,
         2.0796, 2.0739, 2.0687, 2.0639, 2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423)
_Z975 = 1.959964


def t_crit975(df: int) -> float:
    """t quantile 0.975: exact table for df <= 30, Cornish-Fisher expansion above (error < 1e-3)."""
    if df < 1:
        return NAN
    if df <= 30:
        return _T975[int(df) - 1]
    z = _Z975
    return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)


def paired_stats(diffs) -> dict:
    """n, mean, sample sd, paired-t 95% CI and sign counts. NaN values are dropped; n < 2 gives a NaN CI."""
    xs = [float(x) for x in diffs if x is not None and x == x]
    n = len(xs)
    out = {"n": n, "mean": NAN, "sd": NAN, "ci_low": NAN, "ci_high": NAN,
           "n_pos": sum(1 for x in xs if x > TIE_EPS), "n_neg": sum(1 for x in xs if x < -TIE_EPS)}
    out["n_zero"] = n - out["n_pos"] - out["n_neg"]
    if n == 0:
        return out
    mean = sum(xs) / n
    out["mean"] = mean
    if n >= 2:
        sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1))
        half = t_crit975(n - 1) * sd / math.sqrt(n)
        out.update(sd=sd, ci_low=mean - half, ci_high=mean + half)
    return out


# --- Visibility by wording type ----------------------------------------------------------

def _tagged_status(status: pd.DataFrame) -> pd.DataFrame | None:
    if status.empty or "wording_type" not in status:
        return None
    st = status.copy()
    st["wording_type"] = st["wording_type"].fillna("").astype(str).replace("", "untagged")
    return st


def wording_types_in(values) -> list[str]:
    present = set(values)
    return [w for w in WORDING_ORDER if w in present] + sorted(present - set(WORDING_ORDER))


def summarize_wording(frames: dict, runs, threshold: float = config.DEFAULT_PROVISIONAL_THRESHOLD) -> pd.DataFrame:
    cols = ["wording_type"] + SUMMARY_COLUMNS
    status = frames["query_status"]
    st = _tagged_status(status)
    if st is None:
        return pd.DataFrame(columns=cols)
    organic_items = _domain_items(frames["organic_results"], "rank")
    ref_items = _domain_items(frames["aio_references"], "ref_index")
    mention_items, unconfirmed = _mention_items(frames["aio_mentions"])
    rows = []
    for seg in _segments(status, runs):
        seg_status = _segment_status(st, *seg)
        for wt in wording_types_in(seg_status["wording_type"]):
            sub = seg_status[seg_status["wording_type"] == wt]
            ok_keys = [(r.run, r.query_id) for r in sub[sub["search_outcome"].isin(OK_OUTCOMES)].itertuples()]
            present_keys = [(r.run, r.query_id) for r in sub[sub["aio_status"].isin(PRESENT)].itertuples()]
            part = (_surface_rows(seg, "organic", ok_keys, organic_items, {}, threshold)
                    + _surface_rows(seg, "aio_reference", present_keys, ref_items, {}, threshold)
                    + _surface_rows(seg, "aio_mention", present_keys, mention_items, unconfirmed, threshold)
                    + _aio_rate_rows(seg, sub))
            for r in part:
                r["wording_type"] = wt
            rows += part
    return pd.DataFrame(rows, columns=cols)


# --- Paired comparison -----------------------------------------------------------------------

def _parse_ts(s) -> datetime | None:
    try:
        return datetime.strptime(str(s), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _gap_minutes(a, b) -> float:
    ta, tb = _parse_ts(a), _parse_ts(b)
    return abs((ta - tb).total_seconds()) / 60 if ta and tb else NAN


def _side_values(r, organic_items, ref_items, mention_items, unconfirmed) -> dict:
    """One pair member's per-query values (NaN when the metric is undefined for it)."""
    key = (r.run, r.query_id)
    present = r.aio_status in PRESENT

    def share(items, unc, valid):
        return _per_query(items[key], unc.get(key, 0), "small_local")["share"] if valid else NAN  # NaN if E == 0
    return {
        "organic_small": share(organic_items, {}, r.search_outcome in OK_OUTCOMES),
        "aio_ref_small": share(ref_items, {}, present),
        "aio_mention_small": share(mention_items, unconfirmed, present),
        "aio_present": 1.0 if r.aio_status in SHOWN else 0.0 if r.aio_status in ("absent", "error") else NAN,
    }


def _scopes():
    return ([("all", "all")] + [(s, "all") for s in config.SECTORS] + [("all", t) for t in config.QUERY_TYPES]
            + [(s, t) for s in config.SECTORS for t in config.QUERY_TYPES])


def _summary_rows(run_label: str, df: pd.DataFrame, min_pairs: int) -> list[dict]:
    rows = []
    for sector, qtype in _scopes():
        sub = df
        if sector != "all":
            sub = sub[sub["sector"] == sector]
        if qtype != "all":
            sub = sub[sub["query_type"] == qtype]
        if sub.empty:
            continue
        split = sector != "all" or qtype != "all"
        for m in METRICS:
            valid = sub[sub[f"{m}_diff"].notna()]
            st = paired_stats(list(valid[f"{m}_diff"]))
            note, lo, hi = "", st["ci_low"], st["ci_high"]
            if split and st["n"] < min_pairs:
                note, lo, hi = f"n<{min_pairs}: descriptive only", NAN, NAN
            elif st["n"] < 2:
                note = "n<2: no CI"
            rows.append({
                "run": run_label, "sector": sector, "query_type": qtype, "metric": m, "n_pairs": st["n"],
                "mean_best": float(valid[f"{m}_best"].mean()) if len(valid) else NAN,
                "mean_natural": float(valid[f"{m}_natural"].mean()) if len(valid) else NAN,
                "mean_diff": st["mean"], "ci_low": lo, "ci_high": hi, "n_natural_higher": st["n_pos"],
                "n_best_higher": st["n_neg"], "n_tied": st["n_zero"], "note": note})
    return rows


def _pooled(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per pair: the mean over runs (where the metric is defined) of best, natural and diff."""
    rows = []
    for pid, g in pairs.groupby("pair_id", sort=True):
        first = g.iloc[0]
        row = {"run": POOLED_RUN, "pair_id": pid, "natural_id": first["natural_id"], "sector": first["sector"],
               "query_type": first["query_type"], "city": first["city"], "gap_minutes": float(g["gap_minutes"].max())}
        for m in METRICS:
            v = g[g[f"{m}_diff"].notna()]
            for side in ("best", "natural", "diff"):
                row[f"{m}_{side}"] = float(v[f"{m}_{side}"].mean()) if len(v) else NAN
        rows.append(row)
    return pd.DataFrame(rows, columns=PAIR_COLUMNS)


def paired_wording(frames: dict, runs, min_pairs: int = config.WORDING_MIN_PAIRS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per run x pair, summary per run x scope x metric). diff = natural - best."""
    status = frames["query_status"]
    empty = pd.DataFrame(columns=PAIR_COLUMNS), pd.DataFrame(columns=PAIRED_SUMMARY_COLUMNS)
    st = _tagged_status(status)
    if st is None or "pair_id" not in st:
        return empty
    organic_items = _domain_items(frames["organic_results"], "rank")
    ref_items = _domain_items(frames["aio_references"], "ref_index")
    mention_items, unconfirmed = _mention_items(frames["aio_mentions"])
    rows = []
    for run in runs:
        s = st[st["run"] == run]
        by_id = {r.query_id: r for r in s.itertuples()}
        for r in s.itertuples():
            if r.wording_type != "natural_question" or not r.pair_id:
                continue
            b = by_id.get(r.pair_id)
            if b is None or r.search_outcome == "" or b.search_outcome == "":
                continue  # pair not (fully) collected in this run
            vb = _side_values(b, organic_items, ref_items, mention_items, unconfirmed)
            vn = _side_values(r, organic_items, ref_items, mention_items, unconfirmed)
            row = {"run": run, "pair_id": b.query_id, "natural_id": r.query_id, "sector": b.sector,
                   "query_type": b.query_type, "city": b.city, "gap_minutes": _gap_minutes(r.collected_at,
                                                                                         b.collected_at)}
            for m in METRICS:
                row[f"{m}_best"], row[f"{m}_natural"] = vb[m], vn[m]
                row[f"{m}_diff"] = vn[m] - vb[m]  # NaN on either side drops the pair from this metric only
            rows.append(row)
    pairs = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    if pairs.empty:
        return empty
    summary = []
    pair_runs = [r for r in runs if (pairs["run"] == r).any()]
    for run in pair_runs:
        summary += _summary_rows(run, pairs[pairs["run"] == run], min_pairs)
    if len(pair_runs) >= 2:
        summary += _summary_rows(POOLED_RUN, _pooled(pairs), min_pairs)
    return pairs, pd.DataFrame(summary, columns=PAIRED_SUMMARY_COLUMNS)
