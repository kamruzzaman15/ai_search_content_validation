from __future__ import annotations
import math
import random
from collections import defaultdict
from scipy.stats import wilcoxon, rankdata
from geo_experiment.config import PRIMARY_FAMILY, SEED


def valid(row, metric):
    return row is not None and row.get("status") in ("ok", "empty") and row.get(metric) is not None and math.isfinite(float(row[metric]))


def matched_cell(a, b, metric):
    return (valid(a, metric) and valid(b, metric) and
            a.get("mode") == b.get("mode") and a.get("geo_ranker") == b.get("geo_ranker") and
            a.get("pool_sha") == b.get("pool_sha") and a.get("rank_cfg_sha") == b.get("rank_cfg_sha"))


def page_difference(cells, contrast, metric, expected, min_coverage=.5, required_models=()):
    """Cell maps (query, model, repeat) -> version -> record."""
    x, y = contrast.split("-")
    matched = []
    for key in expected:
        versions = cells.get(key, {})
        a, b = versions.get(x), versions.get(y)
        if not matched_cell(a, b, metric):
            continue
        matched.append((key, float(a[metric]) - float(b[metric])))
    coverage = len(matched) / len(expected) if expected else 0.
    models = {key[1] for key, _ in matched if len(key) > 1}
    if coverage < min_coverage:
        return {"difference": None, "coverage": coverage, "reason": "low_coverage", "matched": len(matched)}
    if not set(required_models) <= models:
        return {"difference": None, "coverage": coverage, "reason": "missing_model", "matched": len(matched)}
    if not matched:
        return {"difference": None, "coverage": coverage, "reason": "no_cells", "matched": 0}
    if matched and isinstance(matched[0][0], tuple) and len(matched[0][0]) > 1:
        by_model = defaultdict(lambda: defaultdict(list))
        for key, delta in matched:
            by_model[key[1]][key[0]].append(delta)
        model_means = {model: sum(sum(vals) / len(vals) for vals in queries.values()) / len(queries)
                       for model, queries in by_model.items()}
        diff = sum(model_means.values()) / len(model_means)
    else:
        model_means = {}
        diff = sum(delta for _, delta in matched) / len(matched)
    return {"difference": diff, "coverage": coverage, "reason": "eligible", "matched": len(matched),
            "model_components": model_means}


def paired_summary(differences, reps=10000, seed=SEED, min_pairs=8):
    ds = [float(x) for x in differences if x is not None and math.isfinite(float(x))]
    n = len(ds)
    if not n:
        return {"n": 0, "mean_difference": None, "ci_low": None, "ci_high": None, "p": 1., "rank_biserial": None}
    mean = sum(ds) / n
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(ds, k=n)) / n for _ in range(reps))
    lo = means[int(.025 * (reps - 1))]
    hi = means[int(.975 * (reps - 1))]
    p = float(wilcoxon(ds, zero_method="pratt").pvalue) if n >= min_pairs and any(ds) else 1.
    nonzero = [x for x in ds if x]
    if nonzero:
        ranks = rankdata([abs(x) for x in nonzero])
        pos = sum(r for x, r in zip(nonzero, ranks) if x > 0)
        neg = sum(r for x, r in zip(nonzero, ranks) if x < 0)
        rb = float((pos - neg) / (pos + neg))
    else:
        rb = 0.
    return {"n": n, "n_nonzero": len(nonzero), "mean_difference": mean, "ci_low": lo, "ci_high": hi,
            "p": p, "rank_biserial": rb, "estimable": n >= min_pairs}


def holm(primary_p):
    ps = [(metric, float(primary_p.get(metric, 1.))) for metric in PRIMARY_FAMILY]
    out = {}
    running = 0.
    for i, (metric, p) in enumerate(sorted(ps, key=lambda x: x[1])):
        running = max(running, min(1., (len(ps) - i) * p))
        out[metric] = running
    return out


def triple_intersection(cells, metric, expected, min_coverage=.5, required_models=()):
    filtered = {}
    for key in expected:
        versions = cells.get(key, {})
        if all(valid(versions.get(v), metric) for v in ("A", "B", "C")):
            rows = [versions[v] for v in ("A", "B", "C")]
            if len({r.get("mode") for r in rows}) == 1 and len({r.get("geo_ranker") for r in rows}) == 1 and \
               len({r.get("pool_sha") for r in rows}) == 1 and len({r.get("rank_cfg_sha") for r in rows}) == 1:
                filtered[key] = versions
    return {c: page_difference(filtered, c, metric, expected, min_coverage, required_models)
            for c in ("C-A", "C-B", "B-A")}
