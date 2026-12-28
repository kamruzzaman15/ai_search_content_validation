from __future__ import annotations
from pathlib import Path
from brand_study import analyze, config, runs, extract
from brand_study.labeling import Labeler, load_rules, load_overrides, load_llm_overrides
from brand_study.domains import normalize_url


def freeze(runs_filter=None):
    names = sorted(p.name for p in config.raw_dir().iterdir() if p.is_dir() and p.name != "smoke") if config.raw_dir().exists() else []
    if runs_filter:
        names = [n for n in names if n in runs_filter]
    queries, _ = runs.queries_by_run(names)
    llm, _ = load_llm_overrides()
    labeler = Labeler(load_rules(), load_overrides(), llm)
    frames = analyze.build_frames(queries, names, labeler, ledger_rows=[])
    snippets = {}
    for run in names:
        for qid, wrappers in extract.load_run(run).items():
            body = (wrappers.get("search") or {}).get("response") or {}
            for result in body.get("organic_results", []) or []:
                url = normalize_url(result.get("link"))
                if url:
                    snippets[(run, qid, url)] = result.get("snippet") or ""
    query_rows = {(run, q.id): {"run": run, "query_id": q.id, "key": f"{run}:{q.id}", "query": q.query, "sector": q.sector,
        "query_type": q.query_type, "wording_type": q.wording_type or "best", "pair_id": q.pair_id,
        "city": q.city} for run, qs in queries.items() for q in qs}
    pools = {}
    for frame_name, surface in (("organic_results", "organic"), ("aio_references", "aio")):
        for row in frames[frame_name].to_dict("records"):
            key = f"{row['run']}:{row['query_id']}"
            pool = pools.setdefault(key, {})
            url = row.get("url_norm") or normalize_url(row.get("url"))
            if not url:
                continue
            item = pool.setdefault(url, {"url": row["url"], "url_norm": url, "root_domain": row.get("root_domain") or "",
                "title": row.get("title") or "", "snippet": snippets.get((row["run"], row["query_id"], url), ""),
                "organic_rank": None, "aio_ref_index": None, "surfaces": []})
            item["surfaces"].append(surface)
            item["organic_rank" if surface == "organic" else "aio_ref_index"] = row["rank" if surface == "organic" else "ref_index"]
    candidates = {}
    for frame_name, surface in (("organic_results", "organic"), ("local_pack", "local")):
        for row in frames[frame_name].to_dict("records"):
            if row.get("category") != "small_local" or not row.get("root_domain"):
                continue
            url = row.get("url") if surface == "organic" else row.get("website")
            if not url:
                continue
            key = row["root_domain"]
            qkey = f"{row['run']}:{row['query_id']}"
            q = query_rows.get((row["run"], row["query_id"]))
            if not q:
                continue
            item = candidates.setdefault(key, {"root_domain": key, "name": row.get("entity") or row.get("title") or key,
                "sector": q["sector"], "urls": [], "queries": []})
            if surface == "local" and (row.get("entity") or row.get("title")):
                item["name"] = row.get("entity") or row["title"]
            item["urls"].append({"url": url, "surface": surface, "query_key": qkey,
                                 "organic_rank": row.get("rank") if surface == "organic" else None})
            if qkey not in {x["key"] for x in item["queries"]}:
                cited = any(p.get("root_domain") == key and "aio" in p["surfaces"] for p in pools.get(qkey, {}).values())
                item["queries"].append({**q, "key": qkey, "cited": cited})
    return list(candidates.values()), {k: list(v.values()) for k, v in pools.items()}, query_rows
