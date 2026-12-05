from __future__ import annotations
import csv
import random
from pathlib import Path
from geo_experiment import config, part1
from geo_experiment.fetch import polite_get
from geo_experiment.hashing import canon_sha
from geo_experiment.snapshot import from_html, classify_page_type
from geo_experiment.store import JsonlStore, atomic_write_json, atomic_write_text, read_json


def ordered_candidates(candidates, seed=config.SEED):
    rng = random.Random(seed)
    by_sector = {sector: [] for sector in ("coffee", "skincare")}
    for item in candidates:
        if item["sector"] in by_sector:
            by_sector[item["sector"]].append(item)
    for sector in by_sector:
        rng.shuffle(by_sector[sector])
        by_sector[sector].sort(key=lambda c: (not any(u["surface"] == "organic" for u in c["urls"]),
            not any(not q["cited"] and q["query_type"] == "local" for q in c["queries"])))
    out = []
    while any(by_sector.values()):
        for sector in by_sector:
            if by_sector[sector]:
                out.append(by_sector[sector].pop(0))
    return out


def assign_queries(item, all_queries, max_queries=2):
    preferred = sorted(item["queries"], key=lambda q: (q["query_type"] != "local", q["cited"],
        q["wording_type"] == "natural_question", q["key"]))
    out = []
    for q in preferred:
        if len(out) >= max_queries:
            break
        if q["key"] not in {x["key"] for x in out}:
            out.append(q)
        for other in all_queries.values():
            if other["run"] == q["run"] and other["pair_id"] == q["query_id"] and other["key"] not in {x["key"] for x in out}:
                out.append(other)
    return out


def select(output_dir, n=30, seed=config.SEED, runs=None, limit=None, dry_run=False,
           include_product_pages=False, finalize_with_errors=False, fetcher=polite_get,
           manifest_path=None):
    out = Path(output_dir)
    manifest_path = Path(manifest_path) if manifest_path else out / "manifest.json"
    frozen = read_json(out / "candidates.json")
    pools = read_json(out / "pools_all.json")
    queries = read_json(out / "queries_all.json")
    if frozen is None:
        frozen, pools, queries = part1.freeze(runs)
        if not dry_run:
            atomic_write_json(out / "candidates.json", frozen)
            atomic_write_json(out / "pools_all.json", pools)
            atomic_write_json(out / "queries_all.json", {f"{k[0]}:{k[1]}": v for k, v in queries.items()})
        queries = {f"{k[0]}:{k[1]}": v for k, v in queries.items()}
    ordered = ordered_candidates(frozen, seed)
    progress = JsonlStore(out / "selection_progress.jsonl")
    existing = read_json(manifest_path, {"seed": seed, "pages": []})
    if existing.get("seed") != seed:
        raise ValueError(f"manifest seed is {existing.get('seed')}; reuse it or start a new experiment directory")
    selected = existing["pages"]
    selected_domains = {p["root_domain"] for p in selected}
    visited = 0
    for item in ordered:
        if len(selected) >= n or (limit is not None and visited >= limit):
            break
        domain = item["root_domain"]
        if domain in selected_domains or not progress.needs_work(domain):
            continue
        visited += 1
        urls = sorted(item["urls"], key=lambda u: (u["surface"] != "organic", u.get("organic_rank") or 999, u["url"]))
        if dry_run:
            continue
        reason = "blocked"
        for url_row in urls:
            fetch = fetcher(url_row["url"], out / "_cache" / "fetch")
            if fetch["status"] != "ok":
                message = fetch.get("error", "").lower()
                if "http 403" in message or "http 451" in message:
                    reason = "blocked_http"
                elif "robots disallow" in message:
                    reason = "robots_disallow"
                elif "non-public address" in message:
                    reason = "non_public_address"
                else:
                    reason = fetch.get("error_kind", "fetch_error")
                continue
            html = fetch["html"]
            snapshot = from_html(html, fetch["final_url"])
            if len(snapshot["raw_extracted_text"].split()) < 100:
                reason = "too_thin"
                continue
            page_type = classify_page_type(html, fetch["final_url"])
            if page_type != "local_business" and not include_product_pages:
                reason = "not_local_business"
                continue
            page_id = canon_sha([domain, fetch["final_url"]])[:12]
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "lxml")
            site_name = soup.find("meta", attrs={"property": "og:site_name"})
            ld = snapshot.get("json_ld") or {}
            if isinstance(ld, list):
                ld = next((entry for entry in ld if isinstance(entry, dict) and entry.get("name")), {})
            business_name = (ld.get("name") if isinstance(ld, dict) else None) or (
                site_name.get("content") if site_name else None) or item["name"]
            folder = out / "snapshots" / page_id
            folder.mkdir(parents=True, exist_ok=True)
            atomic_write_text(folder / "page.html", html)
            atomic_write_json(folder / "snapshot.json", snapshot)
            page = {"page_id": page_id, "root_domain": domain, "name": business_name,
                    "sector": item["sector"], "url": fetch["final_url"], "page_type": page_type,
                    "snapshot_sha": canon_sha(snapshot), "queries": assign_queries(item, queries)}
            selected.append(page)
            selected_domains.add(domain)
            progress.append({"key": domain, "status": "ok", "page_id": page_id})
            break
        else:
            status = "skipped:" + reason if reason in ("too_thin", "not_local_business", "blocked_http",
                                                       "robots_disallow", "non_public_address") else "error"
            recorded = progress.append({"key": domain, "status": status, "error_kind": reason})
            # Do not fill a later slot while an earlier candidate has a
            # retryable fetch error; that would make membership timing-dependent.
            if recorded["status"] == "error" and not finalize_with_errors:
                break
    if not dry_run:
        atomic_write_json(manifest_path, {"seed": seed, "n_target": n, "pages": selected,
            "pools_path": "pools_all.json"})
        with (out / "selection_log.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["domain", "status", "error_kind", "page_id"])
            writer.writeheader()
            for row in progress.latest.values():
                writer.writerow({"domain": row["key"], "status": row["status"],
                                 "error_kind": row.get("error_kind", ""), "page_id": row.get("page_id", "")})
    retryable = len(selected) < n and any(progress.needs_work(row["key"]) for row in progress.latest.values()
                                          if row.get("status") == "error")
    return {"selected": len(selected), "visited": visited, "pending": retryable,
            "shortfall": max(0, n - len(selected))}
