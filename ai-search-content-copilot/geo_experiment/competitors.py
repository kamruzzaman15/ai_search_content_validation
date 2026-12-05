from __future__ import annotations
from pathlib import Path
from geo_experiment.docview import doc_view
from geo_experiment.fetch import polite_get
from geo_experiment.hashing import canon_sha
from geo_experiment.store import JsonlStore, read_json


def collect(output_dir, manifest, limit=None, dry_run=False, fetcher=polite_get, refetch=False):
    out = Path(output_dir)
    pools = read_json(out / "pools_all.json", {})
    keys = {q["key"] for page in manifest["pages"] for q in page["queries"]}
    store = JsonlStore(out / "competitors.jsonl")
    done = 0
    for qkey in sorted(keys):
        for doc in pools.get(qkey, []):
            key = doc["url_norm"]
            if not refetch and not store.needs_work(key):
                continue
            if limit is not None and done >= limit:
                return done
            done += 1
            if dry_run:
                continue
            fetched = fetcher(doc["url"], out / "_cache" / "fetch", refetch=True) if refetch else fetcher(
                doc["url"], out / "_cache" / "fetch")
            if fetched["status"] == "ok":
                view = doc_view(fetched["html"], doc["title"] + " " + doc.get("snippet", ""))
                source = "snippet" if view["text_source"] == "fallback" else "html"
            else:
                old = store.effective(key)
                reason = fetched.get("error", "").lower()
                terminal = ("robots disallow" in reason or "http 403" in reason or
                            "http 451" in reason or "not html" in reason or
                            "unsupported url" in reason or "non-public address" in reason or
                            "too many redirects" in reason or "html body too large" in reason)
                if not terminal and (old or {}).get("attempts", 0) < 2:
                    store.append({"key": key, "status": "error", "error_kind": fetched.get("error_kind", "fetch_error"),
                                  "error": fetched.get("error", "")})
                    continue
                view = {"title": doc["title"], "text": doc["title"] + " " + doc.get("snippet", ""),
                        "rank_text": doc["title"] + " " + doc.get("snippet", ""),
                        "context_text": doc["title"] + " " + doc.get("snippet", ""), "text_source": "snippet"}
                source = "snippet"
            store.append({"key": key, "status": "ok", "view": view, "text_source": source,
                          "fallback_reason": fetched.get("error_kind") if fetched["status"] != "ok" else "",
                          "doc_sha": canon_sha([view, source, "v1"])})
    return done
