"""Which query file each run was collected with, and the checks that keep a run on one query-file version.

The manifest (`outputs/brand_study/run_manifest.json`) sits outside `raw/<run>/`, so `load_run` never sees it.
Each cached search `_meta` also carries `queries_file` and `query_set_digest` (written by `collect`), so the
record can be recovered if the manifest is lost. Runs collected before the manifest existed (run1, run2, smoke)
are inferred as `queries_v1.csv` when every cached query matches it exactly.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Callable

from brand_study import cache, config
from brand_study.config import ConfigError
from brand_study.queries import Query, load_queries, query_set_digest, resolve_query_path

LEGACY_RUNS = config.DEFAULT_RUNS + ("smoke",)


# --- Manifest file -------------------------------------------------------------------

def read_manifest(path: Path | None = None) -> dict:
    path = Path(path or config.run_manifest_path())
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ConfigError(f"{path}: not valid JSON ({exc}); fix or delete it (records are re-inferred from the "
                          f"cache)")
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a JSON object")
    return data


def _write_manifest(data: dict, path: Path | None = None) -> Path:
    path = Path(path or config.run_manifest_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _display_path(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(config.PROJECT_ROOT))
    except ValueError:
        return str(p)


def _from_display(text: str) -> Path:
    p = Path(text)
    return p if p.is_absolute() else config.PROJECT_ROOT / p


def meta_extra(path: Path, queries: list[Query]) -> dict:
    """Provenance merged into every cached `_meta` of a collect."""
    return {"queries_file": Path(path).name, "queries_path": _display_path(path),
            "query_set_digest": query_set_digest(queries)}


def record_run(run: str, path: Path, queries: list[Query], source: str = "collect") -> dict:
    """Write the run's record unless an equal record (same digest, written by collect) exists."""
    data = read_manifest()
    old = data.get(run)
    digest = query_set_digest(queries)
    if old and old.get("query_set_digest") == digest and old.get("source") == source:
        return old
    entry = {**meta_extra(path, queries), "file_sha256": file_sha256(path), "n_queries": len(queries),
             "recorded_at_utc": cache.utc_now(), "source": source}
    data[run] = entry
    _write_manifest(data)
    return entry


# --- Inference ------------------------------------------------------------------------

def _cached_search_metas(run: str, root: Path | None = None) -> list[dict]:
    out = []
    for p in cache.iter_run_files(run, root):
        parts = p.name.split(".")
        if len(parts) == 3 and parts[1] == "search":
            out.append((cache.read_cached(p) or {}).get("_meta", {}))
    return out


def recorded_for(run: str, root: Path | None = None) -> dict | None:
    """The run's query-file record: manifest, else cached `_meta` provenance, else legacy v1 inference."""
    entry = read_manifest().get(run)
    if entry:
        return entry
    metas = _cached_search_metas(run, root)
    tagged = [m for m in metas if m.get("query_set_digest") and m.get("queries_file")]
    if tagged:
        (name, rel, digest), _ = Counter((m["queries_file"], m.get("queries_path") or "", m["query_set_digest"])
                                         for m in tagged).most_common(1)[0]
        return {"queries_file": name, "queries_path": rel, "query_set_digest": digest, "source": "cache_meta"}
    if run in LEGACY_RUNS and metas:
        v1 = load_queries(config.DEFAULT_QUERIES, warn=False)
        known = {(q.id, q.query, q.location) for q in v1}
        if all((m.get("query_id"), m.get("query"), m.get("location")) in known for m in metas):
            return {"queries_file": config.DEFAULT_QUERIES.name,
                    "queries_path": _display_path(config.DEFAULT_QUERIES),
                    "query_set_digest": query_set_digest(v1), "file_sha256": file_sha256(config.DEFAULT_QUERIES),
                    "n_queries": len(v1), "source": "legacy_inferred"}
    return None


def validate_label(run: str) -> None:
    if not re.match(config.RUN_LABEL_RE, run or ""):
        raise ConfigError(f"invalid run label {run!r} (expected {config.RUN_LABEL_RE})")


def default_alias(run: str) -> str:
    return config.RUN_QUERY_DEFAULTS.get(run) or ("v2" if run.startswith("v2_") else "v1")


def resolve_for_run(run: str, explicit: str | None = None, root: Path | None = None) -> Path:
    """Explicit `--queries` wins; else the file recorded for the run (if still on disk); else the run default."""
    if explicit:
        return resolve_query_path(explicit)
    rec = recorded_for(run, root)
    if rec and rec.get("queries_path"):
        p = _from_display(rec["queries_path"])
        if p.exists():
            return p
    return resolve_query_path(default_alias(run))


def check_collect(run: str, path: Path, queries: list[Query], root: Path | None = None) -> str:
    """Refuse to collect a run with a query set other than the one it was collected with."""
    validate_label(run)
    rec = recorded_for(run, root)
    digest = query_set_digest(queries)
    if rec is None:
        return "will record on first search"
    if rec.get("query_set_digest") != digest:
        n = f" ({rec['n_queries']} queries)" if rec.get("n_queries") else ""
        raise ConfigError(f"run {run} was collected with {rec.get('queries_file')}{n}; refusing to collect it with "
                          f"{Path(path).name}. Use the same --queries, or a new run label.")
    src = rec.get("source")
    return "recorded" + (" (legacy, inferred)" if src == "legacy_inferred" else "")


# --- Per-run query lists (analysis, labeling) -------------------------------------------

def _label(rec: dict | None, path: Path) -> str:
    if rec is None:
        return Path(path).name
    suffix = {"legacy_inferred": " (legacy, inferred)", "cache_meta": " (from cache)"}.get(rec.get("source"), "")
    return f"{rec.get('queries_file') or Path(path).name}{suffix}"


def _enrich(queries: list[Query]) -> list[Query]:
    """Untagged (v1) queries take wording_type/pair_id from queries_v2.csv by id, when text and location match."""
    if all(q.wording_type for q in queries) or not Path(config.QUERIES_V2).exists():
        return queries
    try:
        v2 = {q.id: q for q in load_queries(config.QUERIES_V2, warn=False)}
    except ConfigError:
        return queries
    out = []
    for q in queries:
        t = v2.get(q.id)
        if not q.wording_type and t is not None and (t.query, t.location) == (q.query, q.location):
            q = Query(q.id, q.sector, q.query, q.query_type, q.city, q.location, q.notes, t.wording_type, t.pair_id)
        out.append(q)
    return out


def queries_by_run(runs, explicit: str | None = None, root: Path | None = None,
                   log: Callable[[str], None] | None = None) -> tuple[dict[str, list[Query]], dict[str, str]]:
    """run -> its query list, and run -> a short label of the query file (for the report header)."""
    log = log or (lambda s: None)
    by_run: dict[str, list[Query]] = {}
    labels: dict[str, str] = {}
    cache_files: dict[Path, list[Query]] = {}

    def load(p: Path) -> list[Query]:
        p = Path(p)
        if p not in cache_files:
            cache_files[p] = load_queries(p, warn=False)
        return cache_files[p]

    for run in runs:
        rec = recorded_for(run, root)
        rec_path = _from_display(rec["queries_path"]) if rec and rec.get("queries_path") else None
        if rec is not None and (rec_path is None or not rec_path.exists()):
            raise ConfigError(f"run {run} was collected with {rec.get('queries_file')} but "
                              f"{rec.get('queries_path') or 'its path'} is missing; pass --queries")
        if rec is None:
            path = resolve_query_path(explicit) if explicit else resolve_query_path(default_alias(run))
            qs = load(path)
        else:
            recorded = load(rec_path)
            if query_set_digest(recorded) != rec.get("query_set_digest"):
                log(f"WARNING: {rec_path.name} changed since run {run} was collected (query texts, ids or "
                    f"locations differ from the recorded set)")
            elif rec.get("file_sha256") and rec["file_sha256"] != file_sha256(rec_path):
                log(f"WARNING: {rec_path.name} was edited since run {run} was recorded (notes or tags; the "
                    f"collected queries are unchanged)")
            path, qs = rec_path, recorded
            if explicit and resolve_query_path(explicit).resolve() != rec_path.resolve():
                path = resolve_query_path(explicit)
                other = {q.id: q for q in load(path)}
                bad = [q.id for q in recorded if q.id not in other or
                       (other[q.id].query, other[q.id].location) != (q.query, q.location)]
                if bad:
                    raise ConfigError(f"run {run} was collected with {rec.get('queries_file')}; {path.name} does "
                                      f"not contain the same query for ids {bad[:5]}"
                                      + (f" (+{len(bad) - 5} more)" if len(bad) > 5 else ""))
                qs = [other[q.id] for q in recorded]  # the explicit file's tags, restricted to the recorded ids
        by_run[run] = _enrich(list(qs))
        labels[run] = _label(rec, path)
    return by_run, labels


def union_queries(by_run: dict[str, list[Query]]) -> list[Query]:
    """All queries once (by id); the same id with a different text or location is an error."""
    seen: dict[str, Query] = {}
    for qs in by_run.values():
        for q in qs:
            old = seen.get(q.id)
            if old is None:
                seen[q.id] = q
            elif (old.query, old.location) != (q.query, q.location):
                raise ConfigError(f"query id {q.id} has different texts across runs ({old.query!r} vs {q.query!r})")
    return list(seen.values())


def files_label(labels: dict[str, str]) -> str:
    return ", ".join(f"{run}={name}" for run, name in labels.items())
