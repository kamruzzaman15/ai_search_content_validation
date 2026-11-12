from __future__ import annotations
import csv
import hashlib
import json
import re
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from brand_study import config
from brand_study.config import ConfigError

ID_RE = re.compile(r"^[a-z0-9_]+$")
REQUIRED_COLUMNS = ("id", "sector", "query", "query_type", "city")


@dataclass(frozen=True)
class Query:
    id: str
    sector: str
    query: str
    query_type: str
    city: str
    location: str
    notes: str = ""
    wording_type: str = ""  # "" when the file has no wording_type column (v1)
    pair_id: str = ""       # natural_question only: id of the paired `best` query


def _location_for(query_type: str, city: str) -> str:
    if query_type == "local":
        return config.CITY_LOCATIONS[city]
    return config.STATE_LOCATION


def _city_mentioned(text: str, city: str) -> bool:
    t = text.lower()
    variants = {city.lower(), city.lower().replace("st. ", "st "), city.lower().replace("st. ", "saint ")}
    return any(v in t for v in variants) or "near me" in t


def resolve_query_path(value: Path | str | None) -> Path:
    """`v1`/`v2` map to the shipped query files; anything else is a path."""
    if value is None:
        return Path(config.DEFAULT_QUERIES)
    if isinstance(value, str) and value in config.QUERY_ALIASES:
        return Path(config.QUERY_ALIASES[value])
    return Path(value)


def normalized_text(text: str) -> str:
    """Lowercase, collapse whitespace, strip trailing ?.! (for the duplicate check)."""
    return re.sub(r"\s+", " ", text.lower()).strip().rstrip("?.! ").strip()


def _starts_with_best(text: str) -> bool:
    return text.lower().startswith("best ")


def load_queries(path: Path | str = config.DEFAULT_QUERIES, warn: bool = True) -> list[Query]:
    path = resolve_query_path(path)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ConfigError(f"{path.name}: missing columns {missing}")
        tagged = "wording_type" in (reader.fieldnames or [])
        rows = list(reader)

    errors: list[str] = []
    out: list[Query] = []
    seen_ids: set[str] = set()
    seen_pairs: dict[tuple[str, str], str] = {}
    line_of: dict[str, str] = {}
    for i, row in enumerate(rows, start=2):  # header is line 1
        qid = (row.get("id") or "").strip()
        sector = (row.get("sector") or "").strip()
        text = (row.get("query") or "").strip()
        qtype = (row.get("query_type") or "").strip()
        city = (row.get("city") or "").strip()
        where = f"{path.name} line {i}"
        if not ID_RE.match(qid):
            errors.append(f"{where}: invalid id {qid!r}")
        elif qid in seen_ids:
            errors.append(f"{where}: duplicate id {qid!r}")
        seen_ids.add(qid)
        if sector not in config.SECTORS:
            errors.append(f"{where}: invalid sector {sector!r}")
        if qtype not in config.QUERY_TYPES:
            errors.append(f"{where}: invalid query_type {qtype!r}")
        if not text:
            errors.append(f"{where}: empty query")
        if qtype == "local":
            if not city:
                errors.append(f"{where}: local query needs a city")
                continue
            if city not in config.CITY_LOCATIONS:
                errors.append(f"{where}: city {city!r} not in CITY_LOCATIONS")
                continue
            if warn and text and not _city_mentioned(text, city):
                warnings.warn(f"{where}: local query text names neither {city!r} nor 'near me'")
        elif qtype == "broad" and city:
            errors.append(f"{where}: broad query must have an empty city")
        wording = (row.get("wording_type") or "").strip() if tagged else ""
        pair_id = (row.get("pair_id") or "").strip() if tagged else ""
        if tagged:
            errors += _wording_row_errors(where, text, wording, pair_id)
            if warn and wording == "natural_question" and text:
                if re.search(r"\bbest\b", text.lower()):
                    warnings.warn(f"{where}: natural question contains the word 'best'")
                if not text.endswith("?"):
                    warnings.warn(f"{where}: natural question does not end with '?'")
        elif (row.get("pair_id") or "").strip():
            errors.append(f"{where}: pair_id needs a wording_type column")
        if qtype not in config.QUERY_TYPES:
            continue
        location = _location_for(qtype, city)
        pair = (normalized_text(text), location)
        if text and pair in seen_pairs:
            errors.append(f"{where}: same query text and location as {seen_pairs[pair]!r}")
        seen_pairs[pair] = qid
        line_of[qid] = where
        out.append(Query(qid, sector, text, qtype, city, location, (row.get("notes") or "").strip(),
                         wording, pair_id))

    if tagged:
        errors += _pair_errors(out, line_of)
    if errors:
        raise ConfigError("query file invalid:\n  " + "\n  ".join(errors))
    if warn and out:
        # Relative to an even split (v1: 25 +- 5 per sector, as before; v2: 50 +- 10).
        expected = len(out) / len(config.SECTORS)
        for sector, n in Counter(q.sector for q in out).items():
            if abs(n - expected) > max(5, 0.2 * expected):
                warnings.warn(f"{path.name}: sector {sector!r} has {n} queries (expected about {expected:g})")
    return out


def _wording_row_errors(where: str, text: str, wording: str, pair_id: str) -> list[str]:
    errors = []
    if wording not in config.WORDING_TYPES:
        return [f"{where}: invalid wording_type {wording!r} (allowed: {', '.join(config.WORDING_TYPES)})"]
    if text and _starts_with_best(text) and wording != "best":
        errors.append(f"{where}: text starts with 'best' but wording_type is {wording!r} (must be 'best')")
    if text and wording == "best" and not _starts_with_best(text):
        errors.append(f"{where}: wording_type 'best' needs a text that starts with 'best '")
    if wording == "natural_question" and not pair_id:
        errors.append(f"{where}: natural_question needs a pair_id")
    if pair_id and wording != "natural_question":
        errors.append(f"{where}: pair_id is only allowed on natural_question rows (got {wording!r})")
    return errors


def _pair_errors(queries: list[Query], line_of: dict[str, str]) -> list[str]:
    """Second pass (pairs may point forward or backward)."""
    errors = []
    by_id = {q.id: q for q in queries}
    claimed: dict[str, str] = {}
    for q in queries:
        if not q.pair_id:
            continue
        where = line_of.get(q.id, q.id)
        if q.pair_id == q.id:
            errors.append(f"{where}: {q.id} cannot pair with itself")
            continue
        target = by_id.get(q.pair_id)
        if target is None:
            errors.append(f"{where}: pair_id {q.pair_id!r} is not a query id in this file")
            continue
        if target.wording_type != "best":
            errors.append(f"{where}: pair_id {q.pair_id!r} is a {target.wording_type!r} query, not 'best'")
            continue
        for attr in ("sector", "city", "query_type"):
            if getattr(q, attr) != getattr(target, attr):
                errors.append(f"{where}: {attr} {getattr(q, attr)!r} differs from its pair {target.id} "
                              f"({getattr(target, attr)!r})")
        if q.pair_id in claimed:
            errors.append(f"{where}: {q.pair_id} is already paired with {claimed[q.pair_id]} "
                          f"(each best query pairs with at most one natural question; {claimed[q.pair_id]} and "
                          f"{q.id} both point to it)")
        else:
            claimed[q.pair_id] = q.id
    return errors


def query_set_digest(queries: list[Query]) -> str:
    """sha256 over what decides collection (id, text, type, city, location); notes and tags do not change it."""
    rows = sorted((q.id, q.query, q.query_type, q.city, q.location) for q in queries)
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode("utf-8")).hexdigest()


def partners(queries: list[Query]) -> dict[str, str]:
    """Both directions: natural id -> best id and best id -> natural id."""
    out = {}
    for q in queries:
        if q.pair_id:
            out[q.id] = q.pair_id
            out[q.pair_id] = q.id
    return out


def pair_adjacent_order(queries: list[Query]) -> list[Query]:
    """File order, except that each natural question sits right after its best partner (when both are present)."""
    ids = {q.id for q in queries}
    follower: dict[str, list[Query]] = {}
    for q in queries:
        if q.pair_id and q.pair_id in ids:
            follower.setdefault(q.pair_id, []).append(q)
    moved = {q.id for qs in follower.values() for q in qs}
    out = []
    for q in queries:
        if q.id in moved:
            continue
        out.append(q)
        out += follower.get(q.id, [])
    return out


def query_counts(queries: list[Query]) -> dict[str, Counter]:
    counts = {
        "sector": Counter(q.sector for q in queries),
        "sector_type": Counter(f"{q.sector}/{q.query_type}" for q in queries),
        "city": Counter(q.city for q in queries if q.city),
    }
    if any(q.wording_type for q in queries):
        counts["wording_type"] = Counter(q.wording_type for q in queries)
        counts["sector_wording"] = Counter(f"{q.sector}/{q.wording_type}" for q in queries)
        counts["pairs"] = Counter(f"{q.sector}/{q.query_type}" for q in queries if q.pair_id)
    return counts
