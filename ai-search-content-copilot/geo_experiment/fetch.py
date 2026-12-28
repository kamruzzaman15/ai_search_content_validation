from __future__ import annotations
import hashlib
import re
import socket
from pathlib import Path
from urllib.parse import urljoin, urlsplit
import requests
from bs4 import UnicodeDammit
from urllib.robotparser import RobotFileParser
from brand_study.llm_evidence import _check_public, FetchRefused
from brand_study import config as bs_config
from geo_experiment.store import atomic_write_json, read_json


def robots_allowed(url: str, cache_dir: Path, session=None, resolver=socket.getaddrinfo) -> bool:
    parts = urlsplit(url)
    if not parts.hostname or parts.scheme not in ("http", "https"):
        return False
    key = hashlib.sha256(f"{parts.scheme}://{parts.netloc}".encode()).hexdigest()
    path = Path(cache_dir) / ("robots-" + key + ".json")
    cached = read_json(path)
    if cached is None:
        _check_public(parts.hostname, resolver)
        session = session or requests.Session()
        robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
        response = session.get(robots_url, headers={"User-Agent": bs_config.FETCH_USER_AGENT},
                               timeout=bs_config.FETCH_TIMEOUT, allow_redirects=False)
        try:
            if response.status_code in (401, 403):
                cached = {"text": "User-agent: *\nDisallow: /"}
            elif response.status_code >= 500:
                raise FetchRefused(f"robots HTTP {response.status_code}")
            elif response.status_code in (301, 302, 303, 307, 308):
                cached = {"text": "User-agent: *\nDisallow: /"}
            elif response.status_code >= 400:
                cached = {"text": ""}
            else:
                cached = {"text": response.text[:100000]}
        finally:
            response.close()
        atomic_write_json(path, cached)
    parser = RobotFileParser()
    parser.parse(cached["text"].splitlines())
    return parser.can_fetch(bs_config.FETCH_USER_AGENT, url)


def polite_get(url: str, cache_dir: Path, session=None, resolver=socket.getaddrinfo, refetch=False):
    """Fetch public HTML with manual, checked redirects and a durable URL cache."""
    path = Path(cache_dir) / (hashlib.sha256(url.encode()).hexdigest() + ".json")
    if not refetch:
        old = read_json(path)
        if old and old.get("status") == "ok":
            return old
    session = session or requests.Session()
    current = url
    chain = []
    try:
        for hop in range(bs_config.FETCH_MAX_REDIRECTS + 1):
            parts = urlsplit(current)
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise FetchRefused("unsupported URL")
            _check_public(parts.hostname, resolver)
            if not robots_allowed(current, cache_dir, session, resolver):
                raise FetchRefused("robots disallow")
            chain.append(current)
            response = session.get(current, headers={"User-Agent": bs_config.FETCH_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml"}, timeout=bs_config.FETCH_TIMEOUT,
                allow_redirects=False, stream=True)
            try:
                if response.status_code in (301, 302, 303, 307, 308) and response.headers.get("Location"):
                    if hop == bs_config.FETCH_MAX_REDIRECTS:
                        raise FetchRefused("too many redirects")
                    current = urljoin(current, response.headers["Location"])
                    continue
                if response.status_code >= 400:
                    raise FetchRefused(f"HTTP {response.status_code}")
                ctype = response.headers.get("Content-Type", "").lower()
                if "html" not in ctype:
                    raise FetchRefused(f"not HTML: {ctype}")
                chunks, size = [], 0
                for chunk in response.iter_content(65536):
                    size += len(chunk)
                    if size > bs_config.FETCH_MAX_BYTES:
                        raise FetchRefused("HTML body too large")
                    chunks.append(chunk)
                body = b"".join(chunks)
                # requests defaults text/html without a charset to ISO-8859-1.
                # Detect from the original bytes instead of trusting that default.
                declared = re.search(r"(?:^|;)\s*charset\s*=\s*[\"']?([^;\s\"']+)",
                                     response.headers.get("Content-Type", ""), re.I)
                if declared:
                    try:
                        decoded = body.decode(declared.group(1))
                    except (LookupError, UnicodeError):
                        decoded = UnicodeDammit(body, is_html=True).unicode_markup
                else:
                    decoded = UnicodeDammit(body, is_html=True).unicode_markup
                if decoded is None:
                    decoded = body.decode("utf-8", errors="replace")
                rec = {"status": "ok", "url": url, "final_url": current, "redirects": chain,
                       "html": decoded}
                atomic_write_json(path, rec)
                return rec
            finally:
                response.close()
    except (requests.RequestException, FetchRefused, OSError) as exc:
        return {"status": "error", "url": url, "error_kind": type(exc).__name__, "error": str(exc), "redirects": chain}
