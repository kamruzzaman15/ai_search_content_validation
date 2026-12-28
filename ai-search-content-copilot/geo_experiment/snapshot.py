from __future__ import annotations
import json
import re
import trafilatura
from bs4 import BeautifulSoup, NavigableString
from src.webpage_extractor import _extract_bullets, _extract_headings, _extract_json_ld, _extract_paragraphs, _extract_tables
from geo_experiment.jsonld import local_entity, is_local_type


def from_html(html: str, url: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    desc = soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
    text = trafilatura.extract(html, include_tables=True, include_links=False) or ""
    return {"source_url": url, "page_title": soup.title.get_text(" ", strip=True) if soup.title else "",
            "meta_description": desc.get("content", "") if desc else "", "headings": _extract_headings(soup),
            "paragraphs": _extract_paragraphs(soup), "bullets": _extract_bullets(soup),
            "tables": _extract_tables(soup), "json_ld": local_entity(soup), "raw_extracted_text": text}


def classify_page_type(html: str, url: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    ld = local_entity(soup) or _extract_json_ld(soup)
    ld_type = str(ld.get("@type", "")).lower()
    if "product" in ld_type or re.search(r"/(products?|items?)/", url, re.I):
        return "product"
    text = soup.get_text(" ", strip=True).lower()
    if is_local_type(ld.get("@type")):
        return "local_business"
    if soup.find("a", href=re.compile(r"^(tel:|mailto:)", re.I)) or re.search(r"\b(hours|directions|visit us|our location)\b", text):
        return "local_business"
    return "local_business" if url.rstrip("/").count("/") <= 2 else "unknown"


def source_passages(html: str, snapshot: dict, max_words=80) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    parts = []
    # Join inline text under its nearest visible block. A text node per
    # passage loses phrases split by links/spans (especially hours).
    blocks = {}
    block_order = []
    for node in soup.descendants:
        if not isinstance(node, NavigableString):
            continue
        if any(parent.name in ("script", "style", "noscript", "svg", "template") or
               parent.has_attr("hidden") or parent.get("aria-hidden") == "true" or
               "display:none" in str(parent.get("style", "")).replace(" ", "").lower()
               for parent in node.parents if getattr(parent, "name", None)):
            continue
        value = " ".join(str(node).split())
        if value:
            block = next((parent for parent in node.parents if getattr(parent, "name", None) in
                          ("p", "li", "td", "th", "address", "h1", "h2", "h3", "h4", "h5", "h6", "div", "header", "footer")), None)
            key = id(block) if block is not None else id(node)
            if key not in blocks:
                blocks[key] = []
                block_order.append(key)
            blocks[key].append(value)
    parts.extend(" ".join(blocks[key]) for key in block_order)
    for tag in soup.find_all("a", href=re.compile(r"^(tel:|mailto:)", re.I)):
        parts.append(tag["href"])
    for value in (snapshot.get("page_title", ""), snapshot.get("meta_description", "")):
        if value:
            parts.append(value)
    # The extractor returns only one JSON-LD object on some pages. Preserve
    # every public structured-data block as evidence for addresses and hours.
    parsed_blocks = []
    for script in soup.find_all("script", type=re.compile(r"application/ld\+json", re.I)):
        try:
            data = json.loads(script.string or script.get_text())
        except (TypeError, ValueError):
            continue
        parsed_blocks.append(json.dumps(data, ensure_ascii=False, sort_keys=True))
    # A snapshot entity may be extracted from inside @graph or a list. In that
    # case its own JSON is a duplicate of evidence in the complete script.
    if parsed_blocks:
        parts.extend(parsed_blocks)
    elif snapshot.get("json_ld"):
        parts.append(json.dumps(snapshot["json_ld"], ensure_ascii=False, sort_keys=True))
    for tag in soup.find_all("img"):
        if tag.get("alt"):
            parts.append(tag["alt"])
    # Include table cells that the DOM walk did not expose (for malformed
    # markup or extractor-only tables), without duplicating ordinary cells.
    visible = {" ".join(p.split()).casefold() for p in parts}
    for table in snapshot.get("tables", []):
        for row in table:
            for cell in row:
                value = " ".join(str(cell).split())
                if value and value.casefold() not in visible:
                    parts.append(value)
                    visible.add(value.casefold())
    if snapshot.get("raw_extracted_text"):
        dom_text = " ".join(" ".join(parts).casefold().split())
        for line in snapshot["raw_extracted_text"].splitlines():
            clean = " ".join(line.split())
            if clean and clean.casefold() not in dom_text:
                parts.append(clean)
    seen = set()
    out = []
    for part in parts:
        part = " ".join(str(part).split())
        key = part.casefold()
        if not part or key in seen:
            continue
        seen.add(key)
        words = part.split()
        parent_id = str(len(out))
        for i in range(0, len(words), max_words):
            chunk = " ".join(words[i:i + max_words])
            for start in range(0, len(chunk), 1000):
                out.append({"id": str(len(out)), "text": chunk[start:start + 1000],
                            "parent_passage_id": parent_id, "parent_text": part})
    return out
