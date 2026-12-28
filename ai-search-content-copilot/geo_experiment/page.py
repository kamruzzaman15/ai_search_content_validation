from __future__ import annotations
import re
from bs4 import BeautifulSoup
from geo_experiment.jsonld import local_entity

ORIGINAL_PARSER_VERSION = "a_parser_v2"


def parse_original(html: str, snapshot: dict) -> dict:
    soup = BeautifulSoup(html, "lxml")
    original_business = local_entity(soup)
    images = [{"src": x.get("src", ""), "alt": x.get("alt", "")} for x in soup.find_all("img") if x.get("src")]
    for tag in soup.find_all(["nav", "script", "style", "noscript", "template"]):
        tag.decompose()
    sections = []
    current = {"heading": "", "body": []}
    for tag in soup.find_all(["h2", "h3", "p", "li", "address", "td", "th", "div"]):
        if tag.name in ("p", "li", "address", "td", "th", "div") and tag.find_parent(["p", "li", "address", "td", "th"]):
            continue
        if tag.name == "div":
            # Only use divs that contain direct text and no other selected
            # block; otherwise their descendants would be duplicated.
            if tag.find(["p", "li", "address", "td", "th", "div", "h2", "h3"]):
                continue
        text = tag.get_text(" ", strip=True)
        if not text:
            continue
        if tag.name in ("h2", "h3"):
            if current["body"] or current["heading"]:
                sections.append({"heading": current["heading"], "body": "\n".join(current["body"])})
            current = {"heading": text, "body": []}
        else:
            current["body"].append(text)
    if current["body"] or current["heading"]:
        sections.append({"heading": current["heading"], "body": "\n".join(current["body"])})
    source_lines = [" ".join(line.split()) for line in snapshot.get("raw_extracted_text", "").splitlines() if line.strip()]
    represented = " ".join(s["heading"] + " " + s["body"] for s in sections).casefold()
    # Keep extractor-only text in A as well as in the evidence shown to B/C.
    missing = [line for line in source_lines if line.casefold() not in represented]
    if missing:
        sections.append({"heading": "", "body": "\n".join(missing)})
    if not sections:
        sections = [{"heading": "", "body": snapshot.get("raw_extracted_text", "")}]
    source_words = set(re.findall(r"\w+", " ".join(source_lines).casefold()))
    pre_words = set(re.findall(r"\w+", represented))
    pre_coverage = len(source_words & pre_words) / len(source_words) if source_words else 1.0
    page_words = set(re.findall(r"\w+", " ".join(s["heading"] + " " + s["body"] for s in sections).casefold()))
    coverage = len(source_words & page_words) / len(source_words) if source_words else 1.0
    return {"title": snapshot.get("page_title", ""), "meta_description": snapshot.get("meta_description", ""),
            "h1": soup.h1.get_text(" ", strip=True) if soup.h1 else snapshot.get("page_title", ""),
            "sections": sections, "business": original_business, "images": images,
            "canonical": snapshot.get("source_url", ""), "original_text_coverage": coverage,
            "original_text_coverage_before_augmentation": pre_coverage}


def from_markdown(markdown: str, base: dict, title="", description="", business=None) -> dict:
    h1 = ""
    sections = []
    current = {"heading": "", "body": []}
    for line in markdown.splitlines():
        if line.startswith("# ") and not h1:
            h1 = line[2:].strip()
        elif re.match(r"^#{2,3} ", line):
            if current["heading"] or current["body"]:
                sections.append({"heading": current["heading"], "body": "\n".join(current["body"])})
            current = {"heading": line.lstrip("# ").strip(), "body": []}
        elif line.strip():
            current["body"].append(line.strip())
    if current["heading"] or current["body"]:
        sections.append({"heading": current["heading"], "body": "\n".join(current["body"])})
    return {"title": title or h1 or base["title"], "meta_description": description,
            "h1": h1 or base["h1"], "sections": sections, "business": business or {},
            "images": base.get("images", []), "canonical": base.get("canonical", "")}


def page_text(page: dict) -> str:
    return "\n".join([page.get("title", ""), page.get("h1", "")] +
                     [s.get("heading", "") + " " + s.get("body", "") for s in page.get("sections", [])])
