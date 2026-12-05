from __future__ import annotations
import trafilatura
from bs4 import BeautifulSoup


def doc_view(html: str, fallback: str = "") -> dict:
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    extracted = trafilatura.extract(html, include_tables=True, include_links=False) or ""
    text = fallback if fallback and len(extracted.split()) < 50 else extracted
    if not text:
        text = fallback
    return {"title": title, "text": text, "rank_text": title + "\n" + " ".join(text.split()[:2000]),
            "context_text": title + "\n" + " ".join(text.split()[:400]),
            "text_source": "fallback" if text == fallback and fallback else "html"}


def context_block(number: int, view: dict, domain: str) -> str:
    return f"[{number}] {domain}\n{view['context_text']}"
