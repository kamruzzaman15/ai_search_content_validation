"""
Additive Enhancer Agent

Keeps the original page text verbatim and only writes additions around it: a lead summary, key facts,
an FAQ and search metadata, all from facts on the page. A deterministic gate then drops any added sentence
whose numbers (prices, phone numbers, hours, years, doses) do not appear on the original page.

Why add-only: in the Part 2 experiment (30 pages), rewriting pages lowered how often simulated AI answers
cited them, while keeping the page and adding a summary, facts and FAQ did not (README, Part 2 results).
"""
from __future__ import annotations
import os
from pydantic import BaseModel, Field
from src.llm_client import call_llm, parse_json_response

PROMPT = (
    "You improve a web page for search engines and AI assistants without removing anything: the original "
    "page stays exactly as it is, and you only write additions placed around it. Use ONLY facts stated in "
    "the page below. Return one JSON object with: "
    "name (the product or business name); "
    "title (at most 60 characters: the name and what it is); "
    "meta_description (at most 155 characters); "
    "summary (2 to 4 sentences for the top of the page that say plainly what it is, who it is for, its main "
    "features or offerings and what is distinctive about it); "
    "key_facts (up to 8 short facts a shopper or customer would look for); "
    "faq (3 to 6 objects with question and answer: what a customer would ask, answered only from the page). "
    "Never invent prices, numbers, ingredients, doses, hours, contact details, years, awards, ratings or "
    "claims. Leave out anything the page does not state. Return only the JSON object."
)


class FAQItem(BaseModel):
    question: str
    answer: str


class AdditiveResult(BaseModel):
    name: str = ""
    title: str = ""
    meta_description: str = ""
    summary: str = ""
    key_facts: list[str] = Field(default_factory=list)
    faq: list[FAQItem] = Field(default_factory=list)
    dropped: list[str] = Field(default_factory=list)  # added text removed by the number gate
    original_markdown: str = ""

    def additions_markdown(self) -> str:
        parts = []
        if self.summary:
            parts += ["## Overview", self.summary]
        if self.key_facts:
            parts += ["## Key facts", "\n".join(f"- {x}" for x in self.key_facts)]
        if self.faq:
            parts += ["## Frequently asked questions"] + [f"**{x.question}**\n\n{x.answer}" for x in self.faq]
        return "\n\n".join(parts)

    def enhanced_markdown(self) -> str:
        """Additions first, then the untouched original page."""
        head = f"# {self.name}" if self.name else ""
        return "\n\n".join(x for x in [head, self.additions_markdown(), "## Original page", self.original_markdown] if x)


def original_markdown(bundle: dict) -> str:
    text = bundle.get("raw_extracted_text") or "\n\n".join(bundle.get("paragraphs", []) + bundle.get("bullets", []))
    title = bundle.get("page_title", "")
    return (f"# {title}\n\n" if title else "") + text.strip()


def page_evidence(bundle: dict) -> str:
    parts = [f"{k}: {bundle[k]}" for k in ("page_title", "meta_description") if bundle.get(k)]
    if bundle.get("headings"):
        parts.append("headings: " + " | ".join(bundle["headings"]))
    parts.append("text:\n" + original_markdown(bundle))
    if bundle.get("internal_notes"):
        parts.append("internal notes from the page owner:\n" + bundle["internal_notes"])
    return "\n\n".join(parts)


def run(bundle: dict, model: str | None = None, token: str | None = None) -> AdditiveResult:
    # Same number gate as the Part 2 additive experiment (imported lazily to avoid a package import cycle).
    from geo_experiment.rewrite import hard_facts_supported, _sentences
    model = model or os.environ.get("GENERATOR_MODEL", "Qwen/Qwen3-8B")
    evidence = page_evidence(bundle)
    prompt = PROMPT + "\n\nPAGE:\n" + evidence
    raw = call_llm(prompt, model=model, token=token, max_new_tokens=3000, temperature=0.2)
    try:
        data = parse_json_response(raw)
    except ValueError:
        raw = call_llm(prompt + "\n\nYour previous answer was not valid JSON. Return only one valid JSON object.",
                       model=model, token=token, max_new_tokens=3000, temperature=0.0)
        data = parse_json_response(raw)
    if not isinstance(data, dict):
        raise ValueError("additive enhancer must return a JSON object")

    dropped: list[str] = []

    def keep(text: str) -> bool:
        if hard_facts_supported(text, evidence):
            return True
        dropped.append(text)
        return False

    summary = " ".join(s for s in _sentences(data.get("summary")) if keep(s))
    facts = [str(x).strip() for x in (data.get("key_facts") or []) if str(x).strip() and keep(str(x))]
    faq = []
    for item in data.get("faq") or []:
        if isinstance(item, dict):
            q, a = str(item.get("question", "")).strip(), str(item.get("answer", "")).strip()
            if q and a and keep(f"{q} {a}"):
                faq.append(FAQItem(question=q, answer=a))
    meta = {k: str(data.get(k) or "").strip() for k in ("name", "title", "meta_description")}
    for k, v in meta.items():
        if v and not keep(v):
            meta[k] = ""
    return AdditiveResult(name=meta["name"], title=meta["title"][:60], meta_description=meta["meta_description"][:155],
                          summary=summary, key_facts=facts, faq=faq, dropped=dropped,
                          original_markdown=original_markdown(bundle))
