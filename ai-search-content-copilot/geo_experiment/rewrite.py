from __future__ import annotations
import json
import re
import os
from contextlib import contextmanager
from pathlib import Path
from src.llm_client import use_call_cache
from src.llm_client import parse_json_response
from src.agents.fallback_tracking import capture_fallbacks
from geo_experiment.page import from_markdown, page_text
from geo_experiment.render import build_jsonld
from geo_experiment import config
from geo_experiment.store import JsonlStore
from geo_experiment.budget import truncation_guard
from geo_experiment.budget import ContextOverflow
from geo_experiment.llm import OutputTruncated


def _structured_text(value, field):
    if not isinstance(value, str):
        raise ValueError(f"rewrite B {field} must be a string")
    return value


def _validated_sections(value):
    if not isinstance(value, list):
        raise ValueError("rewrite B sections must be a list")
    sections = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("rewrite B section must be an object")
        sections.append({"heading": _structured_text(item.get("heading", ""), "heading"),
                         "body": _structured_text(item.get("body", ""), "body")})
    return sections

B_PROMPT = "Rewrite this page to be more helpful and visible in search and AI answers; use only facts from the page. Return JSON with title, meta_description, h1, sections (heading and body), and business. The business object may use only these schema.org keys: name, description, address, telephone, email, openingHours, url, image. Use telephone for phone numbers and openingHours for hours. Do not invent contact details, hours, prices or services."


class PipelineResearchFallback(ValueError):
    def __init__(self, detail):
        super().__init__("local business research output failed schema validation")
        self.detail = detail


def evidence_block(bundle, full=False):
    parts = []
    for key in ("page_title", "meta_description"):
        if bundle.get(key):
            parts.append(f"{key}: {bundle[key]}")
    if full:
        # Whole page: all extracted text, plus paragraphs and bullets the text extractor missed.
        text = bundle.get("raw_extracted_text", "")
        extra = [x for x in bundle.get("paragraphs", []) + bundle.get("bullets", []) if x and x not in text]
        parts += ["headings: " + " | ".join(bundle.get("headings", [])), "text: " + text]
        if extra:
            parts.append("other page text: " + "\n".join(extra))
        return "\n\n".join(parts)
    parts += ["headings: " + " | ".join(bundle.get("headings", [])),
              "paragraphs: " + "\n".join(bundle.get("paragraphs", [])[:30]),
              "bullets: " + "\n".join(bundle.get("bullets", [])[:50]),
              "text: " + bundle.get("raw_extracted_text", "")[:3000]]
    return "\n\n".join(parts)


def source_word_count(bundle):
    return len(evidence_block(bundle, full=True).split())


def b_prompt_preserve(n_words):
    return (B_PROMPT + " Keep every fact on the page: each service, product, menu item, price, staff member, "
            "location, hour, policy and description. Do not summarize or drop details. Improve structure and "
            "clarity: a short summary at the top, descriptive headings, and an FAQ answered only from page facts. "
            f"The original page has about {n_words} words; the rewrite should have at least that many.")


def rewrite_b(bundle, base, llm_call, mode=None):
    preserve = (mode or config.REWRITE_MODE) == "preserve"
    prompt = b_prompt_preserve(source_word_count(bundle)) if preserve else B_PROMPT
    reserve = 8192 if preserve else 4096
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": evidence_block(bundle, full=preserve)}]
    try:
        raw = llm_call(messages, "rewrite_b_preserve_v1" if preserve else "rewrite_b_v1", "s0", reserve=reserve)
        data = parse_json_response(raw)
    except (ContextOverflow, OutputTruncated):
        raise
    except ValueError:
        repair = messages + [{"role": "user", "content": "Return one valid JSON object with title, meta_description, h1, sections (heading and body strings), and business. Use only the evidence above."}]
        raw = llm_call(repair, "rewrite_b_repair_v1", "s0", reserve=reserve)
        data = parse_json_response(raw)
    if not isinstance(data, dict):
        raise ValueError("rewrite B must return an object")
    result = {k: _structured_text(data.get(k, ""), k) for k in ("title", "meta_description", "h1")}
    result["sections"] = _validated_sections(data.get("sections"))
    if not isinstance(data.get("business", {}), dict):
        raise ValueError("rewrite B business must be an object")
    result["business"] = build_jsonld(data.get("business") or {}, base.get("business"))
    result["images"] = base.get("images", [])
    result["canonical"] = base.get("canonical", "")
    return result, raw


@contextmanager
def env_override(**changes):
    old = {k: os.environ.get(k) for k in changes}
    try:
        for key, value in changes.items():
            os.environ[key] = str(value)
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def map_pipeline_output(state, base):
    markdown = state.get("revised_markdown") or state.get("markdown") or ""
    dropped = 0
    lines = []
    skip = False
    for line in markdown.splitlines():
        if line.startswith("## "):
            skip = any(s in line.lower() for s in ("claims requiring review", "open questions"))
        if skip or any(s in line.lower() for s in ("not confirmed", "internal confirmation")):
            dropped += 1
        else:
            lines.append(line)
    facts = state.get("facts_dict") or {}
    h1 = facts.get("business_name") or base.get("h1", "")
    category = facts.get("business_category", "")
    city = facts.get("city", "")
    if category and city:
        title = f"{h1} – {category} in {city}" if h1 else f"{category} in {city}"
    elif category:
        title = f"{h1} – {category}" if h1 else category
    elif city:
        title = f"{h1} in {city}" if h1 else city
    else:
        title = h1
    title = title[:60]
    original = state.get("bundle") or {}
    evidence = "\n".join([original.get("raw_extracted_text", ""), original.get("page_title", ""),
                          original.get("meta_description", ""), str(original.get("json_ld", {})),
                          *original.get("paragraphs", []), *original.get("bullets", [])]).casefold()
    business = {"name": h1}
    for field, key in (("address", "address"), ("telephone", "telephone"), ("email", "email"),
                       ("opening_hours", "openingHours")):
        value = facts.get(field)
        if value and (all(str(x).casefold() in evidence for x in value) if isinstance(value, list)
                      else str(value).casefold() in evidence):
            business[key] = value
    business = build_jsonld(business, base.get("business"))
    return from_markdown("\n".join(lines), base, title, facts.get("short_summary", "")[:155], business), dropped


def rewrite_c(bundle, base, page_id, output_dir, max_iterations=2):
    from src.pipeline_langgraph import build_graph
    graph = build_graph()
    initial = {"url": bundle["source_url"], "bundle": bundle, "page_type": "local_business",
               "generator_model": config.GEMMA, "reviewer_model": config.GEMMA,
               "max_iterations": max_iterations, "coverage_threshold": 7.5, "min_improvement": .5,
               "iteration": 0, "coverage_history": [],
               "preserve_content": config.REWRITE_MODE == "preserve"}
    progress = []
    progress_store = JsonlStore(Path(output_dir) / "versions" / page_id / "C_progress.jsonl")
    with capture_fallbacks() as fallbacks:
        with env_override(OLLAMA_NUM_CTX=config.REWRITE_NUM_CTX, OLLAMA_SEED=0,
                          LLM_TIMEOUT_S=os.environ.get("LLM_TIMEOUT_S", 900), OLLAMA_KEEP_ALIVE="30m"):
            with use_call_cache(Path(output_dir) / "llm_calls" / "C" / f"{page_id}.jsonl"):
                for update in graph.stream(initial):
                    progress.append(update)
                    progress_store.append({"key": str(len(progress)), "status": "ok", "nodes": list(update),
                                           "fallbacks": list(fallbacks)})
                    for value in update.values():
                        if not value:
                            continue
                        history = value.get("coverage_history")
                        initial.update({k: v for k, v in value.items() if k != "coverage_history"})
                        if history:
                            initial["coverage_history"] = initial.get("coverage_history", []) + history
                    if initial.get("research_fallback") or any(
                        f.get("agent") == "product_research" for f in fallbacks if isinstance(f, dict)
                    ):
                        raise PipelineResearchFallback({"status": "failed", "fallbacks": list(fallbacks),
                                                       "progress": progress, "final": initial})
    page, dropped = map_pipeline_output(initial, base)
    cache_rows = JsonlStore(Path(output_dir) / "llm_calls" / "C" / f"{page_id}.jsonl").latest.values()
    context_warnings = sum(truncation_guard(row.get("meta", {}), config.REWRITE_NUM_CTX) for row in cache_rows)
    return page, {"progress": progress, "fallbacks": fallbacks,
                  "c_context_warning": context_warnings, "dropped_lines": dropped, "final": initial}


ADDITIVE_PROMPT = (
    "You improve a small local business's web page for search engines and AI assistants without removing "
    "anything: the original page stays exactly as it is, and you only write additions placed around it. "
    "Use ONLY facts stated in the page below. Return one JSON object with: "
    "title (at most 60 characters: business name, what kind of business it is, and its city if stated); "
    "meta_description (at most 155 characters); h1 (business name and kind of business); "
    "summary (2 to 4 sentences for the top of the page that say plainly what the business is, what kind of "
    "business it is, where it is if stated, its main offerings and what is distinctive about it); "
    "key_facts (up to 8 short facts: offerings, specialties, location, hours, contact); "
    "faq (3 to 6 objects with question and answer: what a customer would ask, such as what it offers, where it "
    "is, what makes it different and how to order or book, answered only from the page); "
    "business (schema.org keys only: name, description, address, telephone, email, openingHours, url). "
    "Never invent hours, prices, phone numbers, addresses, years, awards, ratings or services. "
    "Leave out anything the page does not state.")

_HARD = re.compile(r"\$?\d[\d,.:/-]*")


def _norm(text):
    return re.sub(r"\s+", " ", str(text)).casefold()


def hard_facts_supported(text, evidence):
    """True when every number, price, phone or time in text also appears in the original page."""
    ev = _norm(evidence)
    ev_digits = re.sub(r"\D", "", ev)
    for token in _HARD.findall(str(text)):
        token = token.rstrip(".,:/-")
        if not token or token.casefold() in ev:
            continue
        digits = re.sub(r"\D", "", token)
        # Phone numbers may be formatted differently on the page: compare their digit runs.
        if len(digits) >= 7 and digits in ev_digits:
            continue
        return False
    return True


def _sentences(text):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", str(text or "")) if x.strip()]


def rewrite_additive(bundle, base, llm_call, prompt_version="rewrite_b_additive_v1"):
    """Keep the original page verbatim; add a gated lead summary, key facts, FAQ and metadata around it."""
    evidence = evidence_block(bundle, full=True)
    source = "\n".join([evidence, page_text(base)])
    messages = [{"role": "system", "content": ADDITIVE_PROMPT}, {"role": "user", "content": evidence}]
    raw = llm_call(messages, prompt_version, "s0", reserve=4096)
    try:
        data = parse_json_response(raw)
    except ValueError:
        repair = messages + [{"role": "user", "content": "Return one valid JSON object with title, meta_description, h1, summary, key_facts, faq and business. Use only the page above."}]
        raw = llm_call(repair, prompt_version + "_repair", "s0", reserve=4096)
        data = parse_json_response(raw)
    if not isinstance(data, dict):
        raise ValueError("additive rewrite must return an object")
    dropped = 0
    def keep(text):
        nonlocal dropped
        ok = hard_facts_supported(text, source)
        dropped += not ok
        return ok
    summary = " ".join(x for x in _sentences(data.get("summary")) if keep(x))
    facts = [str(x).strip() for x in (data.get("key_facts") or []) if str(x).strip() and keep(x)]
    faq = [(str(q.get("question", "")).strip(), str(q.get("answer", "")).strip())
           for q in (data.get("faq") or []) if isinstance(q, dict)]
    faq = [(q, a) for q, a in faq if q and a and keep(q + " " + a)]
    meta = {k: str(data.get(k) or "").strip() for k in ("title", "meta_description", "h1")}
    for key in meta:
        if meta[key] and not keep(meta[key]):
            meta[key] = ""
    sections = []
    if summary:
        sections.append({"heading": "Overview", "body": summary})
    if facts:
        sections.append({"heading": "Key facts", "body": "\n".join(f"- {x}" for x in facts)})
    sections += [dict(x) for x in base.get("sections", [])]
    sections += [{"heading": q, "body": a} for q, a in faq]
    business = data.get("business") if isinstance(data.get("business"), dict) else {}
    ev = _norm(source)
    business = {k: v for k, v in business.items()
                if k in ("name", "description", "address", "telephone", "email", "openingHours", "url")
                and v and (k in ("name", "description") or all(_norm(x) in ev for x in (v if isinstance(v, list) else [v])))
                and keep(v if isinstance(v, str) else " ".join(map(str, v)))}
    result = dict(base)
    result.update({"title": (meta["title"] or base.get("title", ""))[:60],
                   "meta_description": (meta["meta_description"] or base.get("meta_description", ""))[:155],
                   "h1": meta["h1"] or base.get("h1", ""), "sections": sections,
                   "business": build_jsonld(business, base.get("business"))})
    return result, {"raw": raw, "dropped_by_fact_gate": dropped, "added_faq": len(faq), "added_facts": len(facts)}
