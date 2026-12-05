from __future__ import annotations
import json
import os
from contextlib import contextmanager
from pathlib import Path
from src.llm_client import use_call_cache
from src.llm_client import parse_json_response
from src.agents.fallback_tracking import capture_fallbacks
from geo_experiment.page import from_markdown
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


def evidence_block(bundle):
    parts = []
    for key in ("page_title", "meta_description"):
        if bundle.get(key):
            parts.append(f"{key}: {bundle[key]}")
    parts += ["headings: " + " | ".join(bundle.get("headings", [])),
              "paragraphs: " + "\n".join(bundle.get("paragraphs", [])[:30]),
              "bullets: " + "\n".join(bundle.get("bullets", [])[:50]),
              "text: " + bundle.get("raw_extracted_text", "")[:3000]]
    return "\n\n".join(parts)


def rewrite_b(bundle, base, llm_call):
    messages = [{"role": "system", "content": B_PROMPT},
                {"role": "user", "content": evidence_block(bundle)}]
    try:
        raw = llm_call(messages, "rewrite_b_v1", "s0", reserve=4096)
        data = parse_json_response(raw)
    except (ContextOverflow, OutputTruncated):
        raise
    except ValueError:
        repair = messages + [{"role": "user", "content": "Return one valid JSON object with title, meta_description, h1, sections (heading and body strings), and business. Use only the evidence above."}]
        raw = llm_call(repair, "rewrite_b_repair_v1", "s0", reserve=4096)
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
               "iteration": 0, "coverage_history": []}
    progress = []
    progress_store = JsonlStore(Path(output_dir) / "versions" / page_id / "C_progress.jsonl")
    with capture_fallbacks() as fallbacks:
        with env_override(OLLAMA_NUM_CTX=16384, OLLAMA_SEED=0, LLM_TIMEOUT_S=900, OLLAMA_KEEP_ALIVE="30m"):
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
    context_warnings = sum(truncation_guard(row.get("meta", {}), 16384) for row in cache_rows)
    return page, {"progress": progress, "fallbacks": fallbacks,
                  "c_context_warning": context_warnings, "dropped_lines": dropped, "final": initial}
