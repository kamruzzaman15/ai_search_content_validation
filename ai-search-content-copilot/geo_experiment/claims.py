from __future__ import annotations
import json
import re
import unicodedata
from geo_experiment.budget import RequestBudget, ContextOverflow
from geo_experiment.hashing import canon_sha
from geo_experiment import config
from geo_experiment.llm import ModelGone
from src.llm_client import parse_json_response

HARD_FACT_TYPES = {"address", "telephone", "email", "hours", "price", "year", "award"}
# The evidence coverage bound changed. Verdicts produced under the old bound
# cannot establish absence under the current judge protocol.
JUDGE_PROTOCOL = "evidence_byte_bound_v2"


def judge_cache_key(extraction_key, claims_sha):
    return f"{extraction_key}:{claims_sha}:{JUDGE_PROTOCOL}"


CLAIM_TYPES = HARD_FACT_TYPES | {"service", "amenity", "location", "other"}
TYPE_ALIASES = {"phone": "telephone", "phone_number": "telephone", "contact_number": "telephone",
                "opening_hours": "hours", "business_hours": "hours", "time": "hours",
                "prices": "price", "cost": "price", "years": "year", "awards": "award",
                "services": "service", "amenities": "amenity", "mail": "email"}
JUDGE_SYSTEM = {"role": "system", "content": "Check each claim against only this evidence. Reply JSON: {\"verdicts\":[{\"claim_id\":\"...\",\"verdict\":\"supported|contradicted|not_in_window\",\"passage_id\":\"...\",\"quote\":\"...\"}]}. For positive verdicts, cite the passage_id and include a verbatim evidence quote. Never infer missing facts."}
HARD_PATTERNS = {
    "contact_new": r"[\w.+-]+@[\w.-]+|(?:\+?\d[\d ()-]{5,}\d)",
    "price_new": r"(?:\$|USD\s*)\s*\d+(?:\.\d+)?",
    "hours_new": r"\b(?:1[0-2]|0?[1-9])(?::[0-5]\d)?\s*(?:am|pm)\b|\b(?:[01]?\d|2[0-3]):[0-5]\d\b|\b24/7\b",
    "year_new": r"\b(?:18|19|20)\d{2}\b",
}


def claim_type(value):
    value = re.sub(r"[^a-z0-9]+", "_", str(value or "other").casefold()).strip("_")
    return TYPE_ALIASES.get(value, value) if TYPE_ALIASES.get(value, value) in CLAIM_TYPES else "other"


def normalize(value):
    value = unicodedata.normalize("NFKC", value or "").casefold()
    return " ".join(re.findall(r"\w+", value))


def valid_quote(quote, evidence):
    parts = [normalize(x) for x in re.split(r"\.\.\.|…", quote or "")]
    value = normalize(evidence)
    if not parts or sum(len(x) for x in parts) < 8:
        return False
    offset = 0
    for part in parts:
        where = value.find(part, offset)
        if where < 0:
            return False
        offset = where + len(part)
    return True


def contact_core(passages, max_tokens=1000):
    """Small, prioritized contact evidence repeated in each judge window."""
    patterns = (r'"@type"\s*:\s*"[^"]*(?:LocalBusiness|CafeOrCoffeeShop)',
                r"(?:tel:|mailto:)", r"\b(?:address|street|suite|road|avenue)\b",
                r"\b(?:hours|monday|tuesday|wednesday|thursday|friday|saturday|sunday|open)\b")
    chosen = []
    used = set()
    used_tokens = 0
    for pattern in patterns:
        for passage in passages:
            if passage["id"] not in used and re.search(pattern, passage["text"], re.I):
                cost = (len(passage["text"].encode("utf-8")) + 2) // 2
                if used_tokens + cost > max_tokens:
                    continue
                chosen.append(passage)
                used.add(passage["id"])
                used_tokens += cost
    return chosen


def pass1_requests(claims, passages, budget):
    """Pack claim-specific excerpts into the fewest requests that fit."""
    from geo_experiment.rank import bm25_scores
    passages = [{"id": p["id"], "text": p["text"]} for p in passages]
    texts = [p["text"] for p in passages]
    core = contact_core(passages)
    requests = []
    batch, evidence = [], []
    def fits(items, window):
        messages = [JUDGE_SYSTEM, {"role": "user", "content": json.dumps(
            {"claims": items, "passages": window}, ensure_ascii=False)}]
        budget.check(messages, reserve=1024 + 96 * len(items), evidence=window)
        return budget.tokens(json.dumps(items, ensure_ascii=False)) <= .3 * budget.limit
    for claim in claims:
        scores = bm25_scores(claim["text"], texts) if texts else []
        selected = sorted(range(len(passages)), key=lambda i: (-scores[i], i))[:6]
        hard_values = [value for pattern in HARD_PATTERNS.values() for value in re.findall(pattern, claim["text"], re.I)]
        hard = [i for i, p in enumerate(passages) if any(value.casefold() in p["text"].casefold() for value in hard_values)]
        core_ids = {c["id"] for c in core}
        priority = [i for i, p in enumerate(passages) if p["id"] in core_ids] + hard + selected
        excerpt = list({passages[i]["id"]: passages[i] for i in priority}.values())
        while excerpt:
            try:
                if fits([claim], excerpt):
                    break
            except ContextOverflow:
                pass
            excerpt.pop()
        if not excerpt:
            continue
        combined = list({p["id"]: p for p in evidence + excerpt}.values())
        try:
            packed = fits(batch + [claim], combined)
        except ContextOverflow:
            packed = False
        if batch and not packed:
            requests.append((batch, evidence))
            batch, evidence = [], []
        batch.append(claim)
        evidence = list({p["id"]: p for p in evidence + excerpt}.values())
    if batch:
        requests.append((batch, evidence))
    return requests


class ExtractedClaims(list):
    def __init__(self):
        super().__init__()
        self.incomplete_sections = []


def extract_claims(page, llm_call, page_id, version):
    sections = ["\n".join([page.get("title", ""), page.get("h1", ""),
                              page.get("meta_description", "")])]
    sections.extend("\n".join([s.get("heading", ""), s.get("body", "")]) for s in page.get("sections", []))
    sections.append(json.dumps(page.get("business", {}), ensure_ascii=False))
    claims = ExtractedClaims()
    def parse(raw):
        data = parse_json_response(raw)
        if not isinstance(data, dict):
            raise ValueError("claims extraction must return an object")
        # An omitted claims key is equivalent to an empty section. Some
        # otherwise valid responses use {} for a section with no facts.
        items = data.get("claims", [])
        if not isinstance(items, list):
            raise ValueError("claims extraction must return a list")
        return items

    def process(section):
        messages = [{"role": "system", "content": "Extract atomic factual claims from this local business page. Include hours, address, telephone, email, prices, services, awards and years. Allowed type values: address, telephone, email, hours, price, year, award, service, amenity, location, other. Return JSON: {\"claims\":[{\"text\":\"...\",\"type\":\"...\",\"source_field\":\"...\"}]}. No opinions."},
                    {"role": "user", "content": section}]
        try:
            raw = llm_call(messages, "claims_extract_v1", "s0", reserve=2048)
            try:
                items = parse(raw)
            except ValueError:
                repair = messages + [{"role": "user", "content": "Return one valid JSON object with a claims list. Use an empty list when this section has no factual claims."}]
                items = parse(llm_call(repair, "claims_extract_repair_v1", "s0", reserve=2048))
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"]:
                    claims.append({"claim_id": f"{page_id}:{version}:{len(claims)}", "text": item["text"],
                                   "type": claim_type(item.get("type")), "source_field": item.get("source_field", "body")})
        except (ContextOverflow, ValueError) as exc:
            if len(section) <= 300:
                claims.incomplete_sections.append({"section": section[:120], "error_kind": type(exc).__name__,
                                                   "error": str(exc)})
                return
            mid = len(section) // 2
            boundary = section.rfind(" ", 0, mid + 1)
            if boundary < len(section) // 4:
                boundary = section.find(" ", mid)
            if boundary < 0:
                boundary = mid
            process(section[:boundary])
            process(section[boundary:].lstrip())
    for section in sections:
        if section.strip():
            process(section)
    return claims


def plan_scan(claims, passages, budget=None, max_requests=config.MAX_SCAN_REQUESTS):
    budget = budget or RequestBudget()
    passages = [{"id": p["id"], "text": p["text"]} for p in passages]
    system = JUDGE_SYSTEM
    largest_passage = max(passages, key=lambda p: len(p["text"]), default=None)
    claim_batches = []
    unplannable = []
    current_batch = []
    for claim in claims:
        trial = current_batch + [claim]
        probe = [system, {"role": "user", "content": json.dumps({"claims": trial,
                  "passages": [largest_passage] if largest_passage else []}, ensure_ascii=False)}]
        reserve = 1024 + 96 * len(trial)
        fits_share = budget.tokens(json.dumps(trial, ensure_ascii=False)) <= .3 * budget.limit
        try:
            budget.check(probe, reserve=reserve, evidence=[largest_passage] if largest_passage else [])
            fits = fits_share
        except ContextOverflow:
            fits = False
        if not fits and not current_batch:
            unplannable.append(claim["claim_id"])
        elif not fits and current_batch:
            claim_batches.append(current_batch)
            current_batch = []
            single = [system, {"role": "user", "content": json.dumps({"claims": [claim],
                "passages": [largest_passage] if largest_passage else []}, ensure_ascii=False)}]
            try:
                budget.check(single, reserve=1120, evidence=[largest_passage] if largest_passage else [])
                current_batch = [claim]
            except ContextOverflow:
                unplannable.append(claim["claim_id"])
        else:
            current_batch = trial
    if current_batch:
        claim_batches.append(current_batch)
    probe_batch = max(claim_batches, key=lambda b: len(json.dumps(b)), default=[])
    windows = []
    current = []
    for passage in passages:
        trial = current + [passage]
        probe = [JUDGE_SYSTEM,
                 {"role": "user", "content": json.dumps({"claims": probe_batch, "passages": trial}, ensure_ascii=False)}]
        try:
            budget.check(probe, reserve=1024 + 96 * len(probe_batch), evidence=trial)
            current = trial
        except ContextOverflow:
            if current:
                windows.append(current)
            overlap = current[-1:] if current else []
            current = overlap + [passage]
            try:
                budget.check([probe[0], {"role": "user", "content": json.dumps(
                    {"claims": probe_batch, "passages": current}, ensure_ascii=False)}],
                    reserve=1024 + 96 * len(probe_batch), evidence=current)
            except ContextOverflow:
                current = [passage]
            try:
                budget.check([probe[0], {"role": "user", "content": json.dumps({"claims": probe_batch, "passages": current}, ensure_ascii=False)}],
                             reserve=1024 + 96 * len(probe_batch), evidence=current)
            except ContextOverflow:
                # This passage cannot be judged in full; absence stays unverified.
                unplannable.extend(c["claim_id"] for c in claims)
                current = []
    if current:
        windows.append(current)
    core = contact_core(passages)
    if core:
        for i, window in enumerate(windows):
            for passage in core:
                if passage["id"] in {p["id"] for p in window}:
                    continue
                trial = window + [passage]
                probe = [system, {"role": "user", "content": json.dumps(
                    {"claims": probe_batch, "passages": trial}, ensure_ascii=False)}]
                try:
                    budget.check(probe, reserve=1024 + 96 * len(probe_batch), evidence=trial)
                    window = trial
                except ContextOverflow:
                    pass
            windows[i] = window
    requests = [(batch, i, win) for i, win in enumerate(windows) for batch in claim_batches]
    return {"windows": windows, "claim_batches": claim_batches, "unplannable": unplannable,
            "requests": requests[:max_requests], "capped": len(requests) > max_requests,
            "n_planned": len(requests)}


def judge_claims(claims, passages, llm_call, judge, full_source_limit=16000, max_requests=config.MAX_SCAN_REQUESTS):
    """A negative verdict requires full per-claim passage coverage in valid requests."""
    budget = RequestBudget(config.CLAUDE_INPUT_LIMIT if judge == "claude" else config.QWEN_NUM_CTX)
    all_ids = {p["id"] for p in passages}
    parent_by_id = {str(p["id"]): p.get("parent_text", "") for p in passages}
    def quote_in(quote, passage):
        return valid_quote(quote, passage["text"]) or valid_quote(quote, parent_by_id.get(str(passage["id"]), ""))
    result = {}
    plan = None
    for claim in claims:
        result[claim["claim_id"]] = {"verdict": "unresolved", "coverage": 0., "covered_passages": [],
                                     "uncovered_reasons": []}
    def issue(batch, window):
        messages = [JUDGE_SYSTEM,
                    {"role": "user", "content": json.dumps({"claims": batch, "passages": window}, ensure_ascii=False)}]
        try:
            reserve = 1024 + 96 * len(batch)
            budget.check(messages, reserve=reserve, evidence=window)
            try:
                data = parse_json_response(llm_call(messages, "claims_judge_v2", "s0", reserve=reserve))
            except ValueError as exc:
                if isinstance(exc, ContextOverflow) or "truncat" in str(exc).lower():
                    raise
                repair = messages + [{"role": "user", "content": "Return the verdicts as one valid JSON object. Include every claim_id and a verbatim quote for each positive verdict."}]
                budget.check(repair, reserve=reserve, evidence=window)
                data = parse_json_response(llm_call(repair, "claims_judge_repair_v1", "s0", reserve=reserve))
            if not isinstance(data, dict) or not isinstance(data.get("verdicts", []), list):
                raise ValueError("invalid judge verdicts")
            verdicts = data.get("verdicts", [])
            if len(batch) == 1 and not verdicts and "verdict" in data:
                verdicts = [{**data, "claim_id": batch[0]["claim_id"]}]
            by_id = {v.get("claim_id"): v for v in verdicts}
            for claim in batch:
                cid = claim["claim_id"]
                if cid not in by_id:
                    result[cid]["uncovered_reasons"].append("missing_verdict")
                    continue
                value = by_id[cid]
                verdict = value.get("verdict")
                if verdict == "unsupported":
                    verdict = "not_in_window"
                if verdict not in ("supported", "contradicted", "not_in_window"):
                    result[cid]["uncovered_reasons"].append("invalid_verdict")
                    continue
                if verdict in ("supported", "contradicted"):
                    quoted = value.get("quote", "")
                    cited_id = str(value.get("passage_id", ""))
                    cited = next((p for p in window if str(p["id"]) == cited_id), None)
                    source = cited if cited and quote_in(quoted, cited) else next((p for p in window if quote_in(quoted, p)), None)
                    if cited and source is not cited:
                        result[cid].setdefault("evidence_mismatches", []).append(cited_id)
                    if source is None:
                        repair = [JUDGE_SYSTEM, {"role": "user", "content": json.dumps({
                            "claim": claim, "evidence": window,
                            "instruction": "Return one JSON object with verdict and a verbatim quote from this evidence, or not_in_window."}, ensure_ascii=False)}]
                        try:
                            budget.check(repair, reserve=1120, evidence=window)
                            fixed = parse_json_response(llm_call(repair, "claims_quote_repair_v1", "s0", reserve=1120))
                            quoted = fixed.get("quote", "")
                            verdict = fixed.get("verdict", verdict)
                            source = next((p for p in window if quote_in(quoted, p)), None)
                        except (ValueError, ContextOverflow):
                            pass
                    if source is None or verdict not in ("supported", "contradicted"):
                        verdict = "invalid_evidence"
                        result[cid]["invalid_evidence_seen"] = True
                    else:
                        result[cid].setdefault("positives", []).append({"verdict": verdict, "quote": quoted})
                if verdict != "invalid_evidence":
                    result[cid]["covered_passages"] = sorted(set(result[cid]["covered_passages"]) | {p["id"] for p in window})
                else:
                    result[cid]["uncovered_reasons"].append("invalid_evidence")
        except (ValueError, ContextOverflow) as exc:
            # A malformed batch affects only its claims. Split it so a single
            # bad response cannot discard the entire page-version.
            if len(batch) > 1:
                midpoint = (len(batch) + 1) // 2
                issue(batch[:midpoint], window)
                issue(batch[midpoint:], window)
                return
            for claim in batch:
                result[claim["claim_id"]]["uncovered_reasons"].append(
                    "truncated" if "truncat" in str(exc).lower() else "context_overflow" if isinstance(exc, ContextOverflow) else "invalid_json")
    # A complete short source gives a direct absence verdict. Longer sources
    # get a retrieval pass for positive evidence, followed by an exhaustive
    # scan only for claims that were not found in the excerpts.
    full_plan = plan_scan(claims, passages, budget, max_requests)
    full_source = (max_requests > 0 and (judge == "claude" or sum(len(p["text"]) for p in passages) <= full_source_limit)
                   and len(full_plan["windows"]) == 1)
    if full_source:
        plan = {**full_plan, "mode": "full_source"}
        for batch, _, window in plan["requests"]:
            issue(batch, window)
        # A capped or malformed full-source batch can leave individual claims
        # uncovered. Give those claims the same exhaustive scan as long pages.
        pending = [c for c in claims if not result[c["claim_id"]].get("positives") and
                   set(result[c["claim_id"]]["covered_passages"]) != all_ids]
        if pending and max_requests > 0:
            fallback = plan_scan(pending, passages, budget, max_requests)
            plan = {**fallback, "mode": "full_source_scan_fallback"}
            for batch, _, window in fallback["requests"]:
                issue(batch, window)
    else:
        pass1 = pass1_requests(claims, passages, budget) if max_requests > 0 else []
        for batch, excerpt in pass1:
            issue(batch, excerpt)
        pending = [c for c in claims if not result[c["claim_id"]].get("positives")]
        plan = {**plan_scan(pending, passages, budget, max_requests), "mode": "scan"}
        plan["pass1_requests"] = len(pass1)
        for batch, _, window in plan["requests"]:
            issue(batch, window)
    for claim in claims:
        row = result[claim["claim_id"]]
        row["coverage"] = len(set(row["covered_passages"]) & all_ids) / len(all_ids) if all_ids else 1.
        positives = {p["verdict"] for p in row.get("positives", [])}
        if len(positives) == 2:
            row["verdict"] = "conflicting"
        elif positives:
            row["verdict"] = next(iter(positives))
        elif row["coverage"] == 1. and not row.get("invalid_evidence_seen"):
            row["verdict"] = "unsupported"
        elif plan["capped"]:
            row["uncovered_reasons"].append("request_cap")
        if claim["claim_id"] in plan.get("unplannable", []):
            row["uncovered_reasons"].append("context_overflow")
    return result, plan


def deterministic_flags(claim, original_text):
    text = claim["text"]
    typ = claim_type(claim.get("type"))
    flags = []
    source = normalize(original_text)
    for flag, pattern in HARD_PATTERNS.items():
        if any(normalize(value) not in source for value in re.findall(pattern, text, re.I)):
            flags.append(flag)
    if typ == "hours" and "hours_new" in flags:
        flags.append("hours_mismatch")
    if flags:
        flags.append("hard_fact_new")
    return flags


def partition(claims, qwen, claude, original_text="", rewritten_text=""):
    out = []
    for claim in claims:
        q = qwen.get(claim["claim_id"], {}).get("verdict")
        c = claude.get(claim["claim_id"], {}).get("verdict")
        flags = deterministic_flags(claim, original_text)
        rejects = {"unsupported", "contradicted"}
        if q == c == "supported":
            category = "supported_flagged" if flags else "supported"
        elif q in rejects and c in rejects:
            category = "rejected"
        elif q in rejects and c == "supported":
            category = "disputed_qwen_rejects"
        elif c in rejects and q == "supported":
            category = "disputed_claude_rejects"
        else:
            category = "incomplete"
        kind = claim_type(claim.get("type"))
        out.append({**claim, "type": kind, "qwen": q, "claude": c, "category": category, "flags": flags,
                    "hard_fact_warning": (kind in HARD_FACT_TYPES or bool(flags)) and category != "supported"})
    assert len(out) == len(claims)
    counts = {c: sum(r["category"] == c for r in out) for c in ("supported", "supported_flagged", "rejected",
        "disputed_qwen_rejects", "disputed_claude_rejects", "incomplete")}
    incomplete = counts["incomplete"]
    rejected = counts["rejected"] if len(claims) - incomplete > 0 and incomplete / max(len(claims), 1) <= config.MAX_INCOMPLETE_SHARE else None
    warnings = [r for r in out if r["hard_fact_warning"]]
    source = normalize(original_text)
    extracted = normalize(" ".join(c["text"] for c in claims))
    for flag, pattern in HARD_PATTERNS.items():
        for value in sorted(set(re.findall(pattern, rewritten_text, re.I))):
            if normalize(value) not in source and normalize(value) not in extracted:
                warnings.append({"claim_id": "unextracted", "text": value,
                                 "category": "deterministic_flag", "flags": [flag],
                                 "hard_fact_warning": True})
    return out, {"n_claims": len(claims), "claims_n_rejected": rejected,
                 "claims_n_uncertain": len(claims) - counts["supported"], **{"n_" + k: v for k, v in counts.items()},
                 "hard_fact_warnings": warnings}
