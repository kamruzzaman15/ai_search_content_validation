from __future__ import annotations
import math
import re
from geo_experiment.hashing import canon_sha
from geo_experiment.docview import context_block

# These are the regex and score conventions in GEO-optim/GEO src/utils.py,
# extract_citations_new and impression_wordpos_count_simple (verified 2026-11-12).
CITATION_RE = re.compile(r"\[[^\w\s]*\d+[^\w\s]*\]")
GROUPED_CITATION_RE = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)+\s*\]")
WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def sentences(answer):
    return [s.strip() for p in re.split(r"\n\n", answer) for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", p) if s.strip()]


def citations(sentence, n_docs):
    raw = [int(re.findall(r"\d+", m.group())[0]) for m in CITATION_RE.finditer(sentence)]
    return [n for n in raw if 1 <= n <= n_docs], len(raw) - sum(1 <= n <= n_docs for n in raw)


def citation_indicators(sentence, n_docs):
    """Recognize grouped references for citation presence without changing PAWC."""
    singles, invalid = citations(sentence, n_docs)
    grouped = [int(value) for match in GROUPED_CITATION_RE.finditer(sentence)
               for value in re.findall(r"\d+", match.group())]
    valid = [n for n in grouped if 1 <= n <= n_docs]
    return sorted(set(singles + valid)), invalid + len(grouped) - len(valid), len(grouped) > 0


def pawc(answer, n_docs=5):
    """Reference-code position-adjusted count and normalized shares.

    The reference uses zero-based sentence index i, exp(-i/(N-1)), tokens longer
    than two characters, and divides multi-cited sentences equally. Its zero
    total-weight normalized result is uniform, unlike a NaN convention.
    """
    sents = sentences(answer)
    scores = [0.0] * n_docs
    invalid = 0
    for i, sentence in enumerate(sents):
        cited, bad = citations(sentence, n_docs)
        invalid += bad
        if not cited:
            continue
        words = sum(len(t) > 2 for t in WORD_RE.findall(sentence))
        weight = words * (math.exp(-i / (len(sents) - 1)) if len(sents) > 1 else 1)
        for source in cited:
            scores[source - 1] += weight / len(cited)
    total = sum(scores)
    shares = [x / total for x in scores] if total else ([1 / n_docs] * n_docs if n_docs else [])
    return {"scores": scores, "shares": shares, "invalid_citations": invalid, "n_sentences": len(sents)}


def paper_pawc_share(answer, n_docs):
    """Paper Eq. 3: cited words decayed by i/N, divided by all answer words."""
    sents = sentences(answer)
    denominator = sum(len(WORD_RE.findall(s)) for s in sents)
    if not denominator:
        return [None] * n_docs
    counts = [0.] * n_docs
    for i, sentence in enumerate(sents):
        cited, _ = citations(sentence, n_docs)
        if cited:
            weight = len(WORD_RE.findall(sentence)) * math.exp(-i / len(sents)) / len(cited)
            for source in cited:
                counts[source - 1] += weight
    return [x / denominator for x in counts]


def metrics(answer, target_slot, n_docs, name):
    answer = answer.strip()
    if not answer:
        return {"cited": 0, "mentioned": 0, "pawc_target": 0., "pawc_share": None,
                "pawc_share_paper": None,
                "first_cite_pos": None, "first_mention_pos": None, "first_cite_rr": 0., "first_mention_rr": 0.,
                "invalid_citations": 0, "n_sentences": 0, "answer_words": 0,
                "grouped_citations": 0, "single_citations": 0}
    scores = pawc(answer, n_docs)
    paper_shares = paper_pawc_share(answer, n_docs)
    sents = sentences(answer)
    cite_pos = next((i for i, sent in enumerate(sents, 1) if target_slot in citation_indicators(sent, n_docs)[0]), None) if target_slot else None
    mention_pos = next((i for i, sent in enumerate(sents, 1) if re.search(rf"\b{re.escape(name)}\b", sent, re.I)), None) if name else None
    return {"cited": int(cite_pos is not None), "mentioned": int(mention_pos is not None),
            "pawc_target": scores["scores"][target_slot - 1] if target_slot else 0.,
            "pawc_share": scores["shares"][target_slot - 1] if target_slot else None,
            "pawc_share_paper": paper_shares[target_slot - 1] if target_slot else None,
            "first_cite_pos": cite_pos, "first_mention_pos": mention_pos,
            "first_cite_rr": 1 / cite_pos if cite_pos else 0., "first_mention_rr": 1 / mention_pos if mention_pos else 0.,
            "invalid_citations": scores["invalid_citations"], "n_sentences": len(sents),
            "answer_words": len(answer.split()),
            "grouped_citations": sum(citation_indicators(sent, n_docs)[2] for sent in sents),
            "single_citations": sum(len(CITATION_RE.findall(sent)) for sent in sents)}


def make_context(ordered, repeat, seed, mode="retrieved", target=None):
    top = ordered[:5] if mode == "retrieved" else [d for d in ordered if d["id"] != "TARGET"][:4] + ([target] if target else [])
    page_id = (target or next((d for d in top if d["id"] == "TARGET"), {})).get("page_id")
    query_key = (target or next((d for d in top if d["id"] == "TARGET"), {})).get("query_key")
    top = sorted(top, key=lambda d: canon_sha([seed, page_id, query_key, repeat, d["id"]]))
    slot = next((i for i, d in enumerate(top, 1) if d["id"] == "TARGET"), None)
    return {"docs": top, "retrieved": slot is not None, "target_slot": slot,
            "n_docs": len(top), "n_snippet_docs": sum(d.get("text_source") == "snippet" for d in top),
            "context_sha": canon_sha([(d["id"], d.get("view")) for d in top])}


def answer_messages(query, context):
    blocks = [context_block(i, d["view"], d.get("root_domain", "")) for i, d in enumerate(context["docs"], 1)]
    return [{"role": "system", "content": "Answer the question helpfully using the numbered sources. Cite each factual sentence with source numbers like [1]. Do not invent facts."},
            {"role": "user", "content": f"Question: {query}\n\nSources:\n\n" + "\n\n".join(blocks)}]
