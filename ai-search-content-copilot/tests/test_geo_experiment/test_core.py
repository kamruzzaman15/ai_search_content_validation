from __future__ import annotations
import json
import math
from pathlib import Path
import pytest
from geo_experiment.select import ordered_candidates, assign_queries
from geo_experiment.render import render_page
from geo_experiment.seo import audit
from geo_experiment.rank import bm25_scores, order, target_metrics
from geo_experiment.geo import pawc, metrics
from geo_experiment.claims import partition, valid_quote, judge_claims, claim_type
from geo_experiment.stats import page_difference, paired_summary, holm, triple_intersection
from geo_experiment.store import JsonlStore
from geo_experiment.hashing import request_sha, call_key


def test_selection_reproducible():
    candidates = [{"root_domain": str(i), "sector": "coffee" if i % 2 else "skincare",
                   "urls": [{"surface": "organic"}], "queries": [{"query_type": "local", "cited": False}]}
                  for i in range(20)]
    a = [x["root_domain"] for x in ordered_candidates(candidates, 42)]
    assert a == [x["root_domain"] for x in ordered_candidates(candidates, 42)]
    assert a != [x["root_domain"] for x in ordered_candidates(candidates, 43)]
    assert sum(candidates[int(x)]["sector"] == "coffee" for x in a[:10]) == 5


def test_render_and_seo():
    page = {"title": "A neighborhood coffee shop in Miami", "meta_description": "Coffee and breakfast served in our Miami neighborhood, with details about our menu and location.",
            "h1": "Example Coffee", "sections": [{"heading": "Coffee and breakfast", "body": "Espresso and pastries."}],
            "business": {"name": "Example Coffee", "address": "1 Main St", "telephone": "555-123-4567"},
            "canonical": "https://example.com/", "images": [{"src": "/front.jpg", "alt": "Storefront"}]}
    html = render_page(page)
    assert html.count("<h1>") == 1
    assert "<script type=\"application/ld+json\">" in html
    score = audit(html)
    assert score["checks"]["image_alt"]
    assert score["checks"]["localbusiness_jsonld"]
    assert audit(html.replace('alt="Storefront"', 'alt=""'))["checks"]["image_alt"] is False


def test_bm25():
    scores = bm25_scores("coffee espresso", ["espresso coffee beans", "skin cream moisturizer", "coffee shop"])
    assert scores[0] > scores[2] > scores[1]
    docs = [{"id": "TARGET"}, {"id": "competitor", "organic_rank": 1}]
    assert target_metrics(order(docs, [1., 1.]))["rank"] == 2


def test_pawc_reference_fixture():
    cases = json.loads((Path(__file__).parent / "fixtures" / "pawc_reference.json").read_text())
    for case in cases:
        # Construct text with the same sentence tokens and citation lists as the reference input.
        answer = "\n\n".join(s[1] for s in case["sentences"])
        result = pawc(answer, case["n"])
        assert result["scores"] == pytest.approx(case["expected_scores"], abs=1e-9)
        assert result["shares"] == pytest.approx(case["expected_shares"], abs=1e-9)
    m = metrics("A coffee shop serves espresso. [1]", None, 2, "Other")
    assert m["cited"] == 0 and m["pawc_target"] == 0


def test_claim_partition_and_coverage():
    claims = [{"claim_id": "a", "text": "Opens at 7 am", "type": "hours"},
              {"claim_id": "b", "text": "Offers espresso", "type": "service"}]
    q = {"a": {"verdict": "unsupported"}, "b": {"verdict": "supported"}}
    c = {"a": {"verdict": "contradicted"}, "b": {"verdict": "supported"}}
    rows, summary = partition(claims, q, c, "Offers espresso")
    assert summary["claims_n_rejected"] == 1
    assert rows[0]["hard_fact_warning"]
    assert valid_quote("Offers espresso", "The shop offers espresso daily")
    calls = []
    def answer(messages, *_args, **_kwargs):
        calls.append(messages)
        return json.dumps({"verdict": "not_in_window"})
    verdicts, plan = judge_claims(claims[:1], [{"id": "1", "text": "Other hours"}, {"id": "2", "text": "No hours listed"}], answer, "qwen", max_requests=0)
    assert verdicts["a"]["verdict"] == "unresolved"
    assert verdicts["a"]["coverage"] < 1


def test_hard_fact_synonyms_and_untyped_values():
    assert claim_type("opening_hours") == "hours"
    assert claim_type("prices") == "price"
    claims = [{"claim_id": "a", "text": "Call 555-123-4567; open 8 am; $14 in 2025", "type": "other"}]
    supported = {"a": {"verdict": "supported"}}
    rows, _ = partition(claims, supported, supported, "Cafe")
    assert rows[0]["hard_fact_warning"]
    assert {"contact_new", "hours_new", "price_new", "year_new"} <= set(rows[0]["flags"])
    _, summary = partition([], {}, {}, "Cafe", rewritten_text="Call 555-123-4567; open 8 am; espresso $14")
    assert {"contact_new", "hours_new", "price_new"} <= {
        warning["flags"][0] for warning in summary["hard_fact_warnings"]}


def test_paired_statistics_and_cache(tmp_path):
    expected = [("q1", "qwen", 0), ("q1", "claude", 0), ("q2", "qwen", 0), ("q2", "claude", 0)]
    cells = {key: {"A": {"status": "ok", "cited": 0, "mode": "retrieved", "geo_ranker": "cross"},
                   "C": {"status": "ok", "cited": 1, "mode": "retrieved", "geo_ranker": "cross"}}
             for key in expected}
    cells[("q2", "qwen", 0)]["A"]["status"] = "error"
    result = page_difference(cells, "C-A", "cited", expected, required_models=("qwen", "claude"))
    assert result["difference"] == 1
    cells[("q2", "qwen", 0)]["C"]["cited"] = 1000
    assert page_difference(cells, "C-A", "cited", expected, required_models=("qwen", "claude"))["difference"] == 1
    assert paired_summary([0] * 8)["p"] == 1
    assert len(holm({})) == 10
    store = JsonlStore(tmp_path / "records.jsonl")
    store.append({"key": "x", "status": "ok", "value": 1})
    assert not JsonlStore(tmp_path / "records.jsonl").needs_work("x")
    sha = request_sha("qwen", [{"role": "user", "content": "x"}], {"seed": 0}, None)
    assert call_key(sha, "answer:r0") != call_key(sha, "answer:r1")
    assert sha != request_sha("qwen", [{"role": "user", "content": "y"}], {"seed": 0}, None)


def test_triple_intersection_adds_up():
    expected = [("q", "qwen", 0)]
    cells = {expected[0]: {v: {"status": "ok", "value": x} for v, x in (("A", 1), ("B", 2), ("C", 5))}}
    result = triple_intersection(cells, "value", expected)
    assert result["C-A"]["difference"] == result["C-B"]["difference"] + result["B-A"]["difference"]


def test_ollama_num_batch_env_is_sent_but_not_hashed(monkeypatch):
    from geo_experiment import llm
    sent = []

    class Resp:
        status_code = 200
        text = ""
        def raise_for_status(self):
            pass
        def json(self):
            return {"message": {"content": "ok"}, "done_reason": "stop"}

    class Session:
        def post(self, url, json, timeout):
            sent.append(json)
            return Resp()

    options = {"temperature": 0}
    monkeypatch.setenv("OLLAMA_NUM_BATCH", "128")
    llm.ollama_send("m", [{"role": "user", "content": "hi"}], options, session=Session())
    assert sent[0]["options"]["num_batch"] == 128 and "num_batch" not in options
    monkeypatch.delenv("OLLAMA_NUM_BATCH")
    llm.ollama_send("m", [{"role": "user", "content": "hi"}], options, session=Session())
    assert "num_batch" not in sent[1]["options"]
