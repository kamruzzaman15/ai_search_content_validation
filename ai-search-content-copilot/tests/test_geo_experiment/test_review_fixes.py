from __future__ import annotations
import json
import pytest

from geo_experiment.claims import judge_claims
from geo_experiment.geo import metrics
from geo_experiment.jsonld import local_entity
from geo_experiment.page import parse_original
from geo_experiment.rank import rank_config_sha
from geo_experiment.render import render_page
from geo_experiment.rewrite import rewrite_b, map_pipeline_output
from geo_experiment.seo import audit
from geo_experiment.snapshot import from_html
from geo_experiment.llm import LLMCallStore
from geo_experiment.stats import page_difference, paired_summary, holm


def test_local_jsonld_after_website_and_inside_graph():
    html = '''<html><head><title>Example Cafe</title>
    <script type="application/ld+json">{"@context":"https://schema.org","@type":"WebSite","name":"Example"}</script>
    <script type="application/ld+json">{"@context":"https://schema.org","@graph":[
      {"@type":"WebPage","name":"Home"},
      {"@type":"CafeOrCoffeeShop","name":"Example Cafe","address":"1 Main St","telephone":"555-1234"}]}</script>
    </head><body><h1>Example Cafe</h1><p>We serve coffee.</p></body></html>'''
    entity = local_entity(html)
    assert entity["@type"] == "CafeOrCoffeeShop"
    assert entity["@context"] == "https://schema.org"
    snapshot = from_html(html, "https://example.test/")
    page = parse_original(html, snapshot)
    assert page["business"]["name"] == "Example Cafe"
    assert audit(render_page(page))["checks"]["localbusiness_jsonld"]
    no_local = html.replace('"@type":"CafeOrCoffeeShop"', '"@type":"Organization"')
    assert parse_original(no_local, from_html(no_local, "https://example.test/"))["business"] == {}


def test_b_rejects_bad_shape_and_c_title_omits_missing_parts():
    base = {"title": "Example", "h1": "Example", "images": [], "canonical": "https://example.test/"}
    bundle = {"page_title": "Example", "raw_extracted_text": "Coffee."}
    with pytest.raises(ValueError, match="body must be a string"):
        rewrite_b(bundle, base, lambda *_args, **_kwargs: json.dumps({"title": "Example", "h1": "Example",
                  "sections": [{"heading": "Coffee", "body": ["bad"]}]}))
    page, _ = map_pipeline_output({"markdown": "# Example\n\nCoffee.", "facts_dict":
        {"business_name": "Example", "business_category": "Coffee shop"}}, base)
    assert page["title"] == "Example – Coffee shop"


def test_grouped_citations_count_for_presence_but_reference_pawc_is_unchanged():
    answer = "Example serves espresso [1, 3]."
    one = metrics(answer, 1, 3, "Example")
    three = metrics(answer, 3, 3, "Example")
    assert one["cited"] == three["cited"] == 1
    assert one["first_cite_pos"] == three["first_cite_pos"] == 1
    assert one["grouped_citations"] == 1
    assert one["pawc_target"] == 0  # reference code does not parse grouped citations


def test_bad_judge_json_is_repaired_or_unresolved_per_claim():
    claims = [{"claim_id": "a", "text": "Coffee served"}, {"claim_id": "b", "text": "Tea served"}]
    passages = [{"id": "1", "text": "Coffee served here. Tea served here."}]
    calls = []
    def send(messages, *_args, **_kwargs):
        calls.append(messages)
        return "not JSON"
    results, _ = judge_claims(claims, passages, send, "qwen")
    assert all(results[c["claim_id"]]["verdict"] == "unresolved" for c in claims)
    assert all("invalid_json" in results[c["claim_id"]]["uncovered_reasons"] for c in claims)
    assert len(calls) > 2  # repair and split requests were attempted


def test_json_call_cache_does_not_mark_malformed_output_ok(tmp_path):
    store = LLMCallStore(tmp_path / "calls.jsonl")
    messages = [{"role": "user", "content": "JSON"}]
    options = {"num_ctx": 16384, "num_predict": 100}
    calls = []
    def send(*_args):
        calls.append(1)
        return ("not JSON" if len(calls) == 1 else '{"ok":true}'), {}
    with pytest.raises(ValueError):
        store.call("qwen", messages, options, {"type": "object"}, "claims_judge_v2", "s0", send)
    assert store.call("qwen", messages, options, {"type": "object"}, "claims_judge_v2", "s0", send)["status"] == "ok"
    assert len(calls) == 2


def test_rank_config_ignores_device_and_unrelated_models():
    assert rank_config_sha("bm25", "dense-a", "cross-a", "cuda") == rank_config_sha(
        "bm25", "dense-b", "cross-b", "auto")
    assert rank_config_sha("dense", "dense-a", "cross-a", "cpu") == rank_config_sha(
        "dense", "dense-a", "cross-b", "cuda")
    assert rank_config_sha("dense", "dense-a", "cross-a") != rank_config_sha("dense", "dense-b", "cross-a")


def test_paired_coverage_and_pool_consistency():
    expected = [("q1", "qwen", i) for i in range(3)] + [("q1", "claude", 0)] + [
        ("q2", "qwen", i) for i in range(3)] + [("q2", "claude", 0)]
    cells = {cell: {"A": {"status": "ok", "cited": 0}, "B": {"status": "ok", "cited": 0},
                    "C": {"status": "ok", "cited": 1}} for cell in expected[:3]}
    result = page_difference(cells, "C-A", "cited", expected, required_models=("qwen", "claude"))
    assert result["coverage"] == 0.375 and result["reason"] == "low_coverage"
    cells[expected[3]] = {"B": {"status": "ok", "cited": 0}, "C": {"status": "ok", "cited": 1}}
    assert page_difference(cells, "C-B", "cited", expected)["reason"] == "eligible"
    assert page_difference(cells, "C-A", "cited", expected)["reason"] == "low_coverage"
    ranking = {"q1": {"A": {"status": "ok", "rr": .5, "pool_sha": "pool-a"},
                      "C": {"status": "ok", "rr": 1., "pool_sha": "pool-b"}}}
    assert page_difference(ranking, "C-A", "rr", ["q1"])["matched"] == 0
    assert len(holm({})) == 10
    small = paired_summary([1., 2., 3.], reps=30, min_pairs=8)
    assert small["estimable"] is False and small["p"] == 1.
    assert holm({"geo_cited_retrieved:C-A": small["p"]})["geo_cited_retrieved:C-A"] == 1.


def test_identical_versions_share_call_only_within_repeat(tmp_path):
    store = LLMCallStore(tmp_path / "calls.jsonl")
    messages = [{"role": "user", "content": "Same retrieved context"}]
    options = {"num_ctx": 16384, "num_predict": 100}
    sends = []
    def send(*_args):
        sends.append(1)
        return "Answer [1]", {}
    records = {}
    for repeat in (0, 1):
        for version in ("A", "B"):
            records[version, repeat] = store.call("claude", messages, options, None, "answer_v1",
                                                   f"answer:r{repeat}", send)["key"]
    assert records["A", 0] == records["B", 0]
    assert records["A", 1] == records["B", 1]
    assert records["A", 0] != records["A", 1]
    assert len(sends) == 2


def test_claude_incomplete_json_is_truncated(tmp_path):
    from geo_experiment.llm import OutputTruncated
    store = LLMCallStore(tmp_path / "calls.jsonl")
    with pytest.raises(OutputTruncated):
        store.call("claude-opus", [{"role": "user", "content": "judge"}],
                   {"num_ctx": 16384, "num_predict": 100}, {"type": "object"},
                   "claims_judge_v2", "s0", lambda *_: ('{"verdicts":[', {}))


def test_pipeline_call_cache_preserves_metadata_and_resumes(tmp_path, monkeypatch):
    from src import llm_client
    from geo_experiment.store import JsonlStore
    calls = []
    class Response:
        status_code = 200
        text = ""
        def raise_for_status(self): pass
        def json(self):
            return {"message": {"content": "  answer  "}, "done_reason": "stop",
                    "prompt_eval_count": 24, "eval_count": 2}
    def post(*_args, **_kwargs):
        calls.append(1)
        return Response()
    monkeypatch.setattr("requests.post", post)
    cache_path = tmp_path / "pipeline.jsonl"
    with llm_client.use_call_cache(cache_path):
        assert llm_client.call_llm("prompt", model="gemma4:31b") == "answer"
        assert llm_client.call_llm("prompt", model="gemma4:31b") == "answer"
    assert len(calls) == 1
    row = next(iter(JsonlStore(cache_path).latest.values()))
    assert row["meta"] == {"done_reason": "stop", "prompt_eval_count": 24, "eval_count": 2}


def test_permanent_competitor_fetch_uses_snippet_immediately(tmp_path):
    from geo_experiment.competitors import collect
    from geo_experiment.store import atomic_write_json, JsonlStore
    atomic_write_json(tmp_path / "pools_all.json", {"r:q": [{"url_norm": "https://other.test/",
        "url": "https://other.test/", "title": "Other", "snippet": "Coffee nearby"}]})
    manifest = {"pages": [{"queries": [{"key": "r:q"}]}]}
    calls = []
    def forbidden(*_args, **_kwargs):
        calls.append(1)
        return {"status": "error", "error_kind": "FetchRefused", "error": "HTTP 403"}
    collect(tmp_path, manifest, fetcher=forbidden)
    row = JsonlStore(tmp_path / "competitors.jsonl").effective("https://other.test/")
    assert len(calls) == 1 and row["status"] == "ok" and row["text_source"] == "snippet"


def test_run_all_stops_when_unload_cannot_be_confirmed(monkeypatch):
    from geo_experiment import cli, models
    visited = []
    def rewrite(_args):
        visited.append("rewrite")
        raise models.UnloadNotConfirmed("gemma4:31b")
    monkeypatch.setattr(cli, "do_competitors", lambda _args: {"pending": False})
    monkeypatch.setattr(cli, "do_rewrite", rewrite)
    monkeypatch.setattr(cli, "do_render", lambda _args: visited.append("render"))
    with pytest.raises(models.UnloadNotConfirmed):
        cli.do_run_all(object())
    assert visited == ["rewrite"]
