from __future__ import annotations
import json
from contextlib import nullcontext

from geo_experiment import cli
from geo_experiment.claims import extract_claims, judge_claims
from geo_experiment.fetch import polite_get
from geo_experiment.geo import metrics
from geo_experiment.render import render_page
from geo_experiment.jsonld import local_entity
from geo_experiment.stats import page_difference
from geo_experiment.store import JsonlStore, atomic_write_json, read_json


def test_html_without_header_charset_keeps_utf8(tmp_path, monkeypatch):
    monkeypatch.setattr("geo_experiment.fetch.robots_allowed", lambda *_args: True)
    class Response:
        status_code = 200
        headers = {"Content-Type": "text/html"}
        encoding = "ISO-8859-1"  # requests' default, not a declared charset
        def iter_content(self, _size):
            yield '<html><head><meta charset="utf-8"></head><body>Joe’s Café</body></html>'.encode("utf-8")
        def close(self):
            pass
    class Session:
        def get(self, *_args, **_kwargs):
            return Response()
    resolver = lambda *_args: [(None, None, None, None, ("93.184.215.14", 443))]
    row = polite_get("https://example.test/", tmp_path, Session(), resolver)
    assert row["status"] == "ok"
    assert "Joe’s Café" in row["html"]
    assert "Joe’s Café" in polite_get("https://example.test/", tmp_path)["html"]


def test_claim_extraction_empty_and_short_malformed_sections():
    page = {"title": "Example", "h1": "Example", "sections": [
        {"heading": "Hours", "body": "We open at 8 am."},
        {"heading": "Bad", "body": "See us."}]}
    calls = []
    def send(messages, prompt_version, *_args, **_kwargs):
        calls.append(prompt_version)
        content = messages[1]["content"]
        if "Hours" in content:
            return '{"claims":[{"text":"We open at 8 am","type":"hours"}]}'
        if "Bad" in content:
            return "broken JSON"
        return "{}"
    claims = extract_claims(page, send, "p", "B")
    assert [c["claim_id"] for c in claims] == ["p:B:0"]
    assert len(claims.incomplete_sections) == 1
    assert "claims_extract_repair_v1" in calls


def test_split_passage_parent_quote_checked_without_sending_parent():
    passages = [{"id": "0", "text": "Joe’s Café has", "parent_text": "Joe’s Café has espresso and tea."},
                {"id": "1", "text": "espresso and tea.", "parent_text": "Joe’s Café has espresso and tea."}]
    sent = []
    def send(messages, *_args, **_kwargs):
        sent.append(messages[1]["content"])
        return '{"verdicts":[{"claim_id":"c","verdict":"supported","passage_id":"0","quote":"Café has espresso"}]}'
    result, _ = judge_claims([{"claim_id": "c", "text": "Café has espresso"}], passages, send, "qwen")
    assert result["c"]["verdict"] == "supported"
    assert all("parent_text" not in message for message in sent)


def test_whitespace_answer_uses_empty_defaults():
    result = metrics(" \n ", 1, 5, "Example")
    assert result["pawc_share"] is None
    assert result["pawc_target"] == 0
    assert result["n_sentences"] == 0


def test_render_keeps_local_subtype_and_properties():
    business = {"@type": "CafeOrCoffeeShop", "name": "Example", "geo": {"latitude": 1.0},
                "priceRange": "$$", "sameAs": ["https://example.test/social"],
                "openingHoursSpecification": [{"dayOfWeek": "Monday"}]}
    html = render_page({"title": "Example", "h1": "Example", "business": business})
    assert local_entity(html)["@type"] == "CafeOrCoffeeShop"
    for key in ("geo", "priceRange", "sameAs", "openingHoursSpecification"):
        assert local_entity(html)[key] == business[key]


def test_report_uses_saved_evaluation_design(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    atomic_write_json(manifest, {"pages": []})
    atomic_write_json(tmp_path / "evaluation_design.json", {"answer_models": ["qwen"],
                      "repeats": {"qwen": 3, "claude": 1}, "modes": ["retrieved"], "geo_ranker": "bm25"})
    received = {}
    def fake_report(_out, _manifest, **kwargs):
        received.update(kwargs)
        return tmp_path / "report.md"
    monkeypatch.setattr("geo_experiment.report.render_report", fake_report)
    args = cli.parser().parse_args(["report", "--manifest", str(manifest)])
    cli.do_report(args)
    assert received["answer_models"] == ("qwen",)
    assert received["claude_repeats"] == 1
    assert received["geo_ranker"] == "bm25"
    override = cli.parser().parse_args(["report", "--manifest", str(manifest), "--repeats", "2"])
    cli.do_report(override)
    assert received["repeats"] == 2


def test_evaluate_saves_design_without_model_calls(tmp_path):
    manifest = tmp_path / "manifest.json"
    atomic_write_json(manifest, {"pages": []})
    JsonlStore(tmp_path / "rankings.jsonl").append({"key": "sentinel", "status": "ok"})
    args = cli.parser().parse_args(["evaluate", "--manifest", str(manifest), "--models", "qwen",
                                    "--claude-repeats", "1"])
    cli.do_evaluate(args)
    assert read_json(tmp_path / "evaluation_design.json")["answer_models"] == ["qwen"]


def test_per_model_difference_weights_queries_equally():
    expected = [("q1", "qwen", r) for r in range(3)] + [("q2", "qwen", 0)]
    cells = {cell: {"C": {"status": "ok", "cited": int(cell[0] == "q1")},
                    "A": {"status": "ok", "cited": 0}} for cell in expected}
    result = page_difference(cells, "C-A", "cited", expected)
    assert result["difference"] == .5


def test_partial_extraction_keeps_judged_claims_without_page_metric(tmp_path, monkeypatch):
    page_id = "partial"
    manifest = tmp_path / "manifest.json"
    atomic_write_json(manifest, {"pages": [{"page_id": page_id, "name": "Example",
                      "queries": [], "sector": "coffee"}]})
    snapshot_dir = tmp_path / "snapshots" / page_id
    snapshot_dir.mkdir(parents=True)
    (snapshot_dir / "page.html").write_text("<html><body>Open at 8 am.</body></html>", encoding="utf-8")
    atomic_write_json(snapshot_dir / "snapshot.json", {})
    version_dir = tmp_path / "versions" / page_id
    version_dir.mkdir(parents=True)
    atomic_write_json(version_dir / "B.json", {"status": "ok", "page": {
        "title": "Example", "h1": "Example", "sections": [{"heading": "Hours", "body": "Open at 8 am."}]}})

    from geo_experiment.claims import ExtractedClaims
    from geo_experiment import models
    claims = ExtractedClaims()
    claims.append({"claim_id": "partial:B:0", "text": "Open at 8 am.", "type": "hours"})
    claims.incomplete_sections.append({"section": "Bad", "error_kind": "ValueError"})
    monkeypatch.setattr("geo_experiment.claims.extract_claims", lambda *_args: claims)
    monkeypatch.setattr("geo_experiment.claims.judge_claims", lambda *_args: (
        {"partial:B:0": {"verdict": "supported", "coverage": 1.,
                          "covered_passages": ["0"], "uncovered_reasons": []}},
        {"n_planned": 0, "requests": [], "capped": False, "windows": [], "claim_batches": []}))
    monkeypatch.setattr("geo_experiment.snapshot.source_passages", lambda *_args: [
        {"id": "0", "text": "Open at 8 am."}])
    monkeypatch.setattr(models, "residency_gate", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(models, "model_session", lambda *_args, **_kwargs: nullcontext())
    class FakeClaude:
        def close(self):
            pass
    monkeypatch.setattr("geo_experiment.llm.make_claude", lambda *_args: FakeClaude())
    monkeypatch.setattr(cli, "_make_llm_call", lambda *_args: (lambda *_a, **_k: "{}", None))
    args = cli.parser().parse_args(["evaluate", "--manifest", str(manifest), "--tasks", "claims"])
    cli.do_evaluate(args)
    assert not (tmp_path / "claims_final.jsonl").exists()
    from geo_experiment.analysis import records, current_claim_results
    row = current_claim_results(tmp_path, {"pages": [{"page_id": page_id}]}, records(tmp_path))[0]
    assert row["status"] == "incomplete"
    assert row["claims"][0]["category"] == "supported"
    assert row["claims_n_rejected"] is None
    assert len(row["incomplete_sections"]) == 1
