from __future__ import annotations
import json
from geo_experiment.claims import judge_claims, pass1_requests, plan_scan
from geo_experiment.budget import RequestBudget
from geo_experiment.page import parse_original, page_text
from geo_experiment.render import render_page
from geo_experiment.rewrite import rewrite_b
from geo_experiment.seo import audit
from geo_experiment.snapshot import from_html, source_passages
from geo_experiment.llm import OutputTruncated
from geo_experiment import cli
from geo_experiment.store import atomic_write_json
import pytest


def test_inline_markup_is_one_quoteable_passage():
    html = ('<p>We serve <a href="/menu">cold brew</a> and espresso.</p>'
            '<ul><li><span>Monday</span> <span>7am–3pm</span></li></ul>')
    passages = source_passages(html, from_html(html, "https://example.test/"))
    assert any("We serve cold brew and espresso." in p["text"] for p in passages)
    assert any("Monday 7am–3pm" in p["text"] for p in passages)
    claims = [{"claim_id": "hours", "text": "Open Monday 7am–3pm", "type": "hours"}]
    def answer(messages, *_args, **_kwargs):
        window = json.loads(messages[1]["content"])["passages"]
        passage = next(p for p in window if "Monday 7am–3pm" in p["text"])
        return json.dumps({"verdicts": [{"claim_id": "hours", "verdict": "supported",
                                      "passage_id": passage["id"], "quote": "Monday 7am–3pm"}]})
    result, _ = judge_claims(claims, passages, answer, "qwen")
    assert result["hours"]["verdict"] == "supported"


def test_original_includes_extractor_only_text_without_navigation():
    html = ('<nav><li>Products</li></nav><main><h1>Acme Cafe</h1><p>Coffee.</p>'
            '<div><span>Monday</span> <span>7am–3pm</span></div>'
            '<address>1 Main Street</address></main>')
    snapshot = from_html(html, "https://example.test/")
    snapshot["raw_extracted_text"] = "Coffee.\nMonday 7am–3pm\n1 Main Street\nQuiet patio seating."
    page = parse_original(html, snapshot)
    body = page_text(page)
    assert "Products" not in body
    assert "Monday 7am–3pm" in body and "1 Main Street" in body
    assert "Quiet patio seating." in body
    assert page["original_text_coverage"] == 1


def test_rewrite_b_schema_keys_and_no_repair_after_truncation():
    seen = []
    def send(messages, *_args, **_kwargs):
        seen.append(messages)
        raise OutputTruncated("output_truncated")
    with pytest.raises(OutputTruncated):
        rewrite_b({"page_title": "Cafe"}, {"business": {}}, send)
    assert len(seen) == 1
    assert "openingHours" in seen[0][0]["content"] and "telephone" in seen[0][0]["content"]


def test_markdown_creates_real_links_and_lists():
    html = render_page({"title": "Cafe", "h1": "Cafe", "sections": [{"heading": "Menu",
        "body": "**Coffee** at [our menu](https://example.test/menu)\n1. Espresso\n2. Tea"}]})
    assert '<a href="https://example.test/menu">our menu</a>' in html
    assert "<strong>Coffee</strong>" in html and "<ol><li>Espresso</li><li>Tea</li></ol>" in html
    assert audit(html)["checks"]["descriptive_links"]


def test_invalid_positive_quote_cannot_become_unsupported():
    claims = [{"claim_id": "x", "text": "Open until midnight", "type": "hours"}]
    passages = [{"id": "0", "text": "Open until 5 pm."}]
    calls = []
    def answer(messages, prompt, *_args, **_kwargs):
        calls.append(prompt)
        verdict = "supported" if len(calls) == 1 else "not_in_window"
        return json.dumps({"verdicts": [{"claim_id": "x", "verdict": verdict,
                                      "passage_id": "0", "quote": "Open until midnight"}]})
    result, _ = judge_claims(claims, passages, answer, "qwen")
    assert result["x"]["verdict"] == "unresolved"
    assert result["x"]["invalid_evidence_seen"]


def test_status_uses_named_manifest(tmp_path):
    path = tmp_path / "sample.json"
    atomic_write_json(path, {"pages": [{"page_id": "one"}]})
    args = cli.parser().parse_args(["status", "--manifest", str(path)])
    assert cli.do_status(args)["selected_pages"] == 1


def test_pass1_batches_and_includes_hard_values():
    passages = [{"id": str(i), "text": "Coffee and tea are available."} for i in range(12)]
    passages.append({"id": "hours", "text": "Open at 8am on Monday."})
    claims = [{"claim_id": f"c{i}", "text": "Open at 8am", "type": "hours"} for i in range(25)]
    requests = pass1_requests(claims, passages, RequestBudget())
    assert 0 < len(requests) < len(claims)
    assert sum(len(batch) for batch, _ in requests) == len(claims)
    for batch, evidence in requests:
        assert any(p["id"] == "hours" for p in evidence)
        RequestBudget().check([{"role": "system", "content": "judge"},
            {"role": "user", "content": json.dumps({"claims": batch, "passages": evidence})}],
            reserve=1024 + 96 * len(batch))


def test_scan_windows_overlap_when_budget_requires_split():
    passages = [{"id": str(i), "text": "Ordinary menu detail " + ("x" * 900)} for i in range(30)]
    plan = plan_scan([{"claim_id": "c", "text": "A claim"}], passages, RequestBudget(context_limit=4500), 100)
    assert len(plan["windows"]) > 1
    assert plan["windows"][0][-1]["id"] == plan["windows"][1][0]["id"]
