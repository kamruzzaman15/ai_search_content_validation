from __future__ import annotations
import json
import pytest
from geo_experiment.budget import RequestBudget, ContextOverflow, truncation_guard
from geo_experiment.claims import judge_claims, plan_scan, valid_quote
from geo_experiment.snapshot import source_passages
from geo_experiment.llm import ModelGone


def test_large_passage_split_and_budgeted_scan():
    large = "<html><body><script type='application/ld+json'>" + json.dumps({"@type": "LocalBusiness", "menu": ["espresso"] * 400}) + "</script></body></html>"
    snap = {"page_title": "Cafe", "meta_description": "", "json_ld": {"@type": "LocalBusiness", "menu": ["espresso"] * 400},
            "raw_extracted_text": "", "source_url": "https://example.com"}
    passages = source_passages(large, snap)
    assert max(len(p["text"]) for p in passages) <= 1000
    claims = [{"claim_id": f"c{i}", "text": "Cafe serves espresso", "type": "service"} for i in range(24)]
    plan = plan_scan(claims, passages, RequestBudget(), max_requests=1000)
    assert len(plan["claim_batches"]) >= 1
    for batch, _, window in plan["requests"]:
        messages = [{"role": "system", "content": "Check each claim against only this evidence. Reply JSON: {\"verdicts\":[{\"claim_id\":\"...\",\"verdict\":\"supported|contradicted|not_in_window\",\"quote\":\"...\"}]}. Include a verbatim evidence quote for positive verdicts. Never infer missing facts."},
                    {"role": "user", "content": json.dumps({"claims": batch, "passages": window}, ensure_ascii=False)}]
        assert RequestBudget().check(messages, reserve=1024 + 96 * len(batch))
    assert valid_quote("espresso espresso", passages[-1]["parent_text"])


def test_no_absence_when_request_fails_or_cap():
    claims = [{"claim_id": "c1", "text": "Open at 8", "type": "hours"}]
    passages = [{"id": "0", "text": "Cafe menu"}]
    def fail(*args, **kwargs): raise RuntimeError("model down")
    with pytest.raises(RuntimeError, match="model down"):
        judge_claims(claims, passages, fail, "qwen")
    rows, _ = judge_claims(claims, passages, fail, "qwen", max_requests=0)
    assert rows["c1"]["verdict"] == "unresolved"
    assert truncation_guard({"done_reason": "length"})


def test_truncated_batch_splits_before_absence():
    claims = [{"claim_id": f"c{i}", "text": f"Claim {i}", "type": "other"} for i in range(10)]
    passages = [{"id": "0", "text": "A complete original source passage."}]
    sizes = []
    def answer(messages, *_args, **_kwargs):
        batch = json.loads(messages[1]["content"])["claims"]
        sizes.append(len(batch))
        if len(batch) > 1:
            raise ValueError("output_truncated")
        return json.dumps({"verdicts": [{"claim_id": batch[0]["claim_id"], "verdict": "not_in_window"}]})
    rows, _ = judge_claims(claims, passages, answer, "qwen", max_requests=100)
    assert all(row["verdict"] == "unsupported" and row["coverage"] == 1 for row in rows.values())
    assert 10 in sizes and 1 in sizes


def test_passages_cover_footer_tables_and_deduplicate():
    html = "<html><body><footer><div><span>Open at 8 am</span></div></footer><table><tr><td>Espresso $4</td></tr></table><h4>Our menu</h4></body></html>"
    snap = {"page_title": "Cafe", "meta_description": "", "json_ld": {},
            "tables": [["Espresso $4"]], "raw_extracted_text": "Open at 8 am\nEspresso $4"}
    passages = source_passages(html, snap)
    texts = [p["text"] for p in passages]
    assert "Open at 8 am" in texts and "Espresso $4" in texts and "Our menu" in texts
    assert texts.count("Open at 8 am") == 1


def test_all_jsonld_blocks_are_evidence_and_model_loss_propagates():
    html = ('<script type="application/ld+json">{"@type":"LocalBusiness","name":"Cafe"}</script>'
            '<script type="application/ld+json">{"@type":"LocalBusiness","openingHours":"Mo 08:00-17:00"}</script>')
    passages = source_passages(html, {"json_ld": {}, "raw_extracted_text": ""})
    assert any("Mo 08:00-17:00" in p["text"] for p in passages)
    def gone(*_args, **_kwargs):
        raise ModelGone("qwen")
    with pytest.raises(ModelGone):
        judge_claims([{"claim_id": "c", "text": "Open Monday", "type": "hours"}], passages, gone, "qwen")


def test_full_source_negative_requires_complete_evidence():
    claims = [{"claim_id": "c", "text": "Open at midnight", "type": "hours"}]
    passages = [{"id": "a", "text": "Open at 8 am"}, {"id": "b", "text": "Closes at 5 pm"}]
    seen = []
    def answer(messages, *_args, **_kwargs):
        seen.append(json.loads(messages[1]["content"])["passages"])
        return json.dumps({"verdicts": [{"claim_id": "c", "verdict": "not_in_window"}]})
    rows, plan = judge_claims(claims, passages, answer, "qwen")
    assert plan["mode"] == "full_source" and len(seen) == 1
    assert {p["id"] for p in seen[0]} == {"a", "b"}
    assert rows["c"]["verdict"] == "unsupported" and rows["c"]["coverage"] == 1
