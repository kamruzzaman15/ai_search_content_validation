from __future__ import annotations
import json
from geo_experiment import rewrite
from src.agents import markdown_writer_agent, content_reviser_agent, product_research_agent
from src.schemas import LocalBusinessFacts

LONG = " ".join(f"word{i}" for i in range(2000))
BUNDLE = {"page_title": "Cafe", "headings": ["Menu"], "paragraphs": ["Para only in paragraphs."] * 40,
          "bullets": [f"bullet {i}" for i in range(60)], "raw_extracted_text": LONG}


def test_full_evidence_keeps_whole_page_and_compact_is_unchanged():
    full = rewrite.evidence_block(BUNDLE, full=True)
    assert LONG in full and "Para only in paragraphs." in full and "bullet 59" in full
    compact = rewrite.evidence_block(BUNDLE)
    assert LONG not in compact and LONG[:3000] in compact and "bullet 59" not in compact


def test_rewrite_b_preserve_uses_new_prompt_version_and_full_page():
    seen = {}
    def call(messages, version, sample, reserve=0, seed=0):
        seen.update(messages=messages, version=version, reserve=reserve)
        return json.dumps({"title": "t", "meta_description": "m", "h1": "h", "sections": [], "business": {}})
    rewrite.rewrite_b(BUNDLE, {"business": {}}, call, mode="preserve")
    assert seen["version"] == "rewrite_b_preserve_v1" and seen["reserve"] == 8192
    assert "Keep every fact" in seen["messages"][0]["content"] and LONG in seen["messages"][1]["content"]
    rewrite.rewrite_b(BUNDLE, {"business": {}}, call, mode="compact")
    assert seen["version"] == "rewrite_b_v1" and seen["messages"][0]["content"] == rewrite.B_PROMPT


def test_writer_and_reviser_get_original_page_only_in_preserve_mode(monkeypatch):
    prompts = []
    def fake(prompt, model=None, token=None, max_new_tokens=0, temperature=0):
        prompts.append((prompt, max_new_tokens)); return "# Cafe"
    monkeypatch.setattr(markdown_writer_agent, "call_llm", fake)
    monkeypatch.setattr(content_reviser_agent, "call_llm", fake)
    facts = LocalBusinessFacts(business_name="Cafe")
    markdown_writer_agent.run(facts, model="m", page_type="local_business", source_text="ORIGINAL TEXT")
    markdown_writer_agent.run(facts, model="m", page_type="local_business")
    assert "ORIGINAL TEXT" in prompts[0][0] and prompts[0][1] == 8192
    assert "ORIGINAL TEXT" not in prompts[1][0] and prompts[1][1] == 2048
    from typing import get_args
    from src.schemas import RevisionStrategy, StrategyName
    strategy = RevisionStrategy(strategy_name=get_args(StrategyName)[0], target_section="FAQ", rationale="r",
                                specific_instruction="add FAQ")
    content_reviser_agent.run("# Cafe", facts, [strategy], model="m", page_type="local_business",
                              source_text="ORIGINAL TEXT")
    assert "ORIGINAL TEXT" in prompts[2][0] and "do not shorten" in prompts[2][0] and prompts[2][1] == 8192


def test_research_full_evidence_is_uncapped():
    assert LONG in product_research_agent.evidence_text(BUNDLE, full=True)
    assert LONG not in product_research_agent.evidence_text(BUNDLE)


def test_multi_location_facts_validate():
    facts = LocalBusinessFacts.model_validate({"business_name": "Spa", "city": ["Miami", "Aventura"],
        "address": ["1 A St", "2 B St"], "telephone": ["305-1", "305-2"]})
    assert facts.city == "Miami" and facts.address == "1 A St; 2 B St" and facts.telephone == "305-1; 305-2"


def test_additive_keeps_original_and_gates_invented_numbers():
    base = {"title": "Cafe", "meta_description": "", "h1": "", "business": {},
            "sections": [{"heading": "Menu", "body": "Espresso $4. Call 305-707-5176."}]}
    bundle = {"raw_extracted_text": "Cafe in Tampa. Espresso $4. Call 305-707-5176.", "headings": ["Menu"]}
    reply = {"title": "Cafe - Coffee Shop in Tampa", "meta_description": "Coffee in Tampa", "h1": "Cafe",
             "summary": "Cafe is a coffee shop in Tampa. It has served 5000 customers since 1990.",
             "key_facts": ["Espresso costs $4", "Open 24 hours"],
             "faq": [{"question": "What is the phone?", "answer": "Call (305) 707-5176."},
                     {"question": "Price of latte?", "answer": "A latte is $6."}],
             "business": {"name": "Cafe", "telephone": "305-707-5176", "openingHours": "Mo-Su 00:00-23:59"}}
    seen = {}
    def call(messages, version, sample, reserve=0, seed=0):
        seen["version"] = version
        return json.dumps(reply)
    page, detail = rewrite.rewrite_additive(bundle, base, call)
    bodies = [s["body"] for s in page["sections"]]
    assert {"heading": "Menu", "body": "Espresso $4. Call 305-707-5176."} in page["sections"]
    assert bodies[0] == "Cafe is a coffee shop in Tampa."
    assert "- Espresso costs $4" in bodies[1] and "24" not in bodies[1]
    assert [s["heading"] for s in page["sections"]][-1] == "What is the phone?"
    assert detail["dropped_by_fact_gate"] == 3 and seen["version"] == "rewrite_b_additive_v1"
    assert page["business"].get("telephone") == "305-707-5176" and "openingHours" not in page["business"]
