import json

from src.agents import additive_enhancer_agent as agent

BUNDLE = {"page_title": "Sunny Bakery", "headings": ["Menu"],
          "raw_extracted_text": "Sunny Bakery bakes sourdough daily. Open 7am to 3pm. Call 813-555-0142. Croissants $4."}


def _fake(payload, calls=None):
    def call(prompt, **kwargs):
        if calls is not None:
            calls.append(prompt)
        return payload if isinstance(payload, str) else json.dumps(payload)
    return call


def test_keeps_supported_and_drops_invented_numbers(monkeypatch):
    monkeypatch.setattr(agent, "call_llm", _fake({
        "name": "Sunny Bakery", "title": "Sunny Bakery", "meta_description": "Daily sourdough.",
        "summary": "Sunny Bakery bakes sourdough daily. It was founded in 1998.",
        "key_facts": ["Open 7am to 3pm", "Croissants $4", "Croissants $5"],
        "faq": [{"question": "How do I call?", "answer": "Call 813-555-0142."},
                {"question": "Delivery?", "answer": "Delivery within 10 miles."}],
    }))
    r = agent.run(BUNDLE, model="m")
    assert r.summary == "Sunny Bakery bakes sourdough daily."
    assert r.key_facts == ["Open 7am to 3pm", "Croissants $4"]
    assert [f.question for f in r.faq] == ["How do I call?"]
    assert len(r.dropped) == 3  # 1998, $5, 10 miles


def test_original_page_is_kept_verbatim(monkeypatch):
    monkeypatch.setattr(agent, "call_llm", _fake({"name": "Sunny Bakery", "summary": "Bakes sourdough daily."}))
    r = agent.run(BUNDLE, model="m")
    md = r.enhanced_markdown()
    assert BUNDLE["raw_extracted_text"] in md
    assert md.index("## Overview") < md.index("## Original page")


def test_repairs_invalid_json_once(monkeypatch):
    calls = []
    answers = iter(["not json", json.dumps({"name": "Sunny Bakery"})])
    monkeypatch.setattr(agent, "call_llm", lambda prompt, **kw: calls.append(prompt) or next(answers))
    r = agent.run(BUNDLE, model="m")
    assert r.name == "Sunny Bakery" and len(calls) == 2 and "not valid JSON" in calls[1]


def test_internal_notes_count_as_evidence(monkeypatch):
    bundle = dict(BUNDLE, internal_notes="Founded in 1998.")
    monkeypatch.setattr(agent, "call_llm", _fake({"summary": "It was founded in 1998."}))
    assert agent.run(bundle, model="m").summary == "It was founded in 1998."
