from __future__ import annotations
import json
import sys
import types
from src.agents import (product_research_agent, markdown_writer_agent, claim_verifier_agent,
    gap_analysis_agent, geo_simulator_agent, visibility_analyzer_agent, revision_strategy_agent,
    content_reviser_agent)
from src.schemas import LocalBusinessFacts, GEOSimResult, VisibilityGap


def _local_business_llm(prompt, **_kwargs):
    if "Extract local business facts" in prompt:
        return json.dumps({"business_name": "Example Coffee", "business_category": "Coffee shop",
            "short_summary": "A neighborhood coffee shop in Miami.", "city": "Miami",
            "services": [{"point": "espresso", "evidence": ["espresso served here"]}]})
    if "Write a factual public page" in prompt:
        return "# Example Coffee\n\n## Coffee\n\nEspresso served here."
    if "coverage score" in prompt.lower() or "coverage_score" in prompt:
        return json.dumps({"question": "What does Example Coffee offer?", "simulated_answer": "Espresso.",
            "coverage_score": 7, "key_facts_surfaced": ["espresso"], "key_facts_missed": []})
    if "visibility gaps" in prompt.lower():
        return "[]"
    if "missing_sections" in prompt:
        return json.dumps({"missing_sections": [], "unclear_claims": [],
            "recommended_internal_questions": [], "recommended_page_improvements": []})
    return json.dumps({"summary": {"total_claims": 0}, "claims": []})


def test_local_business_graph_real_langgraph(tmp_path, monkeypatch):
    import pytest
    pytest.importorskip("langgraph.graph")
    monkeypatch.delitem(sys.modules, "src.pipeline_langgraph", raising=False)
    from geo_experiment.rewrite import rewrite_c
    seen = []
    def fake(prompt, **kwargs):
        seen.append(prompt)
        return _local_business_llm(prompt, **kwargs)
    for module in (product_research_agent, markdown_writer_agent, claim_verifier_agent,
                   gap_analysis_agent, geo_simulator_agent, visibility_analyzer_agent,
                   revision_strategy_agent, content_reviser_agent):
        monkeypatch.setattr(module, "call_llm", fake)
    bundle = {"source_url": "https://example.com/", "page_title": "Example Coffee",
              "meta_description": "Coffee in Miami", "headings": ["Example Coffee"],
              "paragraphs": ["Espresso served here"], "bullets": [], "raw_extracted_text": "Espresso served here"}
    base = {"title": "Example Coffee", "h1": "Example Coffee", "images": [], "canonical": bundle["source_url"]}
    page, detail = rewrite_c(bundle, base, "real_graph", tmp_path, max_iterations=1)
    assert page["h1"] == "Example Coffee"
    assert "Espresso" in page["sections"][0]["body"]
    assert detail["final"]["page_type"] == "local_business"
    assert any("Extract local business facts" in prompt for prompt in seen)


def test_local_business_graph_offline(tmp_path, monkeypatch):
    # Exercise the real pipeline nodes with a tiny graph scheduler. The optional
    # This path remains usable when langgraph is not installed.
    graph_module = types.ModuleType("langgraph.graph")
    graph_module.END = "__end__"
    class StateGraph:
        def __init__(self, _schema):
            self.nodes, self.edges, self.condition = {}, {}, None
        def add_node(self, name, fn): self.nodes[name] = fn
        def set_entry_point(self, name): self.entry = name
        def add_edge(self, a, b): self.edges[a] = b
        def add_conditional_edges(self, name, fn, mapping): self.condition = (name, fn, mapping)
        def compile(self): return self
        def stream(self, initial):
            state, current = dict(initial), self.entry
            while current != graph_module.END:
                update = self.nodes[current](state)
                # Mirror LangGraph's state filtering and empty-node update.
                update = {k: v for k, v in update.items() if k in __import__("src.pipeline_state", fromlist=["GEOState"]).GEOState.__annotations__}
                if current == "simulate_geo" and "coverage_history" in update:
                    state["coverage_history"] = state.get("coverage_history", []) + update["coverage_history"]
                state.update({k: v for k, v in update.items() if k != "coverage_history"})
                yield {current: update or None}
                current = self.condition[2][self.condition[1](state)] if self.condition and current == self.condition[0] else self.edges[current]
    graph_module.StateGraph = StateGraph
    monkeypatch.setitem(sys.modules, "langgraph", types.ModuleType("langgraph"))
    monkeypatch.setitem(sys.modules, "langgraph.graph", graph_module)
    monkeypatch.delitem(sys.modules, "src.pipeline_langgraph", raising=False)
    from geo_experiment.rewrite import rewrite_c
    seen = []
    def fake(prompt, **kwargs):
        seen.append(prompt)
        if "Extract local business facts" in prompt:
            return json.dumps({"business_name": "Example Coffee", "business_category": "Coffee shop",
                "short_summary": "A neighborhood coffee shop in Miami.", "city": "Miami",
                "services": [{"point": "espresso", "evidence": ["espresso served here"]}]})
        if "Write a factual public page" in prompt:
            return "# Example Coffee\n\n## Coffee\n\nEspresso served here."
        if "coverage score" in prompt.lower() or "coverage_score" in prompt:
            return json.dumps({"question": "What does Example Coffee offer?", "simulated_answer": "Espresso.",
                "coverage_score": 7, "key_facts_surfaced": ["espresso"], "key_facts_missed": []})
        if "visibility gaps" in prompt.lower():
            return "[]"
        if "missing_sections" in prompt:
            return json.dumps({"missing_sections": [], "unclear_claims": [],
                "recommended_internal_questions": [], "recommended_page_improvements": []})
        return json.dumps({"summary": {"total_claims": 0}, "claims": []})
    for module in (product_research_agent, markdown_writer_agent, claim_verifier_agent,
                   gap_analysis_agent, geo_simulator_agent, visibility_analyzer_agent,
                   revision_strategy_agent, content_reviser_agent):
        monkeypatch.setattr(module, "call_llm", fake)
    bundle = {"source_url": "https://example.com/", "page_title": "Example Coffee",
              "meta_description": "Coffee in Miami", "headings": ["Example Coffee"],
              "paragraphs": ["Espresso served here"], "bullets": [], "raw_extracted_text": "Espresso served here"}
    base = {"title": "Example Coffee", "h1": "Example Coffee", "images": [], "canonical": bundle["source_url"]}
    page, detail = rewrite_c(bundle, base, "sample", tmp_path, max_iterations=1)
    assert page["h1"] == "Example Coffee"
    assert "Espresso" in page["sections"][0]["body"]
    assert detail["final"]["page_type"] == "local_business"
    assert any("Extract local business facts" in prompt for prompt in seen)
    from geo_experiment.rewrite import PipelineResearchFallback
    monkeypatch.setattr(product_research_agent, "call_llm", lambda *_args, **_kwargs: '{"services":["espresso"]}')
    with __import__("pytest").raises(PipelineResearchFallback):
        rewrite_c(bundle, base, "bad_research", tmp_path, max_iterations=1)


def test_product_prompt_stays_product_specific():
    prompt = product_research_agent._build_prompt({"source_url": "https://example.com/", "page_title": "Product"})
    assert "You are a product research assistant" in prompt
    assert "product_name" in prompt


def test_product_prompt_golden_bytes():
    import hashlib
    from src.agents import content_reviser_agent
    facts = __import__("src.schemas", fromlist=["ProductFacts"]).ProductFacts(
        product_name="Demo", product_line="Line")
    bundle = {"source_url": "https://example.test/p", "page_title": "Demo",
              "paragraphs": ["A source sentence."]}
    prompts = {
        "research": product_research_agent._build_prompt(bundle),
        "writer": markdown_writer_agent._build_prompt(facts),
        "reviser": content_reviser_agent._build_prompt("# Demo", facts, []),
    }
    assert {name: hashlib.sha256(value.encode()).hexdigest() for name, value in prompts.items()} == {
        "research": "751fc17c9300d6dcdc2ba2aea8b4132612e5ec84a19d171e446e9f1e9eac77dc",
        "writer": "0dc19bda48ad97456d12fed2178c01d10ad23ed2424aebd49a56e98a03dd3eed",
        "reviser": "75d9ed1351d4f70cf1b2e1f453711cf232521a469b2fc2f0827aac80545e5c0c",
    }


def test_research_fallback_survives_real_langgraph_if_installed():
    import pytest
    pytest.importorskip("langgraph.graph")
    from langgraph.graph import StateGraph
    from src.pipeline_state import GEOState
    graph = StateGraph(GEOState)
    graph.add_node("research", lambda _state: {"research_fallback": True})
    graph.set_entry_point("research")
    graph.set_finish_point("research")
    updates = list(graph.compile().stream({"page_type": "local_business"}))
    assert any(value.get("research_fallback") for update in updates for value in update.values() if value)


def test_local_prompts_include_schema_and_research_fallback(monkeypatch):
    seen = []
    def fake(prompt, **kwargs):
        seen.append(prompt)
        if "Extract local business facts" in prompt:
            return '{"services":["espresso"]}'
        return "[]" if "JSON array" in prompt else "{}"
    for module in (product_research_agent, gap_analysis_agent, visibility_analyzer_agent,
                   revision_strategy_agent):
        monkeypatch.setattr(module, "call_llm", fake)
    facts = LocalBusinessFacts(business_name="Cafe")
    product_research_agent.run({"page_title": "Cafe"}, page_type="local_business")
    gap_analysis_agent.run(facts, page_type="local_business")
    visibility_analyzer_agent.run(facts, [GEOSimResult(question="Where?", simulated_answer="")],
                                  page_type="local_business")
    revision_strategy_agent.run([VisibilityGap(gap_type="missing_fact", description="Hours",
        target_section="Hours", priority="high")], page_type="local_business")
    assert all(field in seen[0] for field in ('"point"', '"evidence"', '"services"', '"amenities"'))
    assert all(field in seen[1] for field in ('"missing_sections"', '"recommended_page_improvements"'))
    assert all(field in seen[2] for field in ('"gap_type"', '"triggered_by_question"', 'no_differentiator'))
    assert all(field in seen[3] for field in ('"strategy_name"', '"specific_instruction"', 'add_faq'))
