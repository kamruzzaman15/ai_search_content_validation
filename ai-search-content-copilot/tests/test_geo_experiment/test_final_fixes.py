from __future__ import annotations
import json
from geo_experiment import analysis, claims, models, cli, report, llm
from geo_experiment.hashing import canon_sha
from geo_experiment.store import JsonlStore, atomic_write_json
from geo_experiment.snapshot import source_passages
from geo_experiment.jsonld import local_entity
from geo_experiment.budget import RequestBudget
import pytest


def test_retry_counter_restarts_after_success(tmp_path):
    store = JsonlStore(tmp_path / "rows.jsonl")
    for _ in range(2):
        store.append({"key": "k", "status": "error"})
    assert store.append({"key": "k", "status": "ok"})["attempts"] == 3
    row = store.append({"key": "k", "status": "error"})
    assert row["attempts"] == 1 and row["status"] == "error"


def test_jsonld_block_occurs_once_despite_key_order(tmp_path):
    block = {"name": "Cafe", "@type": "LocalBusiness", "telephone": "555-1234"}
    html = '<script type="application/ld+json">' + json.dumps(block) + "</script>"
    snapshot = {"json_ld": {"telephone": "555-1234", "name": "Cafe", "@type": "LocalBusiness"}}
    passages = source_passages(html, snapshot)
    assert sum('"@type": "LocalBusiness"' in p["text"] for p in passages) == 1


@pytest.mark.parametrize("wrapper", ("graph", "list"))
def test_nested_business_jsonld_occurs_once(wrapper):
    entity = {"@type": "LocalBusiness", "name": "Cafe"}
    block = {"@context": "https://schema.org", "@graph": [entity, {"@type": "WebPage"}]} if wrapper == "graph" else [entity]
    html = '<script type="application/ld+json">' + json.dumps(block) + "</script>"
    passages = source_passages(html, {"json_ld": local_entity(html)}, max_words=1000)
    assert len([p for p in passages if '"@type": "LocalBusiness"' in p["text"]]) == 1
    assert sum('"name": "Cafe"' in p["text"] for p in passages) == 1


def test_analysis_recomputes_metrics_without_judging(tmp_path, monkeypatch):
    page = {"title": "Cafe", "h1": "Cafe", "sections": [], "business": {}}
    manifest = {"pages": [{"page_id": "p", "sector": "coffee", "queries": []}]}
    atomic_write_json(tmp_path / "versions" / "p" / "B.json", {"status": "ok", "page": page})
    key = "p:B:" + canon_sha(page)
    facts = [{"claim_id": f"c{i}", "text": f"Fact {i}", "type": "service"} for i in range(3)]
    JsonlStore(tmp_path / "claims_extracted.jsonl").append({"key": key, "status": "ok",
        "claims": facts, "claims_sha": canon_sha(facts)})
    verdicts = {"c0": {"verdict": "unsupported"}, "c1": {"verdict": "unresolved"},
                "c2": {"verdict": "supported"}}
    jkey = claims.judge_cache_key(key, canon_sha(facts))
    for name in ("qwen", "claude"):
        JsonlStore(tmp_path / f"claims_judged_{name}.jsonl").append({"key": jkey,
            "status": "ok", "judgements": verdicts})
        JsonlStore(tmp_path / f"claims_judged_{name}.jsonl").append({
            "key": key + ":" + canon_sha(facts), "status": "ok",
            "judgements": {cid: {"verdict": "supported"} for cid in verdicts}})
    def forbidden(*_args, **_kwargs):
        raise AssertionError("analysis must not call a model")
    for module, names in ((claims, ("judge_claims", "extract_claims")),
                          (llm, ("ollama_send", "claude_send", "make_claude"))):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)
    monkeypatch.setattr(claims.config, "MAX_INCOMPLETE_SHARE", .2)
    first = analysis.analyse(tmp_path, manifest, bootstrap_reps=10)[0]["claims_final"][0]
    monkeypatch.setattr(claims.config, "MAX_INCOMPLETE_SHARE", .5)
    second = analysis.analyse(tmp_path, manifest, bootstrap_reps=10)[0]["claims_final"][0]
    monkeypatch.setattr(claims, "deterministic_flags", lambda *_args: ["hard_fact_new"])
    third = analysis.analyse(tmp_path, manifest, bootstrap_reps=10)[0]["claims_final"][0]
    assert first["claims_n_rejected"] is None
    assert second["claims_n_rejected"] == 1
    assert third["n_supported_flagged"] == 1
    assert third["claims_n_uncertain"] == second["claims_n_uncertain"] + 1
    assert not (tmp_path / "llm_calls").exists()


def test_cached_claim_verdicts_do_not_start_claude_session(tmp_path, monkeypatch):
    page = {"title": "Cafe", "h1": "Cafe", "sections": [], "business": {}}
    atomic_write_json(tmp_path / "manifest.json", {"pages": [
        {"page_id": "p", "sector": "coffee", "queries": []}]})
    atomic_write_json(tmp_path / "versions" / "p" / "B.json", {"status": "ok", "page": page})
    xkey = "p:B:" + canon_sha(page)
    extracted = [{"claim_id": "c", "text": "Coffee", "type": "service"}]
    jkey = claims.judge_cache_key(xkey, canon_sha(extracted))
    JsonlStore(tmp_path / "claims_extracted.jsonl").append({"key": xkey,
        "status": "ok", "claims": extracted, "claims_sha": canon_sha(extracted)})
    for name in ("qwen", "claude"):
        JsonlStore(tmp_path / f"claims_judged_{name}.jsonl").append({"key": jkey,
            "status": "ok", "judgements": {"c": {"verdict": "supported"}}})
    monkeypatch.setattr(llm, "make_claude", lambda *_args: (_ for _ in ()).throw(
        AssertionError("Claude must not start for cached verdicts")))
    args = cli.parser().parse_args(["evaluate", "--manifest", str(tmp_path / "manifest.json"),
        "--models", "claude", "--tasks", "claims"])
    assert cli.do_evaluate(args)["processed_calls"] == 0
    assert not (tmp_path / "claims_final.jsonl").exists()


def test_report_warns_only_for_rewrites_and_counts_all(tmp_path, monkeypatch):
    rows = [
        {"version": version, "status": "ok", "hard_fact_warnings": [
            {"claim_id": f"{version}:{i}", "text": "new fact", "category": "rejected"}
            for i in range(count)]}
        for version, count in (("A", 2), ("B", 21), ("C", 1))]
    data = {name: [] for name in ("rankings", "contexts", "answers_qwen", "answers_claude",
                                  "calibration", "claims_judged_qwen", "claims_judged_claude")}
    data["claims_final"] = rows
    monkeypatch.setattr(report, "analyse", lambda *_args, **_kwargs: (data, [], []))
    text = report.render_report(tmp_path, {"pages": []}).read_text()
    assert "B: 21; C: 1" in text
    assert "- B · B:0:" in text and "- C · C:0:" in text
    assert "Full warning list: `results/claims_final.csv` (version A rows are the original-page control)" in text
    assert "- A ·" not in text


def test_report_rejected_examples_exclude_original(tmp_path, monkeypatch):
    data = {name: [] for name in ("rankings", "contexts", "answers_qwen", "answers_claude",
                                  "calibration", "claims_judged_qwen", "claims_judged_claude")}
    data["claims_final"] = [{"version": v, "status": "ok", "claims": [
        {"claim_id": f"{v}:1", "text": "unsupported", "category": "rejected"}]}
        for v in ("A", "B", "C")]
    monkeypatch.setattr(report, "analyse", lambda *_args, **_kwargs: (data, [], []))
    text = report.render_report(tmp_path, {"pages": []}).read_text()
    assert "examples in rewrites: 2 claims" in text
    assert "- B · B:1:" in text and "- C · C:1:" in text
    assert "- A · A:1:" not in text


def test_adversarial_evidence_cannot_establish_absence(monkeypatch):
    monkeypatch.setattr(claims.config, "QWEN_NUM_CTX", 6000)
    calls = []
    def judge(*_args, **_kwargs):
        calls.append(1)
        return '{"verdicts": [{"claim_id": "c", "verdict": "not_in_window"}]}'
    evidence = "0123456789" * 700
    budget = RequestBudget(context_limit=6000)
    claim = {"claim_id": "c", "text": "Open late", "type": "hours"}
    passage = {"id": "p", "text": evidence}
    messages = [claims.JUDGE_SYSTEM, {"role": "user", "content": json.dumps(
        {"claims": [claim], "passages": [passage]}, ensure_ascii=False)}]
    old_estimate = 256 + budget.tokens(messages) + 1120
    assert old_estimate <= budget.limit
    assert budget.tokens(evidence) < len(evidence.encode("utf-8"))
    with pytest.raises(claims.ContextOverflow):
        budget.check(messages, reserve=1120, evidence=[passage])
    rows, _ = claims.judge_claims([claim], [passage], judge, "qwen")
    assert rows["c"]["verdict"] == "unresolved"
    assert rows["c"]["coverage"] == 0
    assert calls == []


@pytest.mark.parametrize("phase", ("unload", "ps"))
def test_unload_exceptions_require_confirmation(tmp_path, monkeypatch, phase):
    class API:
        def version(self): return "1"
        def list_tags(self): return {"gemma4:31b"}
        def unload(self, _tag): pass
    api = API()
    if phase == "unload":
        monkeypatch.setattr(api, "unload", lambda _tag: (_ for _ in ()).throw(RuntimeError("unload failed")))
    else:
        monkeypatch.setattr(models, "loaded_models", lambda _api: (_ for _ in ()).throw(RuntimeError("ps failed")))
    with pytest.raises(models.UnloadNotConfirmed):
        with models.model_session("gemma4:31b", api=api, output_dir=tmp_path):
            (tmp_path / "completed").write_text("done")
    assert (tmp_path / "completed").read_text() == "done"


@pytest.mark.parametrize("phase", ("unload", "ps"))
def test_run_all_exits_five_after_unload_exception(tmp_path, monkeypatch, phase):
    class API:
        def version(self): return "1"
        def list_tags(self): return {"gemma4:31b"}
        def unload(self, _tag):
            if phase == "unload":
                raise RuntimeError("unload failed")
    if phase == "ps":
        monkeypatch.setattr(models, "loaded_models", lambda _api: (_ for _ in ()).throw(RuntimeError("ps failed")))
    visited = []
    monkeypatch.setattr(cli, "do_competitors", lambda _args: {"pending": False})
    def rewrite(_args):
        with models.model_session("gemma4:31b", api=API(), output_dir=tmp_path):
            (tmp_path / "completed").write_text("done")
    monkeypatch.setattr(cli, "do_rewrite", rewrite)
    monkeypatch.setattr(cli, "do_render", lambda _args: visited.append("render"))
    assert cli.main(["run-all", "--yes"]) == 5
    assert (tmp_path / "completed").read_text() == "done"
    assert visited == []


@pytest.mark.parametrize("phase", ("ps_error", "ps_bad_json", "unload"))
def test_run_all_exits_five_when_residency_gate_cannot_confirm(tmp_path, monkeypatch, phase):
    class Response:
        def raise_for_status(self): pass
        def json(self):
            if phase == "ps_bad_json":
                raise ValueError("invalid /api/ps JSON")
            return {"models": [{"name": "gemma4:31b"}]}

    class Session:
        def get(self, *_args, **_kwargs):
            if phase == "ps_error":
                raise RuntimeError("/api/ps unavailable")
            return Response()

    class API:
        base_url = "http://localhost:11434"
        timeout = 1
        session = Session()
        def unload(self, _tag):
            raise RuntimeError("unload failed")

    monkeypatch.setattr(models, "part1_lock_live", lambda: False)
    monkeypatch.setattr(models, "query_gpus", lambda: [])
    def competitors(_args):
        (tmp_path / "completed").write_text("done")
        return {"pending": False}
    monkeypatch.setattr(cli, "do_competitors", competitors)
    monkeypatch.setattr(cli, "do_rewrite", lambda _args: models.residency_gate(
        "rewrite", api=API(), output_dir=tmp_path))
    reached = []
    monkeypatch.setattr(cli, "do_render", lambda _args: reached.append("render"))
    assert cli.main(["run-all", "--yes"]) == 5
    assert (tmp_path / "completed").read_text() == "done"
    assert reached == []
