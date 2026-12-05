from __future__ import annotations
import json
from argparse import Namespace
from geo_experiment.llm import LLMCallStore, OutputTruncated
from geo_experiment.select import select
from geo_experiment.store import atomic_write_json, JsonlStore
from geo_experiment.cli import do_rank, _ranked_docs
from geo_experiment.render import render_page
from geo_experiment.stats import page_difference
from geo_experiment.budget import ContextOverflow


def test_llm_repeat_keys_and_resume(tmp_path):
    calls = []
    def send(model, messages, options, schema):
        calls.append((model, messages))
        return "answer [1]", {"done_reason": "stop", "prompt_eval_count": 50, "eval_count": 20}
    store = LLMCallStore(tmp_path / "calls.jsonl")
    messages = [{"role": "user", "content": "question"}]
    options = {"num_ctx": 16384, "num_predict": 100, "temperature": 0}
    keys = []
    for repeat in range(3):
        row = store.call("claude-opus-5-5", messages, options, None, "answer_v1", f"answer:r{repeat}", send)
        keys.append(row["key"])
    assert len(set(keys)) == len(calls) == 3
    resumed = LLMCallStore(tmp_path / "calls.jsonl")
    for repeat in range(3):
        resumed.call("claude-opus-5-5", messages, options, None, "answer_v1", f"answer:r{repeat}", send)
    assert len(calls) == 3
    assert resumed.call("claude-opus-5-5", messages, options, None, "answer_v1", "answer:r0", send)["key"] == keys[0]
    with __import__("pytest").raises(ContextOverflow):
        resumed.call("qwen", [{"role": "user", "content": "x" * 100000}], options, None, "huge", "s0", send)
    assert len(calls) == 3


def test_truncated_call_stops_after_two_attempts(tmp_path):
    calls = []
    def send(*_args):
        calls.append(1)
        return "partial", {"done_reason": "length"}
    store = LLMCallStore(tmp_path / "calls.jsonl")
    args = ("qwen", [{"role": "user", "content": "hello"}],
            {"num_ctx": 16384, "num_predict": 100}, None, "answer_v1", "answer:r0", send)
    for _ in range(3):
        with __import__("pytest").raises(OutputTruncated):
            store.call(*args)
    assert len(calls) == 2


def test_run_all_stops_on_pending_stage(monkeypatch):
    from geo_experiment import cli
    seen = []
    def competitors(_args):
        seen.append("competitors")
        return {"pending": True}
    def later(_args):
        seen.append("later")
        return {}
    monkeypatch.setattr(cli, "do_competitors", competitors)
    monkeypatch.setattr(cli, "do_rewrite", later)
    result = cli.do_run_all(object())
    assert result["pending"] is True and seen == ["competitors"]


def test_select_snapshot_resume(tmp_path, monkeypatch):
    from geo_experiment import part1
    q = {"run": "run1", "query_id": "q1", "key": "run1:q1", "query": "coffee in Miami", "sector": "coffee",
         "query_type": "local", "wording_type": "best", "pair_id": "", "city": "Miami", "cited": False}
    candidates = [{"root_domain": "example.com", "sector": "coffee", "name": "Example Coffee",
                   "urls": [{"url": "https://example.com/", "surface": "organic", "query_key": "run1:q1", "organic_rank": 1}],
                   "queries": [q]}]
    monkeypatch.setattr(part1, "freeze", lambda runs=None: (candidates, {"run1:q1": []}, {("run1", "q1"): q}))
    seen = []
    html = '<html><head><title>Example Coffee</title></head><body><h1>Example Coffee</h1><p>' + ('Fresh coffee and espresso are served in Miami. ' * 30) + '</p></body></html>'
    def fetch(url, cache_dir):
        seen.append(url)
        return {"status": "ok", "final_url": url, "html": html}
    first = select(tmp_path, n=1, seed=42, fetcher=fetch)
    assert first["selected"] == 1
    second = select(tmp_path, n=1, seed=42, fetcher=fetch)
    assert second["selected"] == 1 and len(seen) == 1
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "snapshots").exists()


def test_select_waits_for_earlier_retryable_candidate(tmp_path, monkeypatch):
    from geo_experiment import part1
    candidates = []
    for domain in ("a.com", "b.com"):
        candidates.append({"root_domain": domain, "sector": "coffee", "name": domain,
            "urls": [{"url": f"https://{domain}/", "surface": "organic", "query_key": "r:q", "organic_rank": 1}],
            "queries": [{"run": "r", "query_id": "q", "key": "r:q", "query": "coffee", "sector": "coffee",
                         "query_type": "local", "wording_type": "best", "pair_id": "", "city": "Miami", "cited": False}]})
    monkeypatch.setattr(part1, "freeze", lambda runs=None: (candidates, {"r:q": []}, {("r", "q"): candidates[0]["queries"][0]}))
    called = []
    def fail(url, _cache):
        called.append(url)
        return {"status": "error", "error_kind": "Timeout", "error": "timed out"}
    result = select(tmp_path, n=2, seed=1, fetcher=fail)
    assert result["selected"] == 0 and len(called) == 1


def test_rank_bm25_stage_resume(tmp_path):
    page = {"page_id": "p1", "root_domain": "target.com", "name": "Target Coffee", "sector": "coffee",
            "url": "https://target.com/", "queries": [{"key": "run:q", "query": "espresso coffee", "sector": "coffee"}]}
    atomic_write_json(tmp_path / "manifest.json", {"seed": 1, "pages": [page]})
    atomic_write_json(tmp_path / "pools_all.json", {"run:q": [{"url_norm": "https://other.com/", "url": "https://other.com/",
        "root_domain": "other.com", "title": "Other", "snippet": "tea", "organic_rank": 1, "aio_ref_index": None}]})
    JsonlStore(tmp_path / "competitors.jsonl").append({"key": "https://other.com/", "status": "ok", "doc_sha": "d1",
        "text_source": "snippet", "view": {"rank_text": "tea shop", "context_text": "tea shop", "title": "Other", "text": "tea shop"}})
    folder = tmp_path / "versions" / "p1"
    folder.mkdir(parents=True)
    html = render_page({"title": "Target Coffee", "meta_description": "Espresso coffee in town", "h1": "Target Coffee",
        "sections": [{"heading": "Espresso", "body": "We serve espresso coffee."}], "canonical": "https://target.com/"})
    (folder / "A.html").write_text(html)
    args = Namespace(manifest=str(tmp_path / "manifest.json"), pages=None, limit=None, rankers="bm25", dry_run=False,
                     dense_model="x", cross_model="x", device="cpu", allow_concurrent_ollama=False,
                     accept_fallback=False)
    assert do_rank(args)["processed"] == 1
    assert do_rank(args)["processed"] == 0
    row = next(iter(JsonlStore(tmp_path / "rankings.jsonl").latest.values()))
    assert row["rr"] == 1
    ordered, ranker = _ranked_docs(tmp_path, page, page["queries"][0], "A", "bm25")
    assert ranker == "bm25" and ordered[0]["id"] == "TARGET"
    (folder / "A.html").write_text(html.replace("espresso coffee", "tea leaves"))
    assert _ranked_docs(tmp_path, page, page["queries"][0], "A", "bm25") == (None, None)


def test_equal_model_weighting():
    expected = [("q", "qwen", i) for i in range(3)] + [("q", "claude", 0)]
    cells = {}
    for key in expected:
        cells[key] = {"A": {"status": "ok", "score": 0},
                      "C": {"status": "ok", "score": 1 if key[1] == "qwen" else 3}}
    result = page_difference(cells, "C-A", "score", expected, required_models=("qwen", "claude"))
    assert result["difference"] == 2
