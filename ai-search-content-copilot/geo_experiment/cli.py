from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
from geo_experiment import config
from geo_experiment.budget import RequestBudget, ContextOverflow
from geo_experiment.hashing import canon_sha
from geo_experiment.store import JsonlStore, atomic_write_json, read_json


def _manifest(args):
    path = Path(args.manifest or config.OUTPUT_DIR / "manifest.json")
    value = read_json(path)
    if value is None:
        raise FileNotFoundError(f"manifest missing: {path}; run select first")
    return path, value


def _pages(manifest, args):
    pages = manifest["pages"]
    if args.pages:
        wanted = set(args.pages.split(","))
        pages = [p for p in pages if p["page_id"] in wanted]
    return pages[:args.limit] if args.limit is not None else pages


def _out(args):
    return Path(args.manifest).parent if args.manifest else config.OUTPUT_DIR


def _version_path(out, page, version):
    return out / "versions" / page["page_id"] / f"{version}.json"


def _make_llm_call(out, model_name, send, model_tag):
    from geo_experiment.llm import LLMCallStore
    from geo_experiment.hashing import request_sha, call_key
    calls = LLMCallStore(out / "llm_calls" / f"{model_name}.jsonl")
    def call(messages, prompt_version, sample_id="s0", reserve=1024, seed=0):
        num_ctx = config.REWRITE_NUM_CTX if model_name == "gemma" else config.QWEN_NUM_CTX
        options = {"temperature": 0, "num_predict": reserve, "num_ctx": num_ctx}
        if model_name != "claude":
            options["seed"] = seed
        schema = {"type": "object"} if prompt_version.startswith(("rewrite_b", "claims_")) else None
        call.last_key = call_key(request_sha(model_tag, messages, options, schema, prompt_version), sample_id)
        row = calls.call(model_tag, messages, options, schema, prompt_version, sample_id, send,
                         RequestBudget(config.CLAUDE_INPUT_LIMIT if model_name == "claude" else num_ctx))
        return row["raw"]
    return call, calls


def do_select(args):
    from geo_experiment.select import select
    return select(_out(args), n=args.n, seed=args.seed, runs=args.runs, limit=args.limit,
                  dry_run=args.dry_run, include_product_pages=args.include_product_pages,
                  finalize_with_errors=args.finalize_with_errors, manifest_path=args.manifest)


def do_competitors(args):
    from geo_experiment.competitors import collect
    _, manifest = _manifest(args)
    processed = collect(_out(args), manifest, limit=args.limit, dry_run=args.dry_run,
                        refetch=args.refetch)
    pools = read_json(_out(args) / "pools_all.json", {})
    store = JsonlStore(_out(args) / "competitors.jsonl")
    keys = {doc["url_norm"] for page in _pages(manifest, args)
            for query in page["queries"] for doc in pools.get(query["key"], [])}
    return {"processed": processed, "pending": any(store.needs_work(key, args.retry_errors) or
            (store.effective(key) or {}).get("status") == "error" for key in keys)}


def do_rewrite(args):
    from geo_experiment import models
    from geo_experiment.llm import ollama_send, ModelGone, OutputTruncated
    from src.llm_client import OllamaModelGone
    from geo_experiment.page import parse_original, ORIGINAL_PARSER_VERSION
    from geo_experiment.rewrite import rewrite_b, rewrite_c, rewrite_additive
    out = _out(args)
    _, manifest = _manifest(args)
    pages = _pages(manifest, args)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    def needs_rewrite(page, variant):
        old = read_json(_version_path(out, page, variant)) or {}
        if old.get("input_sha") != page["snapshot_sha"]:
            return True
        if old.get("status") in ("ok", "failed"):
            return False
        if old.get("status") == "exhausted" and args.retry_errors != "all":
            return False
        if old.get("status") == "error" and args.retry_errors == "none":
            return False
        return True
    pending = [(p, v) for p in pages for v in variants if needs_rewrite(p, v)]
    if args.dry_run:
        return {"pending": len(pending)}
    if not pending:
        return {"pending": any((read_json(_version_path(out, p, v)) or {}).get("status") == "error"
                               for p in pages for v in variants)}
    additive = config.REWRITE_MODE == "additive"
    # Additive C uses Claude only; skip the Gemma pull when no B rewrite is pending.
    needs_gemma = not additive or any(v == "B" for _, v in pending)
    if needs_gemma:
        models.residency_gate("rewrite", using=config.GEMMA, allow_concurrent=args.allow_concurrent_ollama,
                              output_dir=out)
    call, _ = _make_llm_call(out, "gemma", ollama_send, config.GEMMA)
    claude_call = None
    if additive and "C" in variants:
        from geo_experiment.llm import claude_send, make_claude
        judge = make_claude(out)
        claude_call, _ = _make_llm_call(out, "claude", lambda model, messages, options, schema:
                                        claude_send(judge, model, messages, options, schema), config.CLAUDE)
    from contextlib import nullcontext
    with models.model_session(config.GEMMA, output_dir=out) if needs_gemma else nullcontext():
        for page in pages:
            folder = out / "snapshots" / page["page_id"]
            html = (folder / "page.html").read_text(encoding="utf-8")
            bundle = read_json(folder / "snapshot.json")
            base = parse_original(html, bundle)
            base_path = _version_path(out, page, "A")
            if (read_json(base_path) or {}).get("parser_version") != ORIGINAL_PARSER_VERSION:
                atomic_write_json(base_path, {"status": "ok", "page": base, "input_sha": page["snapshot_sha"],
                                              "parser_version": ORIGINAL_PARSER_VERSION})
            for variant in ("B", "C"):
                old = read_json(_version_path(out, page, variant)) or {}
                if variant not in variants or not needs_rewrite(page, variant):
                    continue
                try:
                    if additive:
                        result, detail = rewrite_additive(bundle, base, call if variant == "B" else claude_call)
                        (base_path.parent / f"{variant}_raw.txt").write_text(detail.pop("raw"), encoding="utf-8")
                        atomic_write_json(base_path.parent / f"{variant}_additive.json", detail)
                    elif variant == "B":
                        result, raw = rewrite_b(bundle, base, call)
                        (base_path.parent / "B_raw.txt").write_text(raw, encoding="utf-8")
                        detail = {}
                    else:
                        result, detail = rewrite_c(bundle, base, page["page_id"], out,
                                                   max_iterations=args.c_max_iterations)
                        atomic_write_json(base_path.parent / "C_pipeline.json", detail)
                    atomic_write_json(_version_path(out, page, variant),
                                      {"status": "ok", "page": result, "input_sha": page["snapshot_sha"],
                                       "attempts": old.get("attempts", 0) + 1})
                except (ModelGone, OllamaModelGone):
                    raise
                except Exception as exc:
                    if variant == "C":
                        atomic_write_json(base_path.parent / "C_pipeline.json",
                                          getattr(exc, "detail", {"status": "failed", "error_kind": type(exc).__name__,
                                                                   "error": str(exc)}))
                    terminal = isinstance(exc, (ContextOverflow, OutputTruncated, ValueError))
                    atomic_write_json(_version_path(out, page, variant),
                                      {"status": "failed" if terminal else ("exhausted" if old.get("attempts", 0) >= 2 else "error"),
                                       "error_kind": type(exc).__name__, "error": str(exc),
                                       "input_sha": page["snapshot_sha"], "attempts": old.get("attempts", 0) + 1})
    remaining = any(needs_rewrite(p, v) or
                    (read_json(_version_path(out, p, v)) or {}).get("status") == "error" for p, v in pending)
    return {"processed": len(pending), "pending": remaining}


def do_render(args):
    from geo_experiment.page import parse_original, ORIGINAL_PARSER_VERSION
    from geo_experiment.render import render_page
    from geo_experiment.seo import audit, optional_lighthouse
    out = _out(args)
    _, manifest = _manifest(args)
    store = JsonlStore(out / "seo.jsonl")
    processed = 0
    for page in _pages(manifest, args):
        for version in ("A", "B", "C"):
            path = _version_path(out, page, version)
            row = read_json(path)
            if version == "A" and (not row or row.get("parser_version") != ORIGINAL_PARSER_VERSION):
                folder = out / "snapshots" / page["page_id"]
                base = parse_original((folder / "page.html").read_text(encoding="utf-8"), read_json(folder / "snapshot.json"))
                row = {"status": "ok", "page": base, "input_sha": page["snapshot_sha"],
                       "parser_version": ORIGINAL_PARSER_VERSION}
                if not args.dry_run:
                    atomic_write_json(path, row)
            if not row or row.get("status") != "ok":
                continue
            html = render_page(row["page"])
            sha = canon_sha(html)
            key = f"{page['page_id']}:{version}:{sha}:seo_v1:{args.lighthouse}"
            if store.effective(key):
                continue
            processed += 1
            if not args.dry_run:
                html_path = path.with_suffix(".html")
                html_path.write_text(html, encoding="utf-8")
                lighthouse = ({"status": "skipped", "reason": "CLI disabled"} if args.lighthouse == "off"
                              else optional_lighthouse(html_path))
                store.append({"key": key, "page_id": page["page_id"], "version": version,
                              "html_sha": sha, "lighthouse": lighthouse, **audit(html)})
    return {"processed": processed}


def _pool_docs(out, qkey, root_domain, accept_fallback=False):
    from geo_experiment.hashing import canon_sha
    pool = read_json(out / "pools_all.json", {}).get(qkey, [])
    competitors = JsonlStore(out / "competitors.jsonl")
    docs = []
    for item in pool:
        if item["root_domain"] == root_domain:
            continue
        cached = competitors.effective(item["url_norm"])
        if not cached or cached.get("status") != "ok":
            if not accept_fallback:
                raise ValueError(f"competitor text pending for {item['url']}; run competitors or use --accept-fallback")
            text = item.get("title", "") + " " + item.get("snippet", "")
            cached = {"view": {"title": item.get("title", ""), "text": text,
                "rank_text": text, "context_text": text, "text_source": "snippet"},
                "text_source": "snippet", "doc_sha": canon_sha([text, "snippet"])}
        docs.append({**item, "id": item["url_norm"], "view": cached["view"],
                     "text_source": cached["text_source"], "doc_sha": cached["doc_sha"]})
    return docs


def do_rank(args):
    import gc
    from geo_experiment import models
    from geo_experiment.docview import doc_view
    from geo_experiment.rank import bm25_scores, dense_scores, cross_scores, order, target_metrics, calibration, rank_config_sha
    out = _out(args)
    _, manifest = _manifest(args)
    store = JsonlStore(out / "rankings.jsonl")
    calstore = JsonlStore(out / "calibration.jsonl")
    scorestore = JsonlStore(out / "competitor_scores.jsonl")
    rankers = [x.strip() for x in args.rankers.split(",")]
    work = []
    for page in _pages(manifest, args):
        for query in page["queries"]:
            docs = _pool_docs(out, query["key"], page["root_domain"], args.accept_fallback or args.dry_run)
            if not docs:
                continue
            pool_sha = canon_sha([(d["id"], d["doc_sha"], d.get("organic_rank"), d.get("aio_ref_index")) for d in docs])
            for version in ("A", "B", "C"):
                htmlpath = _version_path(out, page, version).with_suffix(".html")
                if not htmlpath.exists():
                    continue
                from geo_experiment.page import page_text
                version_data = read_json(_version_path(out, page, version)) or {}
                html = htmlpath.read_text(encoding="utf-8")
                view = doc_view(html,
                                page_text(version_data.get("page", {})))
                target = {"id": "TARGET", "page_id": page["page_id"], "query_key": query["key"],
                          "root_domain": page["root_domain"], "url_norm": page["url"], "view": view,
                          "doc_sha": canon_sha([html, view]), "text_source": view["text_source"]}
                for ranker in rankers:
                    cfg = rank_config_sha(ranker, args.dense_model, args.cross_model)
                    key = canon_sha([page["page_id"], query["key"], version, ranker, target["doc_sha"], pool_sha, cfg])
                    if not store.effective(key):
                        work.append((key, page, query, version, ranker, docs, target, pool_sha, cfg))
    if args.dry_run:
        return {"pending": len(work)}
    if any(w[4] != "bm25" for w in work):
        models.residency_gate("rank", allow_concurrent=args.allow_concurrent_ollama, output_dir=out)
    processed = 0
    for ranker in rankers:
        group = [item for item in work if item[4] == ranker]
        if not group:
            continue
        model = None
        if ranker == "dense":
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(args.dense_model, device=None if args.device == "auto" else args.device)
        elif ranker == "cross":
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(args.cross_model, device=None if args.device == "auto" else args.device, max_length=512)
        if model is not None:
            from geo_experiment.rank import ACTIVE_ENCODERS
            ACTIVE_ENCODERS.add(ranker)
        try:
            for key, page, query, version, ranker, docs, target, pool_sha, cfg in group:
                corpus = docs + [target]
                texts = [d["view"]["rank_text"] for d in corpus]
                if ranker == "bm25":
                    scores = bm25_scores(query["query"], texts)
                else:
                    scorer = dense_scores if ranker == "dense" else cross_scores
                    scores = []
                    for doc in docs:
                        skey = canon_sha([query["query"], doc["doc_sha"], cfg])
                        old = scorestore.effective(skey)
                        if old:
                            score = old["score"]
                        else:
                            score = scorer(query["query"], [doc["view"]["rank_text"]], model=model,
                                           device=args.device)[0]
                            scorestore.append({"key": skey, "status": "ok", "score": score,
                                "query_key": query["key"], "doc_sha": doc["doc_sha"], "ranker": ranker})
                        scores.append(score)
                    scores += scorer(query["query"], [target["view"]["rank_text"]], model=model,
                                     device=args.device)
                ordered = order(corpus, scores)
                row = {"key": key, "status": "ok", "page_id": page["page_id"], "query_key": query["key"],
                       "version": version, "ranker": ranker, "pool_sha": pool_sha, "rank_cfg_sha": cfg,
                       "target_doc_sha": target["doc_sha"],
                       "ordered_ids": [d["id"] for d in ordered], **target_metrics(ordered)}
                store.append(row)
                calkey = canon_sha([query["key"], pool_sha, cfg])
                if not calstore.effective(calkey):
                    calstore.append({"key": calkey, "status": "ok", "query_key": query["key"],
                                     "ranker": ranker, **calibration(docs, scores[:-1])})
                processed += 1
        finally:
            from geo_experiment.rank import ACTIVE_ENCODERS
            ACTIVE_ENCODERS.discard(ranker)
            del model
            gc.collect()
            models.release_torch_cuda()
    return {"processed": processed}


def _ranked_docs(out, page, query, version, preferred, accept_fallback=False, rank_config=None):
    from geo_experiment.rank import rank_config_sha
    from geo_experiment.docview import doc_view
    from geo_experiment.page import page_text
    docs = _pool_docs(out, query["key"], page["root_domain"], accept_fallback)
    htmlpath = _version_path(out, page, version).with_suffix(".html")
    if not htmlpath.exists():
        return None, None
    html = htmlpath.read_text(encoding="utf-8")
    view = doc_view(html,
                    page_text((read_json(_version_path(out, page, version)) or {}).get("page", {})))
    target = {"id": "TARGET", "page_id": page["page_id"], "query_key": query["key"],
              "root_domain": page["root_domain"],
              "view": view,
              "text_source": "target_fallback" if view["text_source"] == "fallback" else "html"}
    by_id = {d["id"]: d for d in docs + [target]}
    pool_sha = canon_sha([(d["id"], d["doc_sha"], d.get("organic_rank"), d.get("aio_ref_index")) for d in docs])
    target_sha = canon_sha([html, view])
    rankstore = JsonlStore(out / "rankings.jsonl")
    for ranker in (preferred, "dense", "bm25"):
        rows = [r for r in rankstore.latest.values() if r.get("status") == "ok" and
                r.get("page_id") == page["page_id"] and r.get("query_key") == query["key"] and
                r.get("version") == version and r.get("ranker") == ranker and
                r.get("pool_sha") == pool_sha and r.get("target_doc_sha") == target_sha and
                (rank_config is None or r.get("rank_cfg_sha") == rank_config_sha(
                    ranker, rank_config[0], rank_config[1])) and
                set(r.get("ordered_ids", [])) == set(by_id) and len(r.get("ordered_ids", [])) == len(by_id)]
        if rows:
            row = rows[-1]
            return [by_id[i] for i in row["ordered_ids"]], ranker
    return None, None


def do_evaluate(args):
    if getattr(args, "qwen_tokenizer", None):
        from geo_experiment.budget import use_local_tokenizer
        use_local_tokenizer(args.qwen_tokenizer)
    from geo_experiment import models
    from geo_experiment.llm import ollama_send, claude_send, make_claude, ModelGone, OutputTruncated
    from geo_experiment.geo import make_context, answer_messages, metrics
    from geo_experiment.claims import extract_claims, judge_claims, judge_cache_key
    from geo_experiment.snapshot import source_passages
    out = _out(args)
    _, manifest = _manifest(args)
    pages = _pages(manifest, args)
    model_names = [x.strip() for x in args.models.split(",")]
    tasks = [x.strip() for x in args.tasks.split(",")]
    modes = [x.strip() for x in args.modes.split(",")]
    if args.dry_run:
        from geo_experiment.claims import plan_scan, pass1_requests
        from geo_experiment.snapshot import source_passages
        n_queries = sum(len(p["queries"]) for p in pages)
        extracted_store = JsonlStore(out / "claims_extracted.jsonl")
        scan_requests = 0
        pass1_count = 0
        capped_plans = 0
        largest_estimate = 0
        for page in pages:
            folder = out / "snapshots" / page["page_id"]
            if not (folder / "page.html").exists():
                continue
            passages = source_passages((folder / "page.html").read_text(encoding="utf-8"),
                                        read_json(folder / "snapshot.json", {}))
            for version in ("B", "C"):
                version_data = read_json(_version_path(out, page, version)) or {}
                if version_data.get("status") != "ok":
                    continue
                key = f"{page['page_id']}:{version}:{canon_sha(version_data['page'])}"
                record = extracted_store.effective(key)
                if not record or record.get("status") != "ok":
                    continue
                for model in model_names:
                    budget = RequestBudget(config.CLAUDE_INPUT_LIMIT if model == "claude" else config.QWEN_NUM_CTX)
                    plan = plan_scan(record["claims"], passages, budget)
                    scan_requests += len(plan["requests"])
                    if not (len(plan["windows"]) == 1 and
                            (model == "claude" or sum(len(p["text"]) for p in passages) <= 16000)):
                        pass1_count += len(pass1_requests(record["claims"], passages, budget))
                    capped_plans += int(plan["capped"])
                    for batch, _, window in plan["requests"]:
                        largest_estimate = max(largest_estimate, budget.tokens(json.dumps([batch, window])) + 256 +
                                               1024 + 96 * len(batch))
        return {"planned_answers": n_queries * 3 * sum(args.repeats if m == "qwen" else args.claude_repeats for m in model_names) * len(modes),
                "planned_claim_pages": len(pages) * 2 * len(model_names),
                "planned_scan_requests_from_cached_claims": scan_requests,
                "planned_pass1_requests_from_cached_claims": pass1_count,
                "capped_scan_plans_warning": capped_plans,
                "largest_estimated_scan_tokens": largest_estimate}
    if "answers" in tasks and not JsonlStore(out / "rankings.jsonl").latest:
        return {"pending": True, "reason": "rankings missing; run rank first"}
    if "answers" in tasks:
        atomic_write_json(out / "evaluation_design.json", {
            "answer_models": model_names,
            "repeats": {"qwen": args.repeats, "claude": args.claude_repeats},
            "modes": modes, "geo_ranker": args.geo_ranker})
    contexts = JsonlStore(out / "contexts.jsonl")
    extracted = JsonlStore(out / "claims_extracted.jsonl")
    calls_made = 0
    pending_work = False
    missing_rankings = 0
    for model_name in model_names:
        existing_answers = JsonlStore(out / f"answers_{model_name}.jsonl")
        existing_judged = JsonlStore(out / f"claims_judged_{model_name}.jsonl")
        pending_answers = False
        if "answers" in tasks:
            for p in pages:
                for q in p["queries"]:
                    for v in ("A", "B", "C"):
                        ordered, ranker = _ranked_docs(out, p, q, v, args.geo_ranker,
                            args.accept_fallback, (getattr(args, "dense_model", "BAAI/bge-base-en-v1.5"),
                                                   getattr(args, "cross_model", "BAAI/bge-reranker-base"),
                                                   getattr(args, "device", "auto")))
                        if not ordered:
                            pending_work = True
                            missing_rankings += 1
                            continue
                        for mode in modes:
                            for r in range(args.repeats if model_name == "qwen" else args.claude_repeats):
                                key = f"{p['page_id']}:{q['key']}:{v}:{mode}:{r}:{model_name}"
                                old = existing_answers.effective(key)
                                context = make_context(ordered, r, manifest.get("seed", config.SEED), mode,
                                    next((d for d in ordered if d["id"] == "TARGET"), None))
                                if not old or old.get("context_sha") != context["context_sha"] or \
                                   existing_answers.needs_work(key, args.retry_errors):
                                    pending_answers = True
                                if old and old.get("status") == "error":
                                    pending_work = True
        pending_claims = False
        if "claims" in tasks:
            existing_extracted = JsonlStore(out / "claims_extracted.jsonl")
            for p in pages:
                for v in (("A", "B", "C") if p in pages[:args.a_control] else ("B", "C")):
                    version_data = read_json(_version_path(out, p, v)) or {}
                    if version_data.get("status") != "ok":
                        continue
                    xkey = f"{p['page_id']}:{v}:{canon_sha(version_data['page'])}"
                    xrow = existing_extracted.effective(xkey)
                    if xrow and xrow.get("status") == "error":
                        pending_work = True
                    if xrow is None:
                        pending_work = True
                        pending_claims = pending_claims or model_name == "qwen"
                    elif model_name == "qwen" and existing_extracted.needs_work(xkey, args.retry_errors):
                        pending_claims = True
                    elif xrow.get("status") in ("ok", "incomplete") and existing_judged.needs_work(
                            judge_cache_key(xkey, xrow['claims_sha']), args.retry_errors):
                        pending_claims = True
                    if xrow and xrow.get("status") in ("ok", "incomplete"):
                        jkey = judge_cache_key(xkey, xrow['claims_sha'])
                        jrow = existing_judged.effective(jkey)
                        if jrow and jrow.get("status") == "error":
                            pending_work = True
        if not (pending_answers or pending_claims):
            continue
        if model_name == "qwen":
            models.residency_gate("evaluate", using=config.QWEN, allow_concurrent=args.allow_concurrent_ollama,
                                  output_dir=out)
            model_tag = config.QWEN
            from contextlib import ExitStack
            stack = ExitStack()
            sender = ollama_send
        elif model_name == "claude":
            model_tag = config.CLAUDE
            judge = make_claude(out)
            from contextlib import ExitStack
            stack = ExitStack()
            stack.callback(judge.close)
            sender = lambda model, messages, options, schema: claude_send(judge, model, messages, options, schema)
        else:
            raise ValueError(f"unknown answer model {model_name}")
        call, call_store = _make_llm_call(out, model_name, sender, model_tag)
        answer_store = JsonlStore(out / f"answers_{model_name}.jsonl")
        judged_store = JsonlStore(out / f"claims_judged_{model_name}.jsonl")
        with stack:
            if model_name == "qwen":
                stack.enter_context(models.model_session(model_tag, output_dir=out))
            for page in pages:
                folder = out / "snapshots" / page["page_id"]
                snapshot = read_json(folder / "snapshot.json")
                html = (folder / "page.html").read_text(encoding="utf-8")
                if "answers" in tasks:
                    for query in page["queries"]:
                        for version in ("A", "B", "C"):
                            ordered, ranker = _ranked_docs(out, page, query, version, args.geo_ranker,
                                                           args.accept_fallback,
                                                           (getattr(args, "dense_model", "BAAI/bge-base-en-v1.5"),
                                                            getattr(args, "cross_model", "BAAI/bge-reranker-base"),
                                                            getattr(args, "device", "auto")))
                            if not ordered:
                                pending_work = True
                                missing_rankings += 1
                                continue
                            for mode in modes:
                                for repeat in range(args.repeats if model_name == "qwen" else args.claude_repeats):
                                    context = make_context(ordered, repeat, manifest.get("seed", config.SEED), mode,
                                                           next((d for d in ordered if d["id"] == "TARGET"), None))
                                    ckey = canon_sha([page["page_id"], query["key"], version, mode, repeat,
                                                       ranker, context["context_sha"]])
                                    if not contexts.effective(ckey):
                                        contexts.append({"key": ckey, "status": "ok", "page_id": page["page_id"],
                                            "query_key": query["key"], "version": version, "mode": mode,
                                            "repeat": repeat, "geo_ranker": ranker, "context_sha": context["context_sha"],
                                            "retrieved": context["retrieved"], "target_slot": context["target_slot"],
                                            "n_docs": context["n_docs"], "n_snippet_docs": context["n_snippet_docs"],
                                            "ordered_ids": [d["id"] for d in context["docs"]]})
                                    akey = f"{page['page_id']}:{query['key']}:{version}:{mode}:{repeat}:{model_name}"
                                    previous = answer_store.effective(akey)
                                    if previous and previous.get("context_sha") == context["context_sha"] and \
                                       not answer_store.needs_work(akey, args.retry_errors):
                                        continue
                                    messages = answer_messages(query["query"], context)
                                    from geo_experiment.hashing import request_sha, call_key
                                    options = {"temperature": 0, "num_predict": 1024, "num_ctx": config.QWEN_NUM_CTX}
                                    if model_name != "claude":
                                        options["seed"] = repeat
                                    cached_key = call_key(request_sha(model_tag, messages, options, None, "answer_v1"),
                                                          f"answer:r{repeat}")
                                    if args.max_calls is not None and calls_made >= args.max_calls and not (
                                            (call_store.store.effective(cached_key) or {}).get("status") == "ok"):
                                        return {"processed_calls": calls_made, "pending": True}
                                    before = len(call_store.store.latest)
                                    try:
                                        raw = call(messages, "answer_v1", f"answer:r{repeat}", reserve=1024, seed=repeat)
                                        status = "ok" if raw.strip() else "empty"
                                        result = metrics(raw.strip(), context["target_slot"], context["n_docs"], page["name"])
                                        result.update({"answer": raw})
                                    except ModelGone:
                                        raise
                                    except Exception as exc:
                                        old_attempts = (previous or {}).get("attempts", 0)
                                        call_row = call_store.store.effective(getattr(call, "last_key", "")) or {}
                                        status = "failed" if isinstance(exc, ContextOverflow) or (
                                            isinstance(exc, OutputTruncated) and
                                            (old_attempts >= 1 or call_row.get("status") == "failed")) else "error"
                                        result = {"error_kind": type(exc).__name__, "error": str(exc)}
                                        if status == "error":
                                            pending_work = True
                                    calls_made += len(call_store.store.latest) - before
                                    answer_store.append({"key": akey, "status": status, "page_id": page["page_id"],
                                        "query_key": query["key"], "version": version, "mode": mode, "repeat": repeat,
                                        "answer_model": model_name, "geo_ranker": ranker,
                                        "context_sha": context["context_sha"], "call_key": getattr(call, "last_key", ""),
                                        "retrieved": context["retrieved"],
                                        "target_slot": context["target_slot"], "n_snippet_docs": context["n_snippet_docs"],
                                        **result})
                if "claims" in tasks:
                    passages = source_passages(html, snapshot)
                    for version in (("A", "B", "C") if page in pages[:args.a_control] else ("B", "C")):
                        version_row = read_json(_version_path(out, page, version))
                        if not version_row or version_row.get("status") != "ok":
                            continue
                        xkey = f"{page['page_id']}:{version}:{canon_sha(version_row['page'])}"
                        old = extracted.effective(xkey)
                        if model_name == "qwen" and extracted.needs_work(xkey, args.retry_errors):
                            try:
                                claims = extract_claims(version_row["page"], call, page["page_id"], version)
                                old = extracted.append({"key": xkey,
                                    "status": "incomplete" if claims.incomplete_sections else "ok",
                                    "claims": claims, "claims_sha": canon_sha(claims),
                                    "incomplete_sections": claims.incomplete_sections})
                            except ModelGone:
                                raise
                            except Exception as exc:
                                extracted.append({"key": xkey, "status": "error", "error_kind": type(exc).__name__, "error": str(exc)})
                                pending_work = True
                                continue
                        if not old or old.get("status") not in ("ok", "incomplete"):
                            pending_work = pending_work or old is None or old.get("status") == "error"
                            continue
                        jkey = judge_cache_key(xkey, old['claims_sha'])
                        if judged_store.needs_work(jkey, args.retry_errors):
                            try:
                                judgements, plan = judge_claims(old["claims"], passages, call, model_name)
                                JsonlStore(out / f"claims_scan_plan_{model_name}.jsonl").append({
                                    "key": jkey, "status": "ok", "n_planned": plan["n_planned"],
                                    "n_issued": len(plan["requests"]), "capped": plan["capped"],
                                    "windows": [[p["id"] for p in window] for window in plan["windows"]],
                                    "claim_batches": [[c["claim_id"] for c in batch] for batch in plan["claim_batches"]]})
                                coverage_store = JsonlStore(out / f"claims_coverage_{model_name}.jsonl")
                                for cid, verdict in judgements.items():
                                    coverage_store.append({"key": f"{jkey}:{cid}", "status": "ok",
                                        "claim_id": cid, "coverage": verdict["coverage"],
                                        "covered_passages": verdict["covered_passages"],
                                        "uncovered_reasons": verdict["uncovered_reasons"]})
                                judged_store.append({"key": jkey, "status": "ok", "judgements": judgements,
                                    "n_scan_requests": len(plan["requests"]), "scan_capped": plan["capped"]})
                            except ModelGone:
                                raise
                            except Exception as exc:
                                judged_store.append({"key": jkey, "status": "error", "error_kind": type(exc).__name__, "error": str(exc)})
                                pending_work = True
                                continue
    result = {"processed_calls": calls_made, "pending": pending_work}
    if missing_rankings:
        result["reason"] = (f"no ranking for current scorer configuration or page version "
                            f"({missing_rankings} cells); run rank with the same model names")
    return result


def do_report(args):
    from geo_experiment.report import render_report
    _, manifest = _manifest(args)
    manifest = {**manifest, "pages": _pages(manifest, args)}
    if args.dry_run:
        return {"would_write": str(_out(args) / "report.md")}
    design = read_json(_out(args) / "evaluation_design.json", {})
    saved_repeats = design.get("repeats", {})
    models = args.models or ",".join(design.get("answer_models", ("qwen", "claude")))
    path = render_report(_out(args), manifest, min_cell_coverage=args.min_cell_coverage,
        min_pairs=args.min_pairs, repeats=args.repeats if args.repeats is not None else saved_repeats.get("qwen", config.REPEATS),
        claude_repeats=args.claude_repeats if args.claude_repeats is not None else saved_repeats.get("claude", config.REPEATS),
        answer_models=tuple(x.strip() for x in models.split(",") if x.strip()),
        modes=tuple((args.modes or ",".join(design.get("modes", ("retrieved",)))).split(",")),
        geo_ranker=args.geo_ranker or design.get("geo_ranker", "cross"))
    return {"report": str(path)}


def do_status(args):
    out = _out(args)
    manifest = read_json(Path(args.manifest) if args.manifest else out / "manifest.json", {"pages": []})
    stages = ["competitors", "seo", "rankings", "contexts", "answers_qwen", "answers_claude",
              "claims_extracted", "claims_judged_qwen", "claims_judged_claude"]
    judged = [r for name in ("qwen", "claude") for r in JsonlStore(out / f"claims_judged_{name}.jsonl").latest.values()]
    unresolved = sum(v.get("verdict") == "unresolved" for row in judged for v in row.get("judgements", {}).values())
    calls = [r for name in ("qwen", "claude") for r in JsonlStore(out / "llm_calls" / f"{name}.jsonl").latest.values()]
    counters = sorted({r.get("token_counter") for r in calls if r.get("token_counter")})
    sessions = list(JsonlStore(out / "model_sessions.jsonl").latest.values())
    latest_by_tag = {}
    for event in sessions:
        if event.get("tag"):
            latest_by_tag[event["tag"]] = event
    from geo_experiment.analysis import records, current_claim_results
    counts = {stage: len(JsonlStore(out / f"{stage}.jsonl").latest) for stage in stages}
    counts["claims_final"] = len(current_claim_results(out, manifest, records(out)))
    return {"selected_pages": len(manifest["pages"]),
            "records": counts,
            "context_budget": {"counter": counters or ["bytes:2.5"], "truncated_or_overflow_calls": sum(r.get("error_kind") in ("OutputTruncated", "ContextOverflow") for r in calls),
                               "unresolved_claim_judgements": unresolved},
            "model_sessions": list(latest_by_tag.values())}


def do_run_all(args):
    results = {}
    for name, action in (("competitors", do_competitors), ("rewrite", do_rewrite),
                         ("render", do_render), ("rank", do_rank), ("evaluate", do_evaluate), ("report", do_report)):
        results[name] = action(args)
        if results[name].get("pending") is True:
            break
    return {"stages": results, "pending": any(r.get("pending") is True for r in results.values())}


def parser():
    root = argparse.ArgumentParser(prog="python -m geo_experiment")
    sub = root.add_subparsers(dest="command", required=True)
    for name in ("select", "competitors", "rewrite", "render", "rank", "evaluate", "report", "run-all", "status"):
        p = sub.add_parser(name)
        p.add_argument("--manifest")
        p.add_argument("--limit", type=int)
        p.add_argument("--pages")
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--yes", action="store_true")
        p.add_argument("--retry-errors", choices=("retryable", "none", "all"), default="retryable")
        p.add_argument("--n", type=int, default=config.N_PAGES)
        p.add_argument("--seed", type=int, default=config.SEED)
        p.add_argument("--runs", nargs="*")
        p.add_argument("--include-product-pages", action="store_true")
        p.add_argument("--finalize-with-errors", action="store_true")
        p.add_argument("--variants", default="B,C")
        p.add_argument("--c-max-iterations", type=int, default=2)
        p.add_argument("--allow-concurrent-ollama", action="store_true")
        p.add_argument("--lighthouse", choices=("auto", "off"), default="off")
        p.add_argument("--rankers", default="bm25,dense,cross")
        p.add_argument("--dense-model", default="BAAI/bge-base-en-v1.5")
        p.add_argument("--cross-model", default="BAAI/bge-reranker-base")
        p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        p.add_argument("--accept-fallback", action="store_true")
        p.add_argument("--refetch", action="store_true")
        p.add_argument("--models", default="qwen,claude")
        p.add_argument("--tasks", default="answers,claims")
        p.add_argument("--modes", default="retrieved")
        p.add_argument("--geo-ranker", default="cross")
        p.add_argument("--repeats", type=int, default=config.REPEATS)
        p.add_argument("--claude-repeats", type=int, default=config.REPEATS)
        p.add_argument("--max-calls", type=int)
        p.add_argument("--a-control", type=int, default=0)
        p.add_argument("--qwen-tokenizer")
        p.add_argument("--min-cell-coverage", type=float, default=.5)
        p.add_argument("--min-pairs", type=int, default=8)
        if name == "report":
            p.set_defaults(models=None, repeats=None, claude_repeats=None, modes=None, geo_ranker=None)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command in ("select", "rewrite", "evaluate", "run-all") and not args.dry_run and not args.yes:
            if not sys.stdin.isatty():
                raise ValueError(f"{args.command} requires confirmation; pass --yes for non-interactive use")
            detail = {"select": "fetch and freeze business pages", "rewrite": "pull/use Gemma and rewrite pages",
                      "evaluate": "use Qwen and Claude for answers and claims",
                      "run-all": "run model stages and Claude calls"}[args.command]
            if input(f"Proceed to {detail}? [y/N] ").strip().lower() not in ("y", "yes"):
                print("Cancelled.")
                return 0
        result = {"select": do_select, "competitors": do_competitors, "rewrite": do_rewrite,
                  "render": do_render, "rank": do_rank, "evaluate": do_evaluate, "report": do_report,
                  "run-all": do_run_all, "status": do_status}[args.command](args)
        print(json.dumps(result, indent=2, default=str))
        pending = result.get("pending") is True
        return 3 if pending else 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"geo_experiment: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        from geo_experiment.models import ResidencyBlocked
        from geo_experiment.llm import ModelGone
        from src.llm_client import OllamaModelGone
        print(f"geo_experiment: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 5 if isinstance(exc, (ResidencyBlocked, ModelGone, OllamaModelGone)) else 3
