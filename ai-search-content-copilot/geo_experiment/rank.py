from __future__ import annotations
import math
import re
from geo_experiment.hashing import canon_sha

ACTIVE_ENCODERS = set()


def rank_config_sha(ranker, dense_model=None, cross_model=None, device=None):
    """Score identity depends on the scorer, not where it ran."""
    if ranker == "bm25":
        return canon_sha(["bm25", "v1"])
    if ranker == "dense":
        return canon_sha(["dense", dense_model, "v1"])
    if ranker == "cross":
        return canon_sha(["cross", cross_model, "v1"])
    raise ValueError(f"unknown ranker: {ranker}")


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def chunks(text, size=256, overlap=64):
    words = text.split()
    if not words:
        return [""]
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size - overlap)]


def bm25_scores(query, documents):
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        BM25Okapi = None
    if BM25Okapi is not None:
        tokens = [tokenize(d) or [""] for d in documents]
        return list(map(float, BM25Okapi(tokens).get_scores(tokenize(query))))
    from collections import Counter
    corpus = [tokenize(d) for d in documents]
    n = len(corpus)
    if not n:
        return []
    average = sum(map(len, corpus)) / n or 1
    counts = [Counter(words) for words in corpus]
    df = Counter(word for row in counts for word in row)
    scores = []
    for row, words in zip(counts, corpus):
        score = 0.
        for term in set(tokenize(query)):
            freq = row[term]
            if not freq:
                continue
            idf = math.log(1 + (n - df[term] + .5) / (df[term] + .5))
            score += idf * freq * 2.5 / (freq + 1.5 * (.25 + .75 * len(words) / average))
        scores.append(score)
    return scores


def dense_scores(query, documents, model=None, device="auto"):
    if model is None:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("BAAI/bge-base-en-v1.5", device=None if device == "auto" else device)
    import numpy as np
    q = model.encode([query], normalize_embeddings=True)[0]
    result = []
    for doc in documents:
        emb = model.encode(chunks(doc), normalize_embeddings=True)
        result.append(float(max(np.dot(emb, q))))
    return result


def cross_scores(query, documents, model=None, device="auto"):
    if model is None:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder("BAAI/bge-reranker-base", device=None if device == "auto" else device, max_length=512)
    return [float(max(model.predict([(query, part) for part in chunks(doc)]))) for doc in documents]


def order(docs, scores):
    indexed = list(zip(docs, scores))
    return [d for d, _ in sorted(indexed, key=lambda x: (-round(float(x[1]), 6),
        x[0].get("id") == "TARGET", x[0].get("organic_rank") or 10**6,
        x[0].get("aio_ref_index") or 10**6, x[0].get("url_norm", "")))]


def target_metrics(ordered):
    rank = next((i for i, doc in enumerate(ordered, 1) if doc["id"] == "TARGET"), None)
    return {"rank": rank, "rr": 1 / rank if rank else 0, "top3": int(rank is not None and rank <= 3),
            "top5": int(rank is not None and rank <= 5)}


def calibration(docs, scores):
    from scipy.stats import spearmanr, kendalltau
    rows = [(d["organic_rank"], s) for d, s in zip(docs, scores) if d.get("organic_rank") is not None]
    if len(rows) < 3:
        return {"n": len(rows), "spearman": None, "kendall": None, "quality": "could not be established"}
    ranks, values = zip(*rows)
    sp = spearmanr(ranks, [-x for x in values]).statistic
    kt = kendalltau(ranks, [-x for x in values]).statistic
    sp = float(sp) if math.isfinite(sp) else None
    kt = float(kt) if math.isfinite(kt) else None
    return {"n": len(rows), "spearman": sp, "kendall": kt,
            "quality": "poor" if sp is None or sp < .3 else "moderate" if sp < .6 else "good"}
