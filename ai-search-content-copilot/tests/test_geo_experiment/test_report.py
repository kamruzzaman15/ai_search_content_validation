from __future__ import annotations
from geo_experiment.store import JsonlStore
from geo_experiment.report import render_report


def test_report_with_missing_stages(tmp_path):
    manifest = {"seed": 1, "pages": [{"page_id": "p", "sector": "coffee", "queries": [{"key": "r:q", "query": "coffee", "wording_type": "best"}]}]}
    seo = JsonlStore(tmp_path / "seo.jsonl")
    for version, score in (("A", 40), ("B", 50), ("C", 60)):
        seo.append({"key": version, "status": "ok", "page_id": "p", "version": version,
                    "seo_score_content": score, "seo_score_all": score})
    path = render_report(tmp_path, manifest, bootstrap_reps=50)
    text = path.read_text()
    assert "seo_score_content" in text
    assert "simulation" in text
    assert (tmp_path / "results" / "pairs_pages.csv").exists()
    assert (tmp_path / "results" / "paired_triple_intersection.csv").exists()
