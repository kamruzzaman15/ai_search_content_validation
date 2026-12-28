from __future__ import annotations
import json
import re
import shutil
import subprocess
from bs4 import BeautifulSoup
from geo_experiment.jsonld import local_entity


def optional_lighthouse(html_path):
    """Run an installed Lighthouse CLI on a rendered file when Node supports it."""
    if not shutil.which("lighthouse"):
        return {"status": "skipped", "reason": "Lighthouse CLI unavailable"}
    try:
        version = subprocess.run(["node", "--version"], capture_output=True, text=True,
                                 check=True, timeout=5).stdout.strip()
        if int(version.lstrip("v").split(".", 1)[0]) < 18:
            return {"status": "skipped", "reason": f"Node {version} is below 18"}
        command = ["lighthouse", html_path.resolve().as_uri(), "--only-categories=seo",
                   "--output=json", "--output-path=stdout", "--quiet",
                   "--chrome-flags=--headless --no-sandbox --allow-file-access-from-files"]
        run = subprocess.run(command, capture_output=True, text=True, timeout=120)
        if run.returncode:
            return {"status": "skipped", "reason": f"CLI exit {run.returncode}: {run.stderr.strip()[:200]}"}
        score = json.loads(run.stdout)["categories"]["seo"]["score"]
        return {"status": "ok", "seo_score": round(100 * float(score), 2)}
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        return {"status": "skipped", "reason": f"Lighthouse failed: {type(exc).__name__}: {exc}"}


def audit(html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    desc = soup.find("meta", attrs={"name": re.compile("^description$", re.I)})
    description = desc.get("content", "") if desc else ""
    headings = [int(tag.name[1]) for tag in soup.find_all(re.compile("^h[1-6]$"))]
    links = soup.find_all("a", href=True)
    images = soup.find_all("img")
    local = local_entity(soup)
    checks = {
        "title_present": bool(title), "title_length": 15 <= len(title) <= 70,
        "meta_present": bool(description), "meta_length": 50 <= len(description) <= 170,
        "one_h1": headings.count(1) == 1,
        "heading_hierarchy": bool(headings) and all(b <= a + 1 for a, b in zip(headings, headings[1:])),
        "descriptive_links": all(x.get_text(" ", strip=True).lower() not in ("", "click here", "read more", "here") for x in links),
        "image_alt": all(bool(x.get("alt", "").strip()) for x in images),
        "localbusiness_jsonld": bool(local.get("name") and local.get("@context")),
        "localbusiness_recommended": bool(local.get("address") and (local.get("telephone") or local.get("url"))),
        "canonical": bool(soup.find("link", rel="canonical", href=True)),
        "viewport": bool(soup.find("meta", attrs={"name": "viewport"})),
    }
    content_keys = [k for k in checks if k not in ("canonical", "viewport")]
    return {"status": "ok", "checks": checks,
            "seo_score_all": round(100 * sum(checks.values()) / len(checks), 2),
            "seo_score_content": round(100 * sum(checks[k] for k in content_keys) / len(content_keys), 2)}
