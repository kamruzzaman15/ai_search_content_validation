from __future__ import annotations
import html
import json
import re
from urllib.parse import urlparse
from geo_experiment.jsonld import is_local_type


def _inline_markdown(value):
    escaped = html.escape(value)
    def link(match):
        label, url = html.unescape(match.group(1)), html.unescape(match.group(2))
        if urlparse(url).scheme not in ("http", "https", "mailto", "tel") and not url.startswith("/"):
            return html.escape(match.group(0))
        return f'<a href="{html.escape(url, quote=True)}">{html.escape(label)}</a>'
    escaped = re.sub(r"\[([^\]]+)\]\(([^\s)]+)\)", link, escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", escaped)
    return escaped


def _render_body(body):
    parts, list_kind = [], None
    def close_list():
        nonlocal list_kind
        if list_kind:
            parts.append(f"</{list_kind}>")
            list_kind = None
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            close_list()
            continue
        match = re.match(r"^(?:[-*]\s+|\d+\.\s+)(.*)$", line)
        if match:
            kind = "ol" if re.match(r"^\d+\.", line) else "ul"
            if list_kind != kind:
                close_list()
                parts.append(f"<{kind}>")
                list_kind = kind
            parts.append(f"<li>{_inline_markdown(match.group(1))}</li>")
        else:
            close_list()
            if re.match(r"^\|.*\|$", line):
                cells = [c.strip() for c in line.strip("|").split("|")]
                if all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells):
                    continue
                parts.append("<table><tr>" + "".join(f"<td>{_inline_markdown(c)}</td>" for c in cells) + "</tr></table>")
            else:
                parts.append(f"<p>{_inline_markdown(line)}</p>")
    close_list()
    return "".join(parts)


def build_jsonld(business: dict, original=None) -> dict:
    result = dict(original or {}) if is_local_type((original or {}).get("@type")) else {}
    for key in ("name", "description", "address", "telephone", "email", "openingHours", "url", "image"):
        value = business.get(key)
        if value:
            result[key] = value
    if result:
        result["@context"] = "https://schema.org"
        result["@type"] = result.get("@type") or "LocalBusiness"
    return result


def render_page(page: dict) -> str:
    esc = html.escape
    title = esc(page.get("title", ""))
    description = esc(page.get("meta_description", ""))
    canonical = esc(page.get("canonical", ""), quote=True)
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             '<meta name="robots" content="index,follow">', f'<title>{title}</title>',
             f'<meta name="description" content="{description}">', f'<link rel="canonical" href="{canonical}">']
    # A has an empty business dict when no local entity was present; B and C
    # receive their entity through this same builder.
    business = page.get("business") or {}
    ld = build_jsonld(business, business)
    if ld:
        parts.append('<script type="application/ld+json">' + json.dumps(ld, ensure_ascii=False).replace("<", "\\u003c") + '</script>')
    parts.append('</head><body><main><h1>' + esc(page.get("h1", "")) + '</h1>')
    for section in page.get("sections", []):
        if section.get("heading"):
            parts.append('<section><h2>' + esc(section["heading"]) + '</h2>')
        else:
            parts.append('<section>')
        parts.append(_render_body(section.get("body", "")))
        parts.append('</section>')
    for image in page.get("images", []):
        parts.append(f'<img src="{esc(image["src"], quote=True)}" alt="{esc(image.get("alt", ""), quote=True)}">')
    return "".join(parts) + '</main></body></html>'
