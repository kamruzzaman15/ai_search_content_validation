"""Local business entities in public schema.org JSON-LD blocks."""
from __future__ import annotations
import json
from bs4 import BeautifulSoup

# schema.org local-business subtypes commonly used by the sampled sectors.
LOCAL_TYPES = {"localbusiness", "foodestablishment", "restaurant", "cafeorcoffeeshop",
               "bakery", "store", "cosmeticsstore", "beautysupplystore", "pharmacy",
               "healthandbeautybusiness", "beautysalon", "dayspa", "hairsalon",
               "nailsalon", "barbershop", "spa", "icecreamshop", "fastfoodrestaurant"}


def is_local_type(value):
    types = value if isinstance(value, list) else [value]
    return any(str(item).rsplit("/", 1)[-1].casefold() in LOCAL_TYPES for item in types)


def local_entity(html_or_soup):
    soup = html_or_soup if isinstance(html_or_soup, BeautifulSoup) else BeautifulSoup(html_or_soup, "lxml")
    def walk(value, context=None):
        if isinstance(value, list):
            for item in value:
                found = walk(item, context)
                if found:
                    return found
        if isinstance(value, dict):
            context = value.get("@context", context)
            if is_local_type(value.get("@type")):
                entity = dict(value)
                if context and not entity.get("@context"):
                    entity["@context"] = context
                return entity
            for key in ("@graph", "mainEntity", "itemListElement"):
                found = walk(value.get(key), context)
                if found:
                    return found
        return {}
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            found = walk(json.loads(script.string or script.get_text() or ""))
        except (ValueError, TypeError):
            continue
        if found:
            return found
    return {}
