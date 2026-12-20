from __future__ import annotations

import json
import re
from . import pagemap, trace
from .. import textnorm

PRIMARY_DOCS, EXTRA_DOCS = 2, 3
PRIMARY_PAGES, EXTRA_PAGES = 8, 3
NO_SEARCH = ("conclusion", "closing")
GENERIC = set("how control management manage prevent prevention treatment spray application recommended problem crop crops".split())


def read_json(text):
    try:
        return json.loads(text[text.find("{"):text.rfind("}") + 1])
    except ValueError:
        return {}


def terms(text):
    return set(textnorm.tokens(text)) - GENERIC


def match(name, text):
    words = re.findall(r"[a-z0-9]+", name.lower())
    return bool(words and re.search(r"\b" + r"[\s-]+".join(map(re.escape, words)) + r"(?:es|s)?\b", text, re.I))


def resolve_crop(lib, crop, question, proposed):
    if crop and lib.crop_chapters(crop, question):
        return crop
    if proposed and match(proposed, question) and lib.crop_chapters(proposed, question):
        from difflib import SequenceMatcher
        if not crop or SequenceMatcher(None, crop.lower(), proposed.lower()).ratio() >= .75:
            trace.put("crop_correction", [crop, proposed])
            return proposed
    return crop


def scan(lib, doc, numbers, question, subject, crop, why, gaps=""):
    numbers = sorted(set(numbers))
    if not numbers:
        return []
    book = lib.books[doc]
    texts = lib.read_pages(doc, numbers)
    query = terms(question) - set(lib.crop_words(crop))
    hints = terms(gaps) - query
    aliases = [name for name in subject if name.strip()]
    hits = []
    for p, text in texts.items():
        words = set(textnorm.tokens(text))
        exact = any(match(name, text) for name in aliases)
        overlap = len(words & query)
        if why == "supplement":
            if crop and not any(match(w, text) for w in lib.crop_words(crop)):
                continue
            if aliases and not exact:
                continue
            if not (exact or overlap) or (hints and not words & hints):
                continue
            states = lib.region_names(text[:200])
            if states and lib.state.lower() not in states:
                continue
        lab = pagemap.label(doc, p)
        score = 12 * exact + 2 * overlap + min(3, len(words & hints))
        if not score:
            continue
        hits.append((score, {"document_id": doc, "page": p, "tier": "state" if book["own"] else book["tier"],
                             "title": book["title"], "fingerprint": book["sha256"], "why": why, "printed": lab.get("printed")}))
    trace.add("searches", {"only_document": doc, "title": book["title"], "tier": book["tier"],
                           "purpose": why, "pages_read": len(texts), "matches": len(hits)})
    return hits


def select(hits, limit):
    ranked = sorted(hits, key=lambda x: -x[0])
    return sorted([r for _, r in ranked[:limit]], key=lambda r: (r["document_id"], r["page"]))


def supplements(lib, question, crop, subject, gaps, excluded):
    if not gaps:
        return []
    focus = terms(question) - set(lib.crop_words(crop))
    candidates = []
    for doc, book in lib.books.items():
        title = book["title"] or ""
        if doc in excluded or book["tier"] == "general" or NOT_ADVICE.search(title):
            continue
        if not 0 < (book["page_count"] or 0) <= 300:
            continue
        same = any(match(w, title) for w in lib.crop_words(crop))
        topic = any(match(w, title) for w in subject)
        common = len(terms(title) & focus)
        if not (same or topic or common >= 2 or (book["own"] and re.search(r"(?i)magazine|agricultural university.*monthly|progressive farming", title))):
            continue
        candidates.append((10 * topic + 5 * same + common, str(book["year"] or ""), doc))
    hits = []
    for _, _, doc in sorted(candidates, reverse=True)[:EXTRA_DOCS]:
        hits.extend(scan(lib, doc, range(1, lib.books[doc]["page_count"] + 1),
                         question, subject, crop, "supplement", " ".join(gaps)))
    return select(hits, EXTRA_PAGES)


def find(lib, question, crop, sections, budget=PRIMARY_PAGES, log=None, subject=()):
    chapters = lib.crop_chapters(crop, question)[:PRIMARY_DOCS] if crop else []
    needs = [{"section": x["section"], "need": " ".join(filter(None, (x["section"], x.get("write"), x.get("rule"))))}
             for x in sections if not x["section"].lower().startswith(NO_SEARCH)]
    needs = needs or [{"section": question, "need": question}]
    trace.put("needs", needs)
    trace.put("chapters", [[d, ps[0], ps[-1]] for d, ps in chapters])
    hits = []
    for doc, ps in chapters:
        hits.extend(scan(lib, doc, ps, question, subject, crop, "crop chapter"))
    pages = select(hits, min(budget, PRIMARY_PAGES))
    if not pages:
        pages = supplements(
            lib, question, crop, subject, [question], {d for d, _ in chapters})
    return {"needs": needs, "subject": subject, "pages": pages, "chapters": [d for d, _ in chapters]}


NOT_ADVICE = re.compile(r"(?i)\breport\b|\bminutes\b|\bstate agricultural plan|research highlight|proceedings|journal|thesis|abstracts?\b|"
                        r"newsletter|training schedule|parliament question|press information|\bPIB\b|research article")
