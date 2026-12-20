from __future__ import annotations

import re
from functools import lru_cache

from .products import actives

TITLE = "Major Uses of Pesticides%"
PRODUCT = re.compile(r"^[A-Za-z][A-Za-z0-9 ,.+()\-/&]*?\d[\d.]*\s*(?:%|g/l|g/L|gm/l)[^\n]*\b(?:SC|EC|WG|WP|SE|EW|SL|GR|CS|OD|ZC|DS|FS|WDG|WS|SG|DF|ME|SP|DC|DT|FC|SE|GR|G|D|L|ES|EC\))\b", re.I)
VALUE = re.compile(r"^(?:NA|N\.A\.?|Nil|-|–|\d[\d.,]*(?:\s*[–-]\s*\d[\d.,]*)?\s*(?:days?)?)$", re.I)
MEASURE = re.compile(r"\d|\b(?:ml|g|gm|kg|litre|liter|l|a\.i|formulation|seed|broadcast|whorl|application|direct|water|tree|spray|dip|drench|soil)\b|%", re.I)
HEADER = re.compile(r"(?i)^(?:crop|common name of|the pest|dosage|waiting|period|a\.i|formulation|dilution in|water|\(gm/ml\)|\(liter\)|agricultural use|approved uses)")


def ends_row(nxt: str, product: str) -> bool:
    if kind(nxt) != "text" or nxt.startswith(("&", "+", "(", ")")) or nxt.rstrip().endswith(("-", "+", "&")):
        return False
    return not set(actives(nxt)) & set(actives(product))


def kind(line: str) -> str:
    if VALUE.match(line):
        return "value"
    if MEASURE.search(line):
        return "measure"
    return "text"


@lru_cache(maxsize=4)
def table(path: str, pattern=TITLE, revision="") -> tuple:
    import sqlite3
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    rows = []
    for doc, title in db.execute("SELECT id, title FROM documents WHERE title LIKE ? AND superseded_by IS NULL", (pattern,)):
        product, row, page_of_row = "", [], 0
        for page, text in db.execute("SELECT page_number, text FROM pages WHERE document_id=? ORDER BY page_number", (doc,)):
            lines = [x.strip() for x in (text or "").split("\n") if x.strip() and not HEADER.match(x.strip())]
            lines = [x for k, x in enumerate(lines) if not (k == 0 and x.isdigit())]
            for k, line in enumerate(lines):
                if PRODUCT.match(line) and kind(line) != "value":
                    if row:
                        rows.append((doc, page_of_row, product, row))
                    product, row = line, []
                    continue
                if not row:
                    page_of_row = page
                row.append(line)
                nxt = lines[k + 1] if k + 1 < len(lines) else ""
                if kind(line) == "value" and (not nxt or ends_row(nxt, product)):
                    rows.append((doc, page_of_row, product, row))
                    row = []
        if row:
            rows.append((doc, page_of_row, product, row))
    return tuple(rows)


CROPS = set("""rice paddy wheat maize corn cotton sugarcane potato tomato chilli brinjal okra bhindi cabbage cauliflower onion garlic
groundnut soybean soya mustard rapeseed gram chickpea pea pigeon redgram red black green moong urd barley sorghum jowar bajra
millet sunflower sesame safflower castor linseed apple grape grapes mango citrus orange banana papaya guava pomegranate tea coffee
cardamom cumin coriander ginger turmeric jute tobacco cucumber gourd bitter bottle watermelon muskmelon pumpkin rose ornamental
capsicum cowpea lentil mungbean blackgram greengram bengal arecanut coconut rubber cashew""".split())


@lru_cache(maxsize=16)
def title_of(path: str, doc: str) -> str:
    import sqlite3
    row = sqlite3.connect(f"file:{path}?mode=ro", uri=True).execute("SELECT title FROM documents WHERE id=?", (doc,)).fetchone()
    return row[0] if row else ""


CROP_NAMES = CROPS - {"red", "black", "green", "bengal", "bottle", "bitter", "pigeon", "ornamental", "pea", "gram", "orange",
                      "rose", "white", "pearl", "millet", "corn", "sesame"}


def strength(text: str) -> tuple[float, str] | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*%?\s*(?:w/w|w/v)?\s*(?<![A-Za-z])(SC|EC|WG|WP|SE|EW|SL|GR|CS|OD|ZC|DS|FS|WDG|WS|SG|DF|ME|SP|DC|DT|G)\b\s*$",
                  text.strip(), re.I)
    return (float(m.group(1)), m.group(2).upper()) if m else None


def lookup(path: str, names: list[str], crop_words: set[str], subject_words: set[str], formulation: str = "", pattern=TITLE, revision="") -> list[dict]:
    if not names:
        return []
    want = strength(formulation) if formulation else None
    found, crop_now, last_product = [], False, None
    for doc, page, product, row in table(path, pattern, revision):
        if product != last_product:
            crop_now, last_product = False, product
        first = row[0].lower() if row and kind(row[0]) == "text" else ""
        if first:
            words = set(re.findall(r"[a-z]+", first))
            if words & crop_words:
                crop_now = True
            elif words & CROPS:
                crop_now = False
        mine = actives(product)
        if not crop_now or not mine or sorted(set(mine)) != sorted(set(names)):
            continue
        values = [x for x in row if kind(x) == "value"]
        text = " ".join(x for x in row if kind(x) == "text").lower()
        hits = sum(w in text for w in subject_words)
        if not values or not hits:
            continue
        found.append({"document_id": doc, "page": page, "product": product.strip(), "pests": text, "phi": values[-1],
                      "title": title_of(path, doc), "text": " ".join([product.strip()] + row),
                      "same_formulation": bool(want) and strength(product) == want, "hits": hits})
    if any(f["same_formulation"] for f in found):
        found = [f for f in found if f["same_formulation"]]
    best = max((f["hits"] for f in found), default=0)
    return [f for f in found if f["hits"] == best]


NOT_NAMES = set("""formulation formulations field fields water liquid granule granules granular dispersible powder powders
emulsifiable emulsion concentrate concentrated suspension soluble technical wettable capsule capsules tablet tablets ready
mixture mixtures combination accession accessions allahabad basis based content contents active ingredient ingredients
tropical microencapsulated encapsulated flowable dusting seed seeds treatment treatments solution solutions crystals
paste aerosol vapour bait baits pellets pellet sachet strip strips coil coils matrix ultra volume oil oils mineral
plant plants extract extracts natural derived total equivalent minimum maximum grade standard registered under
purpose general public health household agriculture agricultural repack potency""".split())


@lru_cache(maxsize=4)
def active_words(path: str, pattern=TITLE, revision="") -> frozenset:
    return frozenset(w for _, _, product, _ in table(path, pattern, revision) for w in actives(product) if w not in NOT_NAMES and len(w) > 5)
