from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import agent, config, local_names

KINDS = ("identification", "damage", "symptom", "cultural", "monitoring", "threshold", "spray", "soil_application",
         "seed_treatment", "biological", "mating_disruption", "rule", "caution", "spray_method", "variety",
         "sowing_time", "seed_rate", "spacing", "fertilizer", "irrigation", "weed_control", "harvest", "general")
DOSED = {"spray", "soil_application", "seed_treatment", "mating_disruption", "fertilizer", "seed_rate"}
CORE = {"spray", "threshold", "soil_application", "seed_treatment", "mating_disruption", "biological", "fertilizer",
        "seed_rate", "sowing_time", "variety", "irrigation"}
FIELDS = ("kind", "crop", "section", "topic", "applies_to", "product", "ingredient", "group", "dose", "basis",
          "water", "timing", "condition", "text", "page", "quote")
NUMBER_FLAGS = ("quote is not", "number", "readings", "belong", "unit", "decimal", "table")
VERSION = 3
DESCRIPTIVE = ("identification", "damage", "symptom", "general")

EXTRACT_SYSTEM = """You copy an agricultural Package of Practices book page into a list of facts. You never add \
anything that is not printed on the page, and you never leave out anything a farmer or an expert could use.

List every recommendation and every descriptive fact on the page: varieties and their traits, sowing time, \
seed rate, spacing, fertilizer amounts and timing, irrigation, weed control, pest and disease identification, \
damage and symptoms, thresholds, cultural, biological and chemical control, doses, waiting periods, cautions and \
notes. One fact per table row, per product, per rule, per step. A table row keeps the headings it sits under.

Return only a JSON array. Each item:
{"kind": one of KINDS,
 "crop": the crop the fact is for, as the chapter names it, e.g. "cotton", "desi cotton", "rainfed maize", \
"toria", "" if general,
 "section": the book section, e.g. "insect pests", "diseases", "fertilizer", "varieties", "weed control",
 "topic": the pest, disease, weed, nutrient or practice it is about, exactly as printed with its table block \
heading, e.g. "pink bollworm", "Pink, spotted and younger larvae of American bollworm", "yellow rust", \
"Phalaris minor", "nitrogen", "" if general,
 "applies_to": the situation it is limited to, e.g. "early sown crop (first fortnight of April)", "light soils", \
"crop up to 20 days old", "" if general,
 "product": brand names exactly as printed, "" if none,
 "ingredient": active ingredient or fertilizer exactly as printed, "" if none,
 "group": table group heading exactly as printed, "" if none,
 "dose": amount with unit exactly as printed, e.g. "300 mL", "0.4 mL", "125 g", "90 kg", "" if none,
 "basis": what the dose is per, e.g. "per acre", "per litre of water", "per kg of seed", "" if none,
 "water": water volume if given, e.g. "120 litres per acre", "" if none,
 "timing": when, e.g. "from September", "45-55 days after sowing", "" if none,
 "condition": when it applies, e.g. "damage exceeds 5 per cent", "" if none,
 "text": the fact as one short plain sentence using the book's numbers and units,
 "quote": exact words copied from the page that contain every number in the fact (10-40 words)}

Keep the scope of every recommendation: if the book gives it only for one crop type, variety group or \
situation (for example "Basmati rice", "Bt cotton", "late sown", "seed production plot"), put that in \
applies_to. If the page gives a spray water volume for a whole table or section (in its heading or a note), \
put it in water for every spray in that table. Keep statements that something does not work or is not \
recommended as kind "caution".

Copy numbers exactly. Never round, convert units or fix a number that looks odd. Copy the quote character \
for character, including the book's spelling mistakes. Leave out contact details, addresses and results of research trials. If the page has no facts, return []."""
EXTRACT_SYSTEM = EXTRACT_SYSTEM.replace("one of KINDS", "one of " + ", ".join(KINDS))

PLACE_SYSTEM = """You arrange checked facts from agricultural books into the sections of an answer for a \
farmer. You do not rewrite the facts; you only choose which ones answer the question and where each one goes.

Return only JSON:
{"fill": {"<placeholder in the headings, e.g. [Pest]>": "what it stands for in this question"},
 "intro": "1-2 plain sentences that name what is asked and say how the answer is organised; no numbers and no \
product names",
 "sections": {"<heading exactly as given>": [fact ids in the order a farmer should read them]},
 "leads": {"<heading exactly as given>": "one short sentence saying what the list under it contains, or empty"},
 "conclusion": "2-3 plain sentences restating the answer; no numbers and no product names",
 "drop": {"<fact id>": "why it does not answer this question"}}

Rules:
- Use only the headings given, exactly as written.
- Every fact id goes into exactly one section or into drop.
- Keep every fact that answers the question for the asked crop, crop type and situation. More complete is \
better: never drop a dose, threshold, timing or condition the book gives for the asked crop and topic.
- Drop facts about another crop, crop type, pest, disease or topic, and facts that do not help this farmer \
(sprayer machinery settings, herbicide drift precautions, seed rate or spacing in a pest question, fertilizer \
doses in a pest question). Drop general background that gives the farmer no action or number for this \
question, such as how to take a soil sample, soil classification definitions or lab services, unless the \
question asks for it.
- Facts from a central document are only for what the state book does not cover.
- If one fact says a practice, variety or product does not work against the asked pest or disease, drop every fact that \
recommends it for that pest or disease.
- Drop practices the book gives only for seed production plots, another crop type or another situation \
(applies_to) that the question does not ask about.
- For pests: sprays, seed and soil treatments go under chemical control, except biopesticides (Bacillus \
thuringiensis, Trichogramma, neem) and pheromone mating disruption or traps, which go under biological control. \
Thresholds and sampling go under the decision point. Field sanitation, crop residue and seed treatment against \
carry-over go under cultural control. In the chemical section list the products first, then rules.
- Each lead sentence only says what the list under it contains; it adds no advice of its own."""

WRITE_SYSTEM = """You write the body of an answer for a farmer from checked facts taken from agricultural \
books. The facts are grouped under the headings of the answer. Write each heading's facts as a short \
numbered list in plain, natural English.

Format:
## <heading exactly as given>
1. <point> [n]
2. <point> [n]

Rules:
- Use every fact. Do not add any fact, number, product, place or advice that is not in the facts.
- Copy every number, unit, product name, formulation code and variety name exactly.
- Join facts that say the same kind of thing into one point: a list of varieties becomes one point with the \
names separated by commas.
- Fold a condition into the sentence naturally ("In sub-mountain districts, do not sow in October"), never as \
"Condition: text".
- Say each thing once. If two facts say the same thing, write one point.
- End every point with the source numbers of the facts it uses, like [2] or [1][3].
- Do not write an introduction, safety advice, conclusion or any heading that is not given."""

SAFETY = ["Wear gloves, a mask, full-sleeved clothing and proper footwear while handling and spraying pesticides.",
          "Do not eat, drink or smoke while spraying.",
          "Spray in calm weather, in the morning or evening.",
          "Use only the recommended dose and volume of water.",
          "Keep children and livestock away from the field until the spray has dried.",
          "Wash hands, face and the sprayer thoroughly after spraying.",
          "Avoid spraying near water sources and in areas where bees are active."]

_NUM = re.compile(r"\d+(?:\.\d+)?")
_LEADING_ZERO = re.compile(r"(?<![\d.])0\d+(?![\d.])")
_AMOUNT = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:[-–]\s*\d+(?:\.\d+)?\s*)?"
                     r"(ml|g|gm|kg|litres?|liters?|l|tablets?|q|quintals?)\b")
_UNIT = re.compile(r"(?i)\b(acre|hectare|ha|litres?|liters?|kg|plants?|trees?|metre|cubic|tonnes?|quintals?)\b")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_MAJOR_USES = re.compile(r"(?i)major uses of pesticides")
_lock = threading.Lock()


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def _parse(text: str) -> list[dict]:
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ValueError("no JSON array in the reply")
    items = json.loads(text[start:end + 1])
    return [{k: str(it.get(k) or "").strip() for k in FIELDS if k != "page"} for it in items if isinstance(it, dict)]


def _stored_text(db, doc_id: str, page: int) -> str:
    row = db.execute("SELECT text FROM pages WHERE document_id=? AND page_number=?", (doc_id, page)).fetchone()
    return (row[0] if row else "") or ""


def _numbers(fact: dict) -> set[str]:
    found = set()
    for key in ("dose", "water", "timing", "condition", "text"):
        found |= set(_NUM.findall(fact.get(key) or ""))
    return found


def _around(quote: str, page: str, width: int = 500) -> str:
    text = _plain(page)
    words = _plain(quote).split()
    for size in (6, 4, 3):
        for i in range(0, max(1, len(words) - size + 1)):
            at = text.find(" ".join(words[i:i + size]))
            if at >= 0:
                return text[max(0, at - width):at + len(_plain(quote)) + width]
    return ""


def _brand(fact: dict) -> str:
    return _plain(re.split(r"[\s/]", fact["product"])[0]) if fact["product"] else ""


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", text.lower())} - {"the", "and", "for", "with", "per"}


def _table_cell(fact: dict, page: str) -> str:
    numbers = _NUM.findall(fact["dose"]) or _NUM.findall(fact["text"])
    empty = not numbers and re.search(r"(?i)\bnone\b|\bno\b", fact["dose"] + " " + fact["text"])
    if not numbers and not empty:
        return ""
    about = _words(" ".join(fact[k] for k in ("crop", "topic", "applies_to", "product", "ingredient", "group",
                                              "text", "quote")))
    for raw in page.splitlines():
        line = _plain(raw)
        m = re.match(r"table row \((.*?)\):(.*)", line)
        if not m:
            continue
        label = _words(m.group(1))
        if label and not label & about:
            continue
        for cell in m.group(2).split(";"):
            head, _, value = cell.partition("=")
            heads = _words(head) - {"column"}
            same = "none" in value if empty else _NUM.findall(value)[:1] == numbers[:1]
            if same and heads <= about:
                return line
    return ""


def _from_table(fact: dict, reading: str) -> bool:
    tokens = fact["quote"].split()
    if tokens and sum(bool(_NUM.fullmatch(t)) or t in "-–" for t in tokens) * 2 >= len(tokens):
        return True
    prose = "\n".join(x for x in reading.splitlines() if not x.startswith(("Table row", "Table columns")))
    return not agent.quote_on_page(fact["quote"], prose)


def _best_cells(fact: dict, page: str) -> set[str] | None:
    about = _words(" ".join(fact[k] for k in ("crop", "topic", "applies_to", "product", "ingredient", "text")))
    best, found, seen = 0.0, set(), False
    for raw in page.splitlines():
        m = re.match(r"table row \((.*?)\):(.*)", _plain(raw))
        if not m or not (_words(m.group(1)) & about):
            continue
        for cell in m.group(2).split(";"):
            head, _, value = cell.partition("=")
            heads = _words(head) - {"column"}
            number = _NUM.findall(value)[:1]
            if not heads or not number:
                continue
            seen = True
            score = len(heads & about) / len(heads)
            if score > best:
                best, found = score, set(number)
            elif score == best:
                found |= set(number)
    return found if seen and best >= 0.75 else None


def _table_line(fact: dict, page: str) -> str:
    brand, dose = _brand(fact), _plain(fact["dose"])
    if brand and dose:
        found = next((line for line in (_plain(x) for x in page.splitlines())
                      if line.startswith("table row") and brand in line and line.endswith(dose)), "")
        if found:
            return found
    return _table_cell(fact, page)


def _quoted(fact: dict, page: str) -> bool:
    parts = [p for p in re.split(r"\s*•\s*", fact["quote"]) if p.strip()]
    return bool(parts and all(agent.quote_on_page(p, page) for p in parts)) or bool(_table_line(fact, page))


def _nearest_amount(quote: str, brand: str) -> str | None:
    at = quote.find(brand)
    amounts = [(m.start(), m.group(1)) for m in _AMOUNT.finditer(quote)]
    if at < 0 or not amounts:
        return None
    after = [(pos - at, n) for pos, n in amounts if pos > at]
    before = [(at - pos, n) for pos, n in amounts if pos < at]
    best = min(after + [(d + 25, n) for d, n in before])
    return best[1]


def flags(fact: dict, reading: str, stored: str = "") -> list[str]:
    out = []
    if fact["kind"] not in KINDS:
        out.append(f"unknown kind {fact['kind']}")
    if not (_quoted(fact, reading) or (stored and _quoted(fact, stored))):
        out.append("quote is not on the page")
    quote = _plain(fact["quote"])
    near = _around(fact["quote"], reading) or _around(fact["quote"], stored)
    dose_numbers = set(_NUM.findall(fact["dose"]))
    row = _table_line(fact, reading)
    for n in sorted(_numbers(fact)):
        if agent._number_on(quote, n) or (row and agent._number_on(row, n)):
            continue
        if n in dose_numbers or not (agent._number_on(near, n) or agent._number_on(_plain(reading), n)):
            out.append(f"number {n} is not in the quote" if n in dose_numbers else f"number {n} is not on the page")
    if stored:
        for n in sorted(dose_numbers):
            in_reading, in_stored = agent._number_on(_plain(reading), n), agent._number_on(_plain(stored), n)
            if in_reading != in_stored:
                out.append(f"the two readings of the page disagree on {n}")
    cells = _best_cells(fact, reading) if dose_numbers and _from_table(fact, reading) else None
    if cells is not None and not (set(_NUM.findall(fact["dose"])) & cells):
        out.append(f"table: the matching column gives {', '.join(sorted(cells))}, not {fact['dose']}")
    bare = re.search(r"(?:^|[,;:]\s*|\s(?:and|or)\s+)(ml|mL|g|gm|kg|litres?)\s+[A-Z]", fact["text"] + " " + fact["dose"])
    if bare:
        out.append(f"unit '{bare.group(1)}' has no number in front of it")
    if fact["kind"] in DOSED and not fact["dose"]:
        out.append("no dose")
    if fact["dose"] and not re.search(r"[A-Za-z]", fact["dose"]):
        out.append("dose has no unit")
    if _LEADING_ZERO.search(fact["dose"] + " " + fact["quote"]):
        out.append("number looks like it lost a decimal point")
    brand = _brand(fact)
    if brand and fact["kind"] in DOSED and brand not in quote and not row:
        out.append(f"product {brand} is not in the quote")
    if brand and fact["dose"] and not row and brand in quote:
        nearest = _nearest_amount(quote, brand)
        mine = _NUM.findall(fact["dose"])
        if nearest and mine and nearest not in mine:
            out.append(f"dose may belong to another product in the same sentence (nearest amount is {nearest})")
    if fact["kind"] in DOSED and _NUM.search(fact["dose"]):
        unit = _UNIT.search(fact["basis"] or "")
        if not fact["basis"]:
            out.append("dose has no basis (per acre / per litre)")
        elif unit:
            word = unit.group(1).lower().rstrip("s")
            heads = " ".join(x for x in _plain(reading).splitlines() if "table columns" in x or "dose/" in x)
            where = " ".join((quote, near, heads, _plain(reading) if row else ""))
            if word not in where and not (word == "acre" and re.search(r"dose\s*/\s*acre|per acre", where)):
                out.append(f"unit '{fact['basis']}' is not near the dose on the page")
    return out


def _page_path(doc_id: str, page: int) -> Path:
    return config.DATA / "facts" / "pages" / f"{doc_id}_{page:04d}.json"


def _extract(client, reading: str, before: str, page: int, model: str | None) -> list[dict]:
    context = f"Previous page, for context only (do not list its facts):\n{before[-2500:]}\n\n" if before else ""
    task = f"{context}List the facts printed on this page:\nPDF page {page}\n{reading}"
    last = None
    for _ in range(2):
        resp = agent._call(client, model=model or agent.DRAFT_MODEL, max_tokens=24000, system=EXTRACT_SYSTEM,
                           extra_body={"output_config": {"effort": agent.DRAFT_EFFORT}},
                           messages=[{"role": "user", "content": task}])
        text = "".join(getattr(b, "text", "") for b in resp.content)
        try:
            return _parse(text)
        except ValueError as err:
            last = f"page {page}: {err}; stop_reason={resp.stop_reason}"
    raise ValueError(last)


def _cached(path: Path, digest: str) -> dict | None:
    if not path.is_file():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    return saved if saved.get("hash") == digest and saved.get("version") == VERSION else None


def page_facts(client, db, doc_id: str, page: int, model: str | None = None) -> dict:
    return _pages(client, db, [(doc_id, page)], model)[(doc_id, page)]


def _pages(client, db, keys: list[tuple[str, int]], model: str | None = None, workers: int = 4) -> dict:
    out, jobs = {}, []
    for doc_id, page in dict.fromkeys(keys):
        reading = agent.page_text(db, doc_id, page)
        digest = hashlib.sha1(reading.encode("utf-8")).hexdigest()[:16]
        saved = _cached(_page_path(doc_id, page), digest)
        if saved:
            stored = _stored_text(db, doc_id, page)
            for f in saved["facts"]:
                f["flags"] = flags(f, reading, stored)
                f["status"] = "needs_check" if f["flags"] else "ok"
            out[(doc_id, page)] = saved
            continue
        before = agent.page_text(db, doc_id, page - 1) if page > 1 else ""
        jobs.append((doc_id, page, reading, _stored_text(db, doc_id, page), before, digest))

    def one(job):
        doc_id, page, reading, stored, before, digest = job
        try:
            found = _extract(client, reading, before, page, model)
        except Exception as err:
            return job, None, str(err)
        for f in found:
            problems = flags(f, reading, stored)
            f["flags"], f["status"] = problems, ("needs_check" if problems else "ok")
        return job, found, ""

    with ThreadPoolExecutor(workers) as pool:
        for job, found, error in pool.map(one, jobs):
            doc_id, page, digest = job[0], job[1], job[5]
            if found is None:
                out[(doc_id, page)] = {"facts": [], "error": error}
                continue
            saved = {"document": doc_id, "page": page, "hash": digest, "version": VERSION, "facts": found}
            path = _page_path(doc_id, page)
            with _lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")
            out[(doc_id, page)] = saved
    return out


def load(client, db, cited: list[dict], model: str | None = None, workers: int = 4) -> list[dict]:
    wanted = list({(c["document_id"], c["page"]): c for c in cited
                   if c.get("document_id") and not _MAJOR_USES.search(c.get("title", ""))}.values())
    got = _pages(client, db, [(c["document_id"], c["page"]) for c in wanted], model, workers)
    out = []
    for c in wanted:
        for i, f in enumerate(got[(c["document_id"], c["page"])]["facts"], 1):
            if f.get("review") == "drop":
                continue
            fact = {**f, **(f.get("fixed") or {})}
            if f.get("fixed"):
                fact["flags"] = []
            fact.update({"page": c["page"], "document_id": c["document_id"], "title": c.get("title", ""),
                         "tier": c.get("tier", "state"), "local": i})
            out.append(fact)
    for n, f in enumerate(out, 1):
        f["id"] = str(n)
    return out


