from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import agent, answer_sop, config, highlight, local_names, writing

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
 "sections": {"<heading exactly as given>": [fact ids in the order a farmer should read them]},
 "drop": {"<fact id>": "why it does not answer this question"}}

Rules:
- Use only the headings given, exactly as written.
- Every fact id goes into exactly one section or into drop.
- Keep every fact that answers the question for the asked crop, crop type and situation. More complete is \
better: never drop a dose, threshold, timing or condition the book gives for the asked crop and topic.
- Drop facts about another crop, crop type, pest, disease or topic, and facts that do not help this farmer \
(nozzle, boom and tractor speed settings, herbicide drift precautions, seed rate or fertilizer doses in a pest \
question). Drop general background that gives the farmer no action or number for this \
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
- In a pest, disease or weed question the cultural section also takes the crop's own sowing time limit, row and plant \
spacing, the advice to grow only recommended or resistant varieties, avoiding excess nitrogen and last irrigation, and \
conserving natural enemies goes under biological control. Water volume for each kind of sprayer goes under chemical control.
- If the question names one pest or disease but the book treats several kinds of it, keep each kind's facts; drop a \
different pest (for example tobacco caterpillar in a bollworm question).
- Practices that work against all weeds, all pests or all diseases of the asked crop (hoeing, mulch, weed-free \
period, scouting, clean cultivation, precautions) also help against the named one: place them. Drop a product only \
when the book gives it for a different weed, pest or disease.
- Drop a fact that only points to another table, page or section of a book, or only says that a programme exists."""

SAFETY = ["Wear gloves, a mask, full-sleeved clothing and proper footwear while handling and spraying pesticides.",
          "Do not eat, drink or smoke while spraying.",
          "Spray in calm weather, in the morning or evening.",
          "Use only the recommended dose and volume of water.",
          "Keep children and livestock away from the field until the spray has dried.",
          "Wash hands, face and the sprayer thoroughly after spraying.",
          "Avoid spraying near water sources and in areas where bees are active."]

_NUM = re.compile(r"\d+(?:\.\d+)?")
_LEADING_ZERO = re.compile(r"(?<![\d.,])0\d+(?![\d.])")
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


def _label_matches(label: str, fact: dict) -> bool:
    text = _plain(" ".join(fact[k] for k in ("crop", "topic", "applies_to", "product", "ingredient", "text")))
    tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", _plain(label))
    if tokens and all(re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", text) for t in tokens):
        return True
    return bool(_words(label) & _words(text))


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
        if m.group(1).strip() and not _label_matches(m.group(1), fact):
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
        if not m or not _label_matches(m.group(1), fact):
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


def _numbers_together(fact: dict, reading: str, span: int = 3) -> bool:
    need = _numbers(fact)
    if not need:
        return False
    lines = [_plain(x) for x in reading.splitlines()]
    for i in range(len(lines)):
        window = " ".join(lines[i:i + span])
        if all(agent._number_on(window, n) for n in need):
            return True
    return False


def flags(fact: dict, reading: str, stored: str = "") -> list[str]:
    out = []
    if fact["kind"] not in KINDS:
        out.append(f"unknown kind {fact['kind']}")
    if not (_quoted(fact, reading) or (stored and _quoted(fact, stored)) or _numbers_together(fact, reading)):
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
    if cells is not None and len(cells) == 1 and not (set(_NUM.findall(fact["dose"])) & cells):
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


def _table_fix(fact: dict, problems: list[str]) -> dict | None:
    m = next((re.match(r"table: the matching column gives ([\d.]+), not ", x) for x in problems
              if x.startswith("table:")), None)
    old = _NUM.findall(fact["dose"])
    if not m or len(old) != 1:
        return None
    swap = lambda t: re.sub(rf"(?<![\d.]){re.escape(old[0])}(?![\d.])", m.group(1), t)
    return {"dose": swap(fact["dose"]), "text": swap(fact["text"])}


def _page_number_fix(fact: dict, reading: str, before: str) -> dict | None:
    top = re.match(r"\s*(\d{1,4})\s*\n", reading)
    dose = _NUM.findall(fact["dose"])
    if not top or dose[:1] != [top.group(1)] or not re.match(rf"\s*{top.group(1)}\b", fact["quote"]):
        return None
    ends = [m for line in (before or "").splitlines()
            if (m := re.search(r"(?i)\b(?:or|with|spray|use|apply)\s+(\d+(?:\.\d+)?)\s*$", line.strip()))]
    tail = ends[-1] if ends else None
    if not tail:
        return {"flag": f"dose {top.group(1)} may be the printed page number"}
    swap = lambda t: re.sub(rf"(?<![\d.]){re.escape(top.group(1))}(?![\d.])", tail.group(1), t, count=1)
    return {"dose": swap(fact["dose"]), "text": swap(fact["text"])}


def _apply_page_number(f: dict, reading: str, before: str) -> None:
    got = _page_number_fix(f, reading, before or "")
    if got and "flag" in got:
        f["flags"].append(got["flag"])
    elif got:
        f["fixed"] = got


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
            before = None
            for f in saved["facts"]:
                f["flags"] = flags(f, reading, stored)
                if f["dose"] and re.match(r"\s*\d{1,4}\s*\n", reading):
                    before = agent.page_text(db, doc_id, page - 1) if before is None and page > 1 else (before or "")
                    _apply_page_number(f, reading, before)
                f["status"] = "needs_check" if f["flags"] else "ok"
                f["fixed"] = f.get("fixed") or _table_fix(f, f["flags"])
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
            f["flags"] = flags(f, reading, stored)
            _apply_page_number(f, reading, before)
            problems = f["flags"]
            f["status"] = "needs_check" if problems else "ok"
            f["fixed"] = f.get("fixed") or _table_fix(f, problems)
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


def ingredients(extra: list[dict] = ()) -> dict[str, str]:
    seen: dict[str, dict[str, int]] = {}
    files = list((config.DATA / "facts" / "pages").glob("*.json"))
    rows = []
    for path in files:
        try:
            rows += json.loads(path.read_text(encoding="utf-8")).get("facts", [])
        except (OSError, ValueError):
            continue
    for f in rows + list(extra):
        if f.get("product") and f.get("ingredient"):
            for name in re.split(r"[/,]", f["product"]):
                key = _brand({"product": name.strip()})
                if key:
                    got = seen.setdefault(key, {})
                    got[f["ingredient"]] = got.get(f["ingredient"], 0) + 1
    return {k: max(v, key=v.get) for k, v in seen.items() if len(v) == 1 or max(v.values()) > 1}


def _with_ingredients(found: list[dict]) -> None:
    if not any(f.get("product") and not f.get("ingredient") for f in found):
        return
    known = ingredients(found)
    for f in found:
        if f.get("product") and not f.get("ingredient") and f["kind"] in DOSED:
            names = [known.get(_brand({"product": n.strip()})) for n in re.split(r"[/,]", f["product"])]
            names = [n for n in names if n]
            if names:
                f["ingredient"] = names[0]


def _with_basis(found: list[dict]) -> None:
    known: dict[tuple, set] = {}
    key = lambda f: (f["document_id"], _plain(f["crop"]), _brand(f), _plain(f["dose"]))
    for f in found:
        if f["product"] and f["dose"] and f["basis"]:
            known.setdefault(key(f), set()).add((f["basis"], f["water"]))
    for f in found:
        got = known.get(key(f), set()) if f["kind"] == "spray" and f["product"] and not f["basis"] else set()
        if len(got) == 1:
            f["basis"], water = next(iter(got))
            f["water"] = f["water"] or water


_QUOTE_FLAG = re.compile(r"^(?:quote is not on the page|number [\d.]+ is not in the quote)$")


def _settled(f: dict, page: str, width: int = 1200) -> bool:
    numbers = set(_NUM.findall(" ".join(f[k] for k in ("dose", "water", "timing", "text"))))
    words = _words(f["text"] + " " + f["topic"] + " " + f["product"])
    if not numbers or not words:
        return not numbers
    text = _plain(page)
    for at in range(0, max(1, len(text) - width // 2), width // 4):
        window = text[at:at + width]
        if all(agent._number_on(window, n) for n in numbers) and \
                len(words & _words(window)) / len(words) >= 0.6:
            return True
    return False


def _clear_flags(db, found: list[dict]) -> None:
    pages: dict[tuple, str] = {}
    for f in found:
        doubts = [x for x in f.get("flags", []) if _QUOTE_FLAG.match(x)]
        if not doubts:
            continue
        key = (f["document_id"], f["page"])
        if key not in pages:
            pages[key] = agent.page_text(db, *key)
        if _settled(f, pages[key]):
            f["flags"] = [x for x in f["flags"] if x not in doubts]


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
    _with_ingredients(out)
    _with_basis(out)
    _clear_flags(db, out)
    return out


def topic_names(question: str, crop: str) -> list[list[str]]:
    crops = agent._crop_names(crop) or agent._crop_names(question) or tuple(re.findall(r"[a-z]+", crop.lower()))
    words = [w.rstrip("s") for w in agent._pest_words(question, crops)]
    names = [words] if words else []
    for meanings in local_names.matches(question, local_names.load()).values():
        for standard, _ in meanings[:4]:
            name = [x.rstrip("s") for x in re.findall(r"[a-z]{3,}", re.sub(r"\([^)]*\)", " ", standard).lower())]
            if name and name not in names:
                names.append(name)
    return names


def _about(f: dict, names: list[list[str]]) -> bool:
    where = _plain(" ".join((f["topic"], f["applies_to"], f["text"])))
    return any(all(w in where for w in name) for name in names)


def _other_crop(f: dict, crop: str, question: str) -> bool:
    mine = set(agent._crop_names(crop) or agent._crop_names(question) or re.findall(r"[a-z]+", crop.lower()))
    theirs = agent._crop_names(f["crop"]) or agent._crop_names(f.get("applies_to", ""))
    return bool(theirs) and not set(theirs) & mine


def _meaning(name: str, table: dict[str, str]) -> str:
    for code in sorted(table, key=len, reverse=True):
        if re.search(rf"(\d\s*%?\s*){code}\b", name):
            return f"{code} = {table[code].split('(')[0].strip().lower()}"
    return ""


def _formulated(name: str, table: dict[str, str]) -> str:
    for code in sorted(table, key=len, reverse=True):
        m = re.search(rf"(\d\s*%?\s*){code}\b(?!\s*\()", name)
        if m:
            return name[:m.end()] + f" ({_meaning(name, table)})" + name[m.end():]
    return name


def _check_note(f: dict) -> str:
    numeric = bool(_NUM.search(" ".join(f[k] for k in ("dose", "water", "timing", "condition", "text"))))
    worry = [x for x in f.get("flags", []) if x.startswith(NUMBER_FLAGS) and numeric]
    return f" {{check: {'; '.join(worry)}}}" if worry else ""


def _point(f: dict, table: dict[str, str]) -> str:
    if f["kind"] == "spray" and f["product"] and f["dose"]:
        extra = [x for x in (f["ingredient"] if f["ingredient"].lower() not in f["product"].lower() else "",
                             _meaning(f["product"], table)) if x]
        name = f["product"] + (f" ({'; '.join(extra)})" if extra else "")
        per = f["basis"] and not re.search(r"/|\bper\b", f["dose"], re.I)
        parts = [f"{name} @ {f['dose']}" + (f" {f['basis']}" if per else "")]
        for key in ("water", "applies_to", "timing", "condition"):
            value = f[key].strip()
            if value and not any(value.lower() in x.lower() for x in parts):
                parts.append(value)
        line = ", ".join(parts)
        if not agent._BIOLOGICAL.search(line):
            line += ". PHI: {fill: PHI in days}"
        return line
    text = f["text"].strip()
    if f["condition"] and _covered(f["condition"], text) and f["kind"] in DOSED:
        text = f"If {f['condition']}: {text[0].lower()}{text[1:]}"
    elif f["applies_to"] and _covered(f["applies_to"], text):
        text = f"{f['applies_to'][0].upper()}{f['applies_to'][1:]}: {text[0].lower()}{text[1:]}"
    return text


def _covered(extra: str, text: str) -> bool:
    words = _words(extra)
    return bool(words) and len(words & _words(text)) / len(words) < 0.6


def _spray_key(f: dict) -> tuple:
    clean = lambda x: _plain(re.sub(r"[*]", "", x))
    return (clean(f["ingredient"]), clean(f["dose"]), clean(f["basis"]), clean(f["water"]),
            clean(f["timing"]), clean(f["condition"]), clean(f["applies_to"]))


def _joined_products(names: list[str]) -> str:
    split = [re.match(r"^(.*?)(\s+\d[\d.]*\s*%?\s*[A-Z]{1,3})$", n.strip()) for n in names]
    if all(split) and len({m.group(2).replace(" ", "") for m in split}) == 1:
        return "/".join(m.group(1).strip() for m in split) + " " + split[0].group(2).strip()
    return " or ".join(names)


def _name_like(words: list[str]) -> bool:
    text = " ".join(words)
    return 0 < len(words) <= 5 and bool(re.search(r"[A-Za-z]", text)) and not re.fullmatch(
        r"[\d.,\-–/% ]+\s*(?:ml|g|gm|kg|l|litres?|days?|cm|per ?cent|q|quintals?)?", text, re.I)


def _merge_lines(points: list[tuple[str, str]]) -> list[tuple[str, str]]:
    out: list[tuple[list[str], str]] = []
    for text, tail in points:
        words = text.rstrip(".").split()
        for item in out:
            first, ttail = item[0][0].rstrip(".").split(), item[1]
            if ttail != tail:
                continue
            pre = 0
            while pre < min(len(words), len(first)) and words[pre].lower() == first[pre].lower():
                pre += 1
            while pre and (_NUM.search(words[pre - 1]) or re.fullmatch(r"[A-Z]{2,}", words[pre - 1])):
                pre -= 1
            suf = 0
            while (suf < min(len(words), len(first)) - pre and
                   words[-1 - suf].lower() == first[-1 - suf].lower()):
                suf += 1
            mid_a = first[pre:len(first) - suf]
            mid_b = words[pre:len(words) - suf]
            if pre >= 2 and _name_like(mid_a) and _name_like(mid_b):
                item[0].append(text)
                break
        else:
            out.append(([text], tail))
    merged = []
    for texts, tail in out:
        if len(texts) == 1:
            merged.append((texts[0], tail))
            continue
        lists = [t.rstrip(".").split() for t in texts]
        pre = 0
        while all(len(w) > pre and w[pre].lower() == lists[0][pre].lower() for w in lists):
            pre += 1
        while pre and (_NUM.search(lists[0][pre - 1]) or re.fullmatch(r"[A-Z]{2,}", lists[0][pre - 1])):
            pre -= 1
        suf = 0
        while all(len(w) - suf > pre and w[-1 - suf].lower() == lists[0][-1 - suf].lower() for w in lists):
            suf += 1
        middles = [" ".join(w[pre:len(w) - suf]) for w in lists]
        line = " ".join(lists[0][:pre] + [", ".join(middles)] + (lists[0][len(lists[0]) - suf:] if suf else []))
        merged.append((line.rstrip(".") + ".", tail))
    return merged


def _heading_for(f: dict, headings: list[str]) -> str:
    def pick(*words):
        return next((h for w in words for h in headings if w in h.lower()), headings[-1])
    kind = f["kind"]
    if kind in ("identification", "symptom"):
        return pick("identify", "symptom")
    if kind == "damage":
        return pick("damage")
    if kind in ("threshold", "monitoring"):
        return pick("decision", "when to act")
    if kind in ("biological", "mating_disruption") or writing.ORGANIC.search(f["product"] + " " + f["ingredient"]):
        return pick("biological")
    if kind in ("spray", "soil_application", "seed_treatment", "spray_method", "rule", "caution"):
        return pick("chemical", "control", "management")
    if kind == "fertilizer":
        return pick("fertilizer", "nutrient", "dose")
    if kind == "variety":
        return pick("variet", "cultural", "recommend")
    if kind in ("sowing_time", "seed_rate", "spacing"):
        return pick("sow", "seed")
    if kind == "irrigation":
        return pick("irrigat", "water")
    return pick("cultural", "management", "recommend")


def headings_of(structure: dict) -> list[str]:
    out = []
    for sec in structure.get("sections", []):
        sub = (sec.get("subheading") or "").strip()
        name = (sec.get("section") or "").strip()
        if sub and not sub.startswith("("):
            out.append(sub)
        elif not sub and name and not re.match(r"(?i)introduction|closing line|identify the crop and cropping system",
                                               name):
            out.append(name)
    return out


def place(client, question: str, crop: str, facts: list[dict], headings: list[str], model: str | None = None) -> dict:
    lines = []
    for f in facts:
        bits = [f"{f['id']}.", f"[{f['kind']}]", f"({f['tier']} book)" if f["tier"] == "central" else ""]
        if f["crop"]:
            bits.append(f"crop: {f['crop']};")
        if f["topic"]:
            bits.append(f"topic: {f['topic']};")
        if f["applies_to"]:
            bits.append(f"for: {f['applies_to']};")
        bits.append(f["text"])
        lines.append(" ".join(b for b in bits if b))
    task = f"Question: {question}\nCrop: {crop}\n\nHeadings:\n" + "\n".join(headings) + "\n\nFacts:\n" + "\n".join(lines)
    resp = agent._call(client, model=model or agent.DRAFT_MODEL, max_tokens=16000, system=PLACE_SYSTEM,
                       extra_body={"output_config": {"effort": agent.DRAFT_EFFORT}},
                       messages=[{"role": "user", "content": task}])
    text = "".join(getattr(b, "text", "") for b in resp.content)
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start:end + 1])
    except ValueError:
        return {}


def _tokens(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower())} - {"the", "and", "a", "an", "of", "to", "in"}


def _same(a: dict, b: dict) -> bool:
    if a["product"] and b["product"] and a["kind"] in DOSED and b["kind"] in DOSED:
        same_dose = [float(x) for x in _NUM.findall(a["dose"])[:1]] == [float(x) for x in _NUM.findall(b["dose"])[:1]]
        names = [_plain(writing.product_name(x)) for x in (a, b)]
        return same_dose and (_brand(a) == _brand(b) or names[0] == names[1] or
                              bool(_words(a["product"])) and _words(a["product"]) == _words(b["product"]))
    x, y = _tokens(a["text"]), _tokens(b["text"])
    return bool(x and y) and (x <= y or y <= x)


_ABOUT_DOCUMENT = re.compile(r"(?i)\b(printed|this page|the page|the source|the table|incomplete|the book|"
                             r"contact (?:the|us|at)|director|e-?mail|phone|postal address|increased [a-z ]*yield by|trials?|"
                             r"experiments?|was developed|were developed|training programme|is scheduled|will be held)\b")
_SPRAY_VOLUME = re.compile(r"(?i)(litres? (?:of )?spray (?:material|volume|solution)|spray technology|"
                           r"litres? of water per acre)")
CHEMICAL_KINDS = ("spray", "soil_application", "seed_treatment", "rule", "caution", "spray_method")


def _pesticide(f: dict, table: dict[str, str]) -> bool:
    if f["kind"] != "spray":
        return False
    codes = "|".join(re.escape(k) for k in table) or "EC|SC|WG|WP|SG|SP|SL|G|GR|CS|OD|EW|FS"
    return bool(re.search(rf"\d\s*%?\s*(?:{codes})\b", f["product"] + " " + f["ingredient"])
                or agent._BIOLOGICAL.search(f["product"] + " " + f["ingredient"]))


def compose(question: str, crop: str, facts: list[dict], structure: dict, plan: dict,
            table: dict[str, str] | None = None) -> tuple[str, list[dict], dict]:
    table = agent.formulations() if table is None else table
    by_id = {f["id"]: f for f in facts}
    names = topic_names(question, crop)
    fill = {k: v for k, v in (plan.get("fill") or {}).items()
            if isinstance(v, str) and v and re.fullmatch(r"\[[^\]]+\]", k)}
    absent = re.compile(r"(?i)^(?:not applicable|n/?a|none|not stated|unknown)\b")
    fill = {k: "" if absent.match(v) else re.sub(r"\s*\(.*$", "", v).strip() or v for k, v in fill.items()}
    for k, v in fill.items():
        if re.search(r"(?i)pest|insect|disease|weed|pathogen", k):
            name = [w.rstrip("s") for w in re.findall(r"[a-z]{3,}", re.sub(r"\([^)]*\)", " ", v).lower())]
            if name and name not in names:
                names.append(name)
    fill.setdefault("[Crop]", crop)

    def filled(h: str) -> str:
        h = re.sub(r"^(\[[^\]]+\]) is a major/minor (\w+) of (.*)$", r"How serious \1 is in \3", h)
        h = re.sub(r"(?i)\s*\((?:only|if|agro|based|as per)\b.*\)\s*$", "", h)
        if "(bacterial)" in h and "(viral)" in h:
            viral = re.search(r"(?i)\bvir|mosaic|curl|dwarf|tungro|bunchy", question + " " + " ".join(fill.values()))
            h = re.sub(r"\s*\((?:bacterial|viral)\)", "", h.split(" / ")[1 if viral else 0])
        elif " / " in h:
            parts = [x for x in h.split(" / ") if not any(k in x and not v for k, v in fill.items())]
            h = " / ".join(parts or [h])
            if len(parts) == 1:
                h = re.sub(r"(?i)\s*\((?:bacterial|viral|fungal)\)\s*$", "", h)
        for k, v in fill.items():
            h = h.replace(k, v)
        return re.sub(r"\[([A-Z][^\]]*)\]", lambda m: fill.get(m.group(0), m.group(1).lower()), h)

    raw = headings_of(structure)
    body = [h for h in raw if not re.search(r"(?i)stay safe|safety|conclusion", h)] or ["Recommendation"]
    placed: dict[str, list[str]] = {h: [] for h in body}
    lookup = {_plain(h): h for h in body} | {_plain(filled(h)): h for h in body}
    seen = set()
    for h, ids in (plan.get("sections") or {}).items():
        target = lookup.get(_plain(h))
        if not target:
            continue
        for i in ids or []:
            i = str(i)
            if i in by_id and i not in seen:
                placed[target].append(i)
                seen.add(i)
    dropped = {str(k): v for k, v in (plan.get("drop") or {}).items() if str(k) in by_id and str(k) not in seen}
    restored = []
    for f in facts:
        if f["id"] in seen:
            continue
        protected = f["kind"] in CORE and _about(f, names) and not _other_crop(f, crop, question)
        if not protected and (f["id"] in dropped or plan):
            dropped.setdefault(f["id"], "not placed")
            continue
        dropped.pop(f["id"], None)
        placed[_heading_for(f, body)].append(f["id"])
        seen.add(f["id"])
        restored.append(f["id"])
    for h in list(placed):
        chemical = re.search(r"(?i)chemical", h)
        for i in list(placed[h]):
            f = by_id[i]
            if _ABOUT_DOCUMENT.search(f["text"]):
                placed[h].remove(i)
                dropped[i] = "describes the document, not the crop"
                continue
            target = _heading_for(f, body)
            sprayed = f["kind"] in ("spray", "soil_application", "seed_treatment", "biological") and f["product"]
            if target == h:
                continue
            if sprayed and chemical and re.search(r"(?i)biological", target):
                placed[h].remove(i)
                placed[target].append(i)
                continue
            if (sprayed and not chemical and not re.search(r"(?i)biological", h)
                    and re.search(r"(?i)chemical|biological", target)) or (
                    chemical and f["kind"] not in CHEMICAL_KINDS and f["kind"] != "threshold"
                    and not _SPRAY_VOLUME.search(f["text"])):
                placed[h].remove(i)
                placed[target].append(i)
    if names and re.search(r"(?i)pest|disease", structure.get("domain", "")):
        for h, ids in placed.items():
            off = [i for i in ids if by_id[i]["topic"] and not _about(by_id[i], names) and not re.search(
                r"(?i)\b(?:pests|insects|diseases|weeds|insect[- ]pests?|general)\b", by_id[i]["topic"]) and (
                by_id[i]["kind"] in DESCRIPTIVE[:3] or (by_id[i]["kind"] in ("spray", "fertilizer")
                                                       and not writing.FORM.search(by_id[i]["product"])))]
            if off and len(off) < len(ids):
                placed[h] = [i for i in ids if i not in off]
                dropped.update({i: "about something else" for i in off})
        sprays = [i for ids in placed.values() for i in ids if by_id[i]["kind"] in ("spray", "soil_application")]
        near = {i for i in sprays if not _about(by_id[i], names) and _relative(by_id[i]["topic"], names)}
        if near and any(_about({**by_id[i], "text": "", "applies_to": ""}, names) for i in sprays if i not in near):
            for h in placed:
                placed[h] = [i for i in placed[h] if i not in near]
            dropped.update({i: "for a related pest" for i in near})
    central_dropped = []
    for h, ids in placed.items():
        if any(by_id[i]["tier"] != "central" for i in ids):
            extra = {i for i in ids if by_id[i]["tier"] == "central" and by_id[i]["kind"] not in DESCRIPTIVE[:3]}
            central_dropped += [i for i in ids if i in extra]
            placed[h] = [i for i in ids if i not in extra]
    count: dict[str, int] = {}
    for ids in placed.values():
        for i in ids:
            if by_id[i]["tier"] != "central":
                count[by_id[i]["document_id"]] = count.get(by_id[i]["document_id"], 0) + 1
    titles = {f["document_id"]: f.get("title", "") for f in facts}
    pop = lambda d: bool(re.search(r"(?i)package of practices|\bpop\b", titles.get(d, "")))
    main = max(count, key=lambda d: (pop(d), count[d], -[f["document_id"] for f in facts].index(d))) if count else ""
    other_dropped, repeated = [], []
    for h, ids in placed.items():
        main_kind = lambda i: by_id[i]["kind"] not in DESCRIPTIVE
        if any(main_kind(i) and by_id[i]["document_id"] == main for i in ids):
            other_dropped += [i for i in ids if main_kind(i) and by_id[i]["document_id"] != main]
            ids = [i for i in ids if not (main_kind(i) and by_id[i]["document_id"] != main)]
        ids = sorted(ids, key=lambda i: by_id[i]["document_id"] != main)
        kept = []
        for i in ids:
            if any(_same(by_id[i], by_id[k]) for k in kept):
                repeated.append(i)
            else:
                kept.append(i)
        placed[h] = kept
    keys = []
    for ids in placed.values():
        for i in ids:
            key = (by_id[i]["document_id"], by_id[i]["page"])
            if key not in keys:
                keys.append(key)
    number = {k: n for n, k in enumerate(keys, 1)}
    first = {}
    for f in facts:
        first.setdefault((f["document_id"], f["page"]), f)
    sources = [{"n": number[k], "document_id": k[0], "page": k[1], "title": first[k]["title"],
                "tier": first[k]["tier"]} for k in keys]
    out = []
    sprays = any(_pesticide(by_id[i], table) for ids in placed.values() for i in ids)
    for h in raw:
        shown = filled(h)
        if re.search(r"(?i)stay safe|safety", h):
            if sprays:
                out += [shown] + [f"{n}. {s}" for n, s in enumerate(SAFETY, 1)] + [""]
            continue
        if re.search(r"(?i)conclusion", h):
            continue
        ids = placed.get(h, [])
        if not ids:
            if re.search(r"(?i)identify", h):
                out += [shown, "{fill: identification - the book pages used do not describe it}", ""]
            continue
        out.append(shown)
        shown_points = []
        groups: dict[tuple, list[dict]] = {}
        order: list = []
        for i in ids:
            f = by_id[i]
            if f["kind"] == "spray" and f["product"] and f["dose"]:
                key = ("spray", number[(f["document_id"], f["page"])], _spray_key(f))
            else:
                key = ("one", i)
            if key not in groups:
                order.append(key)
            groups.setdefault(key, []).append(f)
        heads = [groups[k][0] for k in order if k[0] == "spray"]
        common = {}
        if len(heads) > 1:
            for k in ("water", "timing", "condition", "applies_to"):
                if heads[0][k].strip() and len({_plain(g[k]) for g in heads}) == 1:
                    common[k] = heads[0][k].strip()
        spray_lead = _spray_lead(common, h, len(heads), number[(heads[0]["document_id"], heads[0]["page"])]) \
            if heads else ""
        for key in order:
            group = groups[key]
            f = dict(group[0])
            if key[0] == "spray":
                f.update({k: "" for k in common})
            if len(group) > 1:
                f["product"] = _joined_products([g["product"] for g in group])
            point = _point(f, table)
            if _plain(point) in {_plain(p) for p, _ in shown_points}:
                continue
            notes = "".join(dict.fromkeys(_check_note(g) for g in group))
            shown_points.append((point, f"{notes} [{number[(f['document_id'], f['page'])]}]"))
        plain = [(p, t) for p, t in shown_points if "@" not in p]
        sprayed = [(p, t) for p, t in shown_points if "@" in p]
        plain = _merge_lines(plain)
        shown_points = sprayed + plain if sprayed and re.search(r"(?i)chemical", h) else plain + sprayed
        for n, (point, tail) in enumerate(shown_points, 1):
            if spray_lead and "@" in point:
                out.append(spray_lead)
                spray_lead = ""
            out.append(f"{n}. {point}{tail}")
        out.append("")
    report = {"dropped": dropped, "restored": restored, "central_dropped": central_dropped,
              "other_dropped": other_dropped, "repeated": repeated,
              "placed": {filled(h): ids for h, ids in placed.items()},
              "sections": [(h, filled(h), ids) for h, ids in placed.items() if ids],
              "all_sections": [(h, filled(h), ids) for h, ids in placed.items()],
              "order": [(h, filled(h), placed.get(h, [])) for h in raw],
              "number": {f"{k[0]}:{k[1]}": n for k, n in number.items()}}
    return "\n".join(out).strip(), sources, report


def _spray_lead(common: dict, heading: str, count: int, cite: int) -> str:
    verb = "Spray" if re.search(r"(?i)chemical", heading) else "Use"
    text = f"{verb} one of the following" if count > 1 else verb
    water = common.get("water", "")
    if water:
        water = re.sub(r"(?i)\b(litres?|liters?)\b(?!\s+of water)", r"\1 of water", water, count=1) \
            if "water" not in water.lower() else water
        text += f" in {water}"
    if common.get("timing"):
        text += f", {common['timing']}"
    if common.get("condition"):
        text += f", {common['condition']}"
    scope = common.get("applies_to", "")
    if re.search(r"(?i)^(?:under )?organic", scope):
        text = f"Under {re.sub(r'(?i)^under ', '', scope)}, {text[0].lower()}{text[1:]}"
    elif scope and not _plain(scope) in _plain(text):
        text += f", {scope}"
    return f"{text} [{cite}]:"


_ITEM_NUMBER = re.compile(r"^\d+\.\s+")
_FORM_CODE = re.compile(r"^\s*([A-Z]{1,4})\s*=\s*(.+?)\s*$")
_PHI_PART = re.compile(r"[.,;]?\s*PHI:\s*(?:(\d+(?:\s*[-–]\s*\d+)?)\s*days?((?:\s*\[\d+\])?)|[^[{]*?label|\{fill[^}]*\})\.?")


def _split_name(name: str, notes: list[str]) -> str:
    def inner(m):
        kept = []
        for part in m.group(1).split(";"):
            code = _FORM_CODE.match(part)
            if code:
                note = f"{code.group(1)} = {code.group(2)}"
                if note not in notes:
                    notes.append(note)
            elif part.strip():
                kept.append(part.strip())
        return f" ({'; '.join(kept)})" if kept else ""
    return re.sub(r"\s*\(([^()]*)\)", inner, name)


def _organic(item: str) -> bool:
    return bool(agent._BIOLOGICAL.search(item) or re.search(r"(?i)\bneem\b|organic|brahmastra|extract", item))


def _spray_passage(lead: str, items: list[str]) -> str:
    chem = [x for x in items if not _organic(x)]
    bio = [x for x in items if _organic(x)]
    if chem and bio:
        return _one_passage(lead, chem) + "\n" + _one_passage("", bio, organic=True)
    return _one_passage(lead, items, organic=not chem)


def _one_passage(lead: str, items: list[str], organic: bool = False) -> str:
    notes, rows, missing = [], [], False
    for item in items:
        name, _, rest = item.partition(" @ ")
        name = _split_name(name, notes)
        phi = _PHI_PART.search(rest)
        days = ""
        if phi:
            if phi.group(1):
                days = f", PHI {phi.group(1)} days{(' ' + phi.group(2).strip()) if phi.group(2).strip() else ''}"
            elif not organic:
                missing = True
            rest = rest[:phi.start()] + rest[phi.end():]
        elif not organic:
            missing = True
        cites = "".join(c for c in re.findall(r"\[\d+\]", rest) if c not in lead)
        checks = "".join(re.findall(r"\s*\{check[^}]*\}", rest))
        rest = re.sub(r"\s*(\[\d+\]|\{check[^}]*\})", "", rest).strip(" .,")
        dose, *segs = [x.strip() for x in rest.split(", ")]
        rows.append([name.strip(), dose, segs, days, checks, cites])
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault(tuple(sorted(_plain(x) for x in r[2])), []).append(r)
    parts = list(groups.values())
    if len(parts) > 1 and max(len(g) for g in parts) > 1:
        parts.sort(key=lambda g: -len(g))
        texts = [_spray_sentence(lead if i == 0 else "", g, organic, first=i == 0) for i, g in enumerate(parts)]
    else:
        texts = [_spray_sentence(lead, rows, organic)]
    text = " ".join(texts)
    if missing:
        text += " Where no PHI is given here, follow the waiting period on the product label."
    if notes:
        text += " (" + "; ".join(notes) + ")"
    return text


def _spray_sentence(lead: str, rows: list, organic: bool, first: bool = True) -> str:
    rows = [list(r[:2]) + [list(r[2])] + list(r[3:]) for r in rows]
    shared = []
    if len(rows) > 1:
        shared = [x for x in rows[0][2] if all(any(_plain(x) == _plain(y) for y in r[2]) for r in rows[1:])]
        for r in rows:
            r[2] = [y for y in r[2] if not any(_plain(y) == _plain(x) for x in shared)]
    if len(rows) > 1 and rows[0][5] and len({r[5] for r in rows}) == 1:
        lead = f"{lead.rstrip(':').rstrip()} {rows[0][5]}".strip()
        for r in rows:
            r[5] = ""
    per_acre = all(re.search(r"per\s+acre\b", r[1]) for r in rows)
    if per_acre:
        for r in rows:
            r[1] = re.sub(r"\s+per\s+acre\b", "", r[1], count=1)
    head = lead.rstrip(":").strip()
    cite = ""
    m = re.search(r"((?:\s*\[\d+\])+)$", head)
    if m:
        head, cite = head[:m.start()].rstrip(), m.group(1).strip()
    if not head:
        verb = ("Organic options: use" if organic else "Spray") if first else ("Or use" if organic else "Or spray")
        head = verb + (" one of the following" if len(rows) > 1 else "")
    if per_acre:
        head = re.sub(r"(litres?[^,:]*?)\s+per\s+acre", r"\1", head, count=1)
    if per_acre and "per acre" not in head:
        head = re.sub(r"^((?:For [^:]*: )?(?:Under [^,]*, )?(?:Organic options: )?(?:Or )?(?:spray|use|Spray|Use)"
                      r"(?: one of the following)?)", r"\1 per acre", head, count=1)
    for x in shared:
        if re.search(r"(?i)^(?:under )?organic", x):
            head = re.sub(r"^Organic options: u", "U", head)
            head = f"Under {re.sub(r'(?i)^under ', '', x)}, {head[0].lower()}{head[1:]}"
        elif re.search(r"(?i)litres?", x) and " litre" not in head:
            x = re.sub(r"(?i)\s+per\s+acre\b", "", x) if per_acre else x
            head += " in " + (x if "water" in x.lower() else re.sub(r"(?i)(litres?)", r"\1 of water", x, count=1))
        elif _plain(x) not in _plain(head):
            head += ", " + x
    parts = [", ".join([f"{r[0]} {r[1]}".strip()] + r[2]) + r[3] + r[4] + (" " + r[5] if r[5] else "") for r in rows]
    return f"{head}{(' ' + cite) if cite else ''}: " + "; ".join(parts) + "."


def _repeats(item: str, others: list[str]) -> bool:
    mine = _tokens(re.sub(r"\[\d+\]", "", item))
    return bool(mine) and any(len(mine & _tokens(o)) / len(mine) >= 0.85 and len(o) >= len(item)
                              for o in others if o is not item)




def _without_repeated_sentences(items: list[str]) -> list[str]:
    split = [[x.strip() for x in re.split(r"(?<=[.!?]|\])\s+(?=[A-Z])", item) if x.strip()] for item in items]
    seen: list[set] = []
    out = []
    for sentences in split:
        kept = []
        for sentence in sentences:
            mine = _tokens(re.sub(r"\[\d+\]", "", sentence))
            others = set().union(*seen) if seen else set()
            words = re.findall(r"[A-Za-z0-9.%-]+", re.sub(r"\[\d+\]", "", sentence))
            words = words[1:] if words and not re.search(r"\d|^[A-Z]{2,}$", words[0]) else words
            names = {w.lower().strip(".") for w in words if re.search(r"\d", w) or w[:1].isupper()}
            covered = all(re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", _plain(" ".join(
                s2 for s2 in out + kept))) for n in names) if names else False
            share = len(mine & others) / len(mine) if mine else 0
            if mine and len(mine) <= 12 and ((len(names) >= 2 and covered) or share >= 0.9):
                continue
            kept.append(sentence)
            seen.append(mine)
        if kept:
            out.append(" ".join(kept))
    return out


def as_passages(text: str) -> str:
    out = []
    for block in text.split("\n\n"):
        lines = block.split("\n")
        numbered = [x for x in lines[1:] if _ITEM_NUMBER.match(x)]
        if len(lines) < 2 or not numbered or re.search(r"(?i)stay safe|safety", lines[0]):
            out.append(block)
            continue
        prose, sprays, lead = [], [], ""
        for line in lines[1:]:
            item = _ITEM_NUMBER.sub("", line).strip()
            if not item:
                continue
            if " @ " in item:
                sprays.append(item)
            elif item.endswith(":") and not sprays:
                lead = item
            else:
                prose.append(item)
        prose = [x for i, x in enumerate(prose) if not _repeats(x, prose[:i] + prose[i + 1:])
                 or any(_repeats(y, [x]) for y in prose[:i])]
        prose = _without_repeated_sentences(list(dict.fromkeys(prose)))
        paragraphs, current = [], ""
        for item in prose:
            sentence = item if re.search(r"[.!?)\]}]$", item) else item + "."
            if current and len(current) + len(sentence) > 700:
                paragraphs.append(current)
                current = ""
            current = f"{current} {sentence}".strip()
        if current:
            paragraphs.append(current)
        if sprays:
            passage = _spray_passage(lead, sprays)
            if re.search(r"(?i)chemical", lines[0]):
                paragraphs = [passage] + paragraphs
            else:
                paragraphs.append(passage)
        out.append("\n".join([lines[0]] + paragraphs))
    return "\n\n".join(out)



_DOES_NOT = re.compile(r"(?i)^(.{3,40}?)\s+(?:does not|do not|is not|are not|provides?\b.*\bexcept|gives? no|has no)\b")


def _ruled_out(found: list[dict], question: str, crop: str) -> set[str]:
    names = topic_names(question, crop)
    subjects = set()
    for f in found:
        m = _DOES_NOT.match(f["text"].strip())
        if m and _about(f, names):
            subjects.add(_plain(m.group(1)))
    out = set()
    for f in found:
        if f["kind"] in ("caution", "identification", "damage", "symptom", "general"):
            continue
        text = _plain(f["text"])
        if any(sub in text for sub in subjects) and not _DOES_NOT.match(f["text"].strip()):
            out.add(f["id"])
    return out


def linked_tables(db, crop: str, question: str, cited: list[dict], structure: dict,
                  found: list[dict] | None = None) -> list[dict]:
    if not re.search(r"(?i)fertili|nutrient", structure.get("domain", "") + structure.get("sub_category", "")):
        return []
    names = set(agent._crop_names(crop) or agent._crop_names(question))
    for f in found or []:
        if not _other_crop(f, crop, question):
            names |= {w for w in re.findall(r"[a-z]{4,}", f["crop"].lower()) if w not in ("crop", "crops", "type")}
    docs = {c["document_id"]: c for c in cited if c.get("tier", "state") != "central"}
    out = []
    for doc_id, c in docs.items():
        for r in db.execute("SELECT page_number, text FROM pages WHERE document_id=? AND text LIKE ? AND text LIKE ?",
                            (doc_id, "%Fertilizer recommendations%", "%fertility categor%")):
            if any(re.search(rf"(?i)\b{re.escape(n)}\b", r["text"]) for n in names):
                out.append({"document_id": doc_id, "page": r["page_number"], "title": c.get("title", ""),
                            "tier": c.get("tier", "state")})
    return out


def spray_note_pages(db, found: list[dict]) -> list[dict]:
    out = []
    docs = {}
    for f in found:
        if f["kind"] == "spray" and f.get("product") and not f.get("water") and f.get("tier", "state") != "central":
            docs.setdefault(f["document_id"], (f.get("title", ""), set()))[1].add(f["page"])
    for doc_id, (title, pages) in docs.items():
        lo, hi = min(pages) - 3, max(pages) + 8
        for r in db.execute("SELECT page_number, text FROM pages WHERE document_id=? AND page_number BETWEEN ? AND ?",
                            (doc_id, lo, hi)):
            if re.search(r"(?i)litres? spray material per acre|spray technology", r["text"] or ""):
                out.append({"document_id": doc_id, "page": r["page_number"], "title": title, "tier": "state"})
                break
    return out


PRACTICE_KINDS = ("sowing_time", "spacing", "cultural", "caution", "rule", "biological")
_PRACTICE_PAGE = re.compile(r"(?i)sowing and spacing|time of sowing|sowing time|complete the sowing|"
                            r"excessive use of nitrogen|natural enem")


def practice_pages(db, found: list[dict], structure: dict) -> list[dict]:
    if not re.search(r"(?i)pest|disease|weed", structure.get("domain", "")):
        return []
    sprays = [f for f in found if f["kind"] == "spray" and f["product"] and f.get("tier", "state") != "central"]
    if not sprays:
        return []
    counts: dict[str, int] = {}
    for f in sprays:
        counts[f["document_id"]] = counts.get(f["document_id"], 0) + 1
    doc_id = max(counts, key=counts.get)
    mine = [f for f in sprays if f["document_id"] == doc_id]
    first, last = min(f["page"] for f in mine), max(f["page"] for f in mine)
    out = []
    for r in db.execute("SELECT page_number, text FROM pages WHERE document_id=? AND page_number BETWEEN ? AND ? "
                        "ORDER BY page_number DESC", (doc_id, max(first - 10, last - 16, 1), last + 3)):
        if _PRACTICE_PAGE.search(r["text"] or ""):
            out.append({"document_id": doc_id, "page": r["page_number"], "title": mine[0].get("title", ""),
                        "tier": "state"})
    return out[:4]


def _volume_notes(found: list[dict]) -> list[dict]:
    sprayed = {f["document_id"] for f in found if f["kind"] == "spray" and f.get("product") and not f.get("water")}
    return [f for f in found if f["document_id"] in sprayed and not f.get("product")
            and _SPRAY_VOLUME.search(f["text"]) and re.search(r"\d", f["text"])]


_GENERAL = {"insecticide", "fungicide", "herbicide", "pesticide", "chemical", "spray", "spraying", "subsequent", "control",
            "management", "complex", "pest", "insect", "disease", "weed", "general", "application", "use", "repeat", "all",
            "for", "in", "crop", "precaution", "resistance"}


def _general_topic(topic: str, names: list[list[str]]) -> bool:
    words = _tokens(topic) - _GENERAL
    return any(words <= {w.rstrip("s") for w in name} for name in names or [[]])


def _relative(topic: str, names: list[list[str]]) -> bool:
    words = _tokens(topic) - _GENERAL
    return any(len(name) > 1 and name[-1].rstrip("s") in words and not words <= {w.rstrip("s") for w in name}
               and not {w.rstrip("s") for w in name} <= words for name in names)


def _table_notes(found: list[dict], placed: set[str], names: list[list[str]]) -> list[dict]:
    pages = {(f["document_id"], f["page"]) for f in found if f["id"] in placed and writing.is_product(f)}
    return [f for f in found if f["kind"] in ("caution", "rule") and f["id"] not in placed
            and (f["document_id"], f["page"]) in pages and (
                not f["topic"] or _about(f, names) or _general_topic(f["topic"], names))
            and re.search(r"(?i)\b(?:do not|never|avoid|repeat)\b", f["text"])][:5]


def gap_pages(db, empty: list[str], cited: list[dict], state: str = "Punjab", per: int = 2) -> dict[str, list[dict]]:
    from . import retrieve
    lib = agent.Library(db, state, retrieve.Retriever(db))
    have = {(c["document_id"], c["page"]) for c in cited}
    out: dict[str, list[dict]] = {}
    for h in empty:
        found = []
        for scope in ("state", "central"):
            for r in lib.search_rows(h, scope=scope, limit=per):
                key = (r["document_id"], r["page"])
                if key not in have and not _MAJOR_USES.search(r["title"]):
                    have.add(key)
                    found.append({"document_id": r["document_id"], "page": r["page"], "title": r["title"],
                                  "tier": r["tier"]})
        out[h] = found
    return out


THIN = 3
GAP_HEADINGS = re.compile(r"(?i)identify|symptom|damage|biological|about ")


def _fill_gaps(client, db, question, crop, structure, cited, mine, plan, report, model):
    body = [h for h in headings_of(structure) if not re.search(r"(?i)stay safe|safety|conclusion", h)]
    used = {raw for raw, _, ids in report["sections"]
            if len(ids) >= (THIN if re.search(r"(?i)identify|symptom|damage", raw) else 1)}
    empty = {raw: shown for raw, shown in ((h, report_name(h, report)) for h in body)
             if raw not in used and GAP_HEADINGS.search(raw)}
    if not empty:
        return [], {}
    names = topic_names(question, crop)
    pages = gap_pages(db, list(empty.values()), cited)
    added, sections = [], {}
    start = len(mine)
    for raw, shown in empty.items():
        extra = load(client, db, pages.get(shown, []), model)
        crops = agent._crop_names(crop) or agent._crop_names(question)
        keep = [f for f in extra if _about({**f, "text": "", "applies_to": ""}, names)
                and not _other_crop(f, crop, question) and _heading_for(f, body) == raw
                and (f["tier"] != "central" or any(c in f["crop"].lower() for c in crops))]
        for f in keep:
            start += 1
            f["id"] = f"g{start}"
        added += keep
        if keep:
            sections[shown] = [f["id"] for f in keep]
    return added, sections


def report_name(raw: str, report: dict) -> str:
    return next((shown for r, shown, _ in report.get("all_sections", []) if r == raw), raw)


_POINTS_BACK = re.compile(r"(?i)(?:these|those|this) (?:insecticide|fungicide|herbicide|product|chemical)s?\b")


def _add(plan: dict, more: dict[str, list[str]]) -> dict:
    secs = dict(plan.get("sections") or {})
    for shown, ids in more.items():
        key = next((k for k in secs if _plain(k) == _plain(shown)), shown)
        secs[key] = list(secs.get(key) or []) + [i for i in ids if i not in (secs.get(key) or [])]
    return dict(plan, sections=secs)


def _waiting(db, question: str, crop: str, placed: list[dict], sources: list[dict]):
    lines = {f["id"]: f"{writing.product_name(f)} ({f['product']}) @ {f['dose']}. PHI: {{fill: PHI in days}}"
             for f in placed if writing.is_product(f)}
    cites = agent.phi_citations(db, crop, list(lines.values()), question)
    rows = []
    for c in cites:
        rows.append({**c, "n": len(sources) + len(rows) + 1, "text": c["quote"]})
    found = {}
    for i, line in lines.items():
        m = re.search(r"PHI: ([\d–-]+) days \[(\d+)\]", agent.fixed_phi(line, rows, crop))
        if m:
            found[i] = (m.group(1), int(m.group(2)))
    used = {n for _, n in found.values()}
    kept = [r for r in rows if r["n"] in used]
    renumber = {r["n"]: len(sources) + i for i, r in enumerate(kept, 1)}
    for r in kept:
        r["n"] = renumber[r["n"]]
    sources += kept
    return {i: (days, renumber[n]) for i, (days, n) in found.items()}


def _notes(ready: list[dict], table: dict[str, str]) -> str:
    names = " ".join(n for r in ready for n in r["names"])
    codes = list(dict.fromkeys(m for m in (_meaning(n, table) for r in ready for n in r["names"]) if m))
    out = []
    if any(r["kind"] == "spray" and not r["organic"] for r in ready):
        out.append("Where no waiting period before harvest (PHI) is given here, follow the product label.")
    if codes:
        out.append("(" + "; ".join(codes) + ")")
    return " ".join(out)


def draft(client, question: str, crop: str, cited: list[dict], structure: dict, db,
          model: str | None = None) -> tuple[str, list[dict], dict]:
    found = load(client, db, cited, model)
    extra = [c for c in linked_tables(db, crop, question, cited, structure, found) + spray_note_pages(db, found)
             if (c["document_id"], c["page"]) not in {(x["document_id"], x["page"]) for x in cited}]
    have = {(c["document_id"], c["page"]) for c in cited + extra}
    practice = [c for c in practice_pages(db, found, structure) if (c["document_id"], c["page"]) not in have]
    if extra or practice:
        only = {(c["document_id"], c["page"]) for c in practice}
        cited = cited + extra + practice
        found = [f for f in load(client, db, cited, model)
                 if (f["document_id"], f["page"]) not in only or f["kind"] in PRACTICE_KINDS]
    mine = [f for f in found if not _other_crop(f, crop, question)]
    mine = [f for f in mine if f["id"] not in _ruled_out(mine, question, crop)]
    plan = place(client, question, crop, mine, headings_of(structure), model) if mine else {}
    text, sources, report = compose(question, crop, mine, structure, plan)
    try:
        added, gap_sections = _fill_gaps(client, db, question, crop, structure, cited, mine, plan, report, model)
    except RuntimeError:
        added, gap_sections = [], {}
    chem = next((shown for raw, shown, _ in report.get("all_sections", []) if re.search(r"(?i)chemical", raw)), None)
    weeds = re.compile(r"(?i)weed|herbicid|emergence")
    notes = [f for f in _volume_notes(mine) if (weeds.search(question) or not weeds.search(" ".join(
        (f["topic"], f["applies_to"], f["text"], f["quote"])))) and not any(f["id"] in ids for _, _, ids in report["sections"])]
    notes = notes[:6] + _table_notes(mine, {i for _, _, ids in report["sections"] for i in ids},
                                     topic_names(question, crop))
    if added or (chem and notes):
        mine = mine + added
        plan = _add(plan, gap_sections)
        if chem and notes:
            plan = _add(plan, {chem: [f["id"] for f in notes]})
        text, sources, report = compose(question, crop, mine, structure, plan)
    report["gap_filled"] = gap_sections
    report["facts"] = len(found)
    by_id = {f["id"]: f for f in mine}
    table = agent.formulations()
    placed = [by_id[i] for _, _, ids in report["sections"] for i in ids]
    waiting = _waiting(db, question, crop, placed, sources)
    write_notes = {(s.get("subheading") or s.get("section") or "").strip(): s.get("write", "")
                   for s in structure.get("sections", [])}
    asked = " ".join([question, crop, *(agent._crop_names(crop) or agent._crop_names(question))])
    sections, n = [], 0
    for raw, shown, ids in report["sections"]:
        group = [by_id[i] for i in ids]
        ready = writing.ready_sentences(group, report["number"], lambda f: waiting.get(f["id"]), asked, _check_note)
        for r in ready:
            n += 1
            r["n"] = n
        done = {i for r in ready for i in r["ids"]}
        sections.append({"raw": raw, "shown": shown, "write": write_notes.get(raw, ""), "ready": ready,
                         "facts": [f for f in group if f["id"] not in done and not _POINTS_BACK.match(f["text"]) and not (
                             ready and f["kind"] == "spray" and f["product"] and not f["dose"])],
                         "ready_facts": [f for f in group if f["id"] in done]})
    written, issues = {}, []
    pest = next((v for k, v in (plan.get("fill") or {}).items() if isinstance(v, str)
                 and re.search(r"(?i)pest|insect|disease|weed", k)), "")
    local = local_names.local_for(re.sub(r"\s*\(.*$", "", pest), local_names.load())
    if sections:
        written, issues = writing.write(client, question, crop, sections, report["number"], structure.get("rules", []),
                                        answer_sop.model_answer(structure.get("id", 0)), model, asked=asked, local=local)
    report["issues"] = [{k: v for k, v in i.items() if k != "fact"} for i in issues]
    report["marks"] = [{k: f[k] for k in ("document_id", "page", "quote", "text", "product", "ingredient", "dose")}
                       for f in placed] + [
        {"document_id": s["document_id"], "page": s["page"], "quote": line, "text": line, "product": "",
         "ingredient": "", "dose": ""} for s in sources if s.get("text") for line in s["text"].splitlines()]
    if not written:
        return agent.with_fixed_lines(as_passages(text), structure), sources, report
    final = writing.finish(written, issues, sections, report["number"], _check_note)
    body = {_plain(h): lines for h, lines in final.items()}
    out = [*body.get("introduction", []), ""]
    sprays = any(_pesticide(f, table) for f in placed)
    made = [r for s in sections for r in s["ready"]]
    for raw, shown, ids in [(r, s, i) for r, s, i in report["order"]]:
        if re.search(r"(?i)stay safe|safety", raw):
            if sprays:
                out += [shown] + [f"{k}. {x}" for k, x in enumerate(SAFETY, 1)] + [""]
            continue
        lines = list(body.get(_plain("conclusion" if re.search(r"(?i)conclusion", raw) else shown), []))
        if not lines:
            if re.search(r"(?i)how to identify", raw) and not ids:
                out += [shown, "{fill: identification - the book pages used do not describe it}", ""]
            continue
        if re.search(r"(?i)how to identify", raw) and re.search(r"(?i)insect|pest", structure.get("domain", "")) \
                and not _LOOKS.search(" ".join(lines)):
            lines.append("{fill: what the eggs, larvae and adults look like - the book pages used do not describe them}")
        note = _notes([r for r in made if r["text"].split("\n")[0] in lines], table)
        out += [shown] + lines + ([note] if note else []) + [""]
    return agent.with_fixed_lines("\n".join(out).strip(), structure), sources, report


_LOOKS = re.compile(r"(?i)\b(?:white|brown|green\w*|black\w*|yellow\w*|pink(?! boll)|red\w*|gr[ea]y\w*|orange|colou?r\w*|"
                    r"hair\w*|stripe\w*|mm|cm)\b")
_REF = re.compile(r"\[(\d+)\]")


def marks(answer: str, places: dict[int, tuple[str, int]], facts: list[dict]) -> list[str]:
    out = []
    for m in _REF.finditer(answer):
        where = places.get(int(m.group(1)))
        here = [f for f in facts if (f["document_id"], f["page"]) == where]
        line_at = answer.rfind("\n", 0, m.start()) + 1
        line_end = answer.find("\n", m.end())
        line = answer[line_at:line_end if line_end >= 0 else len(answer)]
        if line.endswith(":"):
            items = re.match(r"(?:\n• [^\n]*)+", answer[line_end:]) if line_end >= 0 else None
            line += items.group(0) if items else ""
        at = m.start() - line_at
        registered = [f for f in here if highlight.REGISTERED.match(f["quote"])]
        if registered:
            start = max(line.rfind(";", 0, line.rfind("(", 0, at)), line.rfind("]:", 0, at) + 1, 0)
            part = line[start:at]
            days = re.search(r"PHI ([\d–-]+) days\s*$", part)
            rows = [f for f in registered if agent._named_on(highlight.REGISTERED.match(f["quote"])["product"], part)]
            exact = [f for f in rows if days and _NUM.findall(f["quote"].rpartition("=")[2])
                     and [str(int(x)) for x in re.findall(r"\d+", f["quote"].rpartition("=")[2])]
                     == [str(int(x)) for x in re.findall(r"\d+", days.group(1))]]
            out.append("\n".join(f["quote"] for f in (exact or rows or registered)))
            continue
        run = re.search(r"(?:\[\d+\])*$", line[:at]).start()
        start = max((e.end() for e in _REF.finditer(line[:run])), default=0)
        end = len(line) if re.match(r"(?:\[\d+\])*:", line[at + len(m.group(0)):]) else at
        sentence = line[start:end]
        words, numbers = _tokens(_REF.sub("", sentence)), set(_NUM.findall(_REF.sub("", sentence)))
        scored = []
        for f in here:
            mine = _tokens(f["text"])
            share = len(mine & words) / len(mine) if mine else 0
            name = f["ingredient"] or f["product"]
            if name and f["dose"] and _plain(re.sub(r"\*|\d[\d.]*\s*%.*$", "", name)).strip() in _plain(sentence) \
                    and set(_NUM.findall(f["dose"])) <= numbers:
                share = max(share, 0.9)
            scored.append((share, f["quote"]))
        top = max((x for x, _ in scored), default=0)
        picked = [q for x, q in scored if x >= 0.6 or (x == top and x > 0.15) or (x >= 0.45 and x >= top - 0.1)]
        out.append("\n".join(dict.fromkeys(picked or [q for _, q in scored[:3]])))
    return out


def onto(text: str, sources: list[dict], given: list[tuple[str, int]]) -> tuple[str, list[dict]]:
    where = {key: n for n, key in enumerate(given, 1)}
    added, number = [], {}
    for s in sources:
        key = (s.get("document_id", ""), s["page"])
        if key not in where:
            where[key] = len(given) + len(added) + 1
            added.append({k: s.get(k, "") for k in ("document_id", "title", "tier", "page", "quote")})
        number[s["n"]] = where[key]
    return re.sub(r"\[(\d+)\]", lambda m: f"[{number.get(int(m.group(1)), m.group(1))}]", text), added


def sheet(doc_id: str, pages: list[int]) -> str:
    out = ["| Page | # | Type | Topic | Product | Dose | Fact | Flags | Keep/Fix/Drop |", "|---|---|---|---|---|---|---|---|---|"]
    for page in pages:
        path = _page_path(doc_id, page)
        if not path.is_file():
            continue
        for i, f in enumerate(json.loads(path.read_text(encoding="utf-8"))["facts"], 1):
            cells = [str(page), str(i), f["kind"], f["topic"], f["product"], f"{f['dose']} {f['basis']}".strip(),
                     f["text"], "; ".join(f.get("flags", [])), f.get("review", "")]
            out.append("| " + " | ".join(c.replace("|", "/").replace("\n", " ") for c in cells) + " |")
    return "\n".join(out) + "\n"


def _pages_arg(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main(argv: list[str]) -> None:
    command, doc_id, spec = argv[:3]
    db = sqlite3.connect(config.DB_PATH)
    db.row_factory = sqlite3.Row
    pages = _pages_arg(spec)
    if command == "sheet":
        print(sheet(doc_id, pages))
        return
    title = (db.execute("SELECT title FROM documents WHERE id=?", (doc_id,)).fetchone() or [""])[0]
    found = load(agent._client(), db, [{"document_id": doc_id, "page": p, "title": title} for p in pages])
    print(len(found), "facts,", sum(bool(f.get("flags")) for f in found), "flagged")


if __name__ == "__main__":
    main(sys.argv[1:])
