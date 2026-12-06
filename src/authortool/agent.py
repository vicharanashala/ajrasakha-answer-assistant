from __future__ import annotations

import functools
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from . import answer_sop, config, local_names, parse, retrieve

BASE_URL = os.getenv("AGENT_BASE_URL", "https://api.minimax.io/anthropic")
MODEL = os.getenv("AGENT_MODEL", "MiniMax-M3.1-Flash")
KEY_ENV = os.getenv("AGENT_API_KEY_ENV", "MINIMAX_API_KEY")
EFFORT = os.getenv("AGENT_EFFORT", "medium")
MAX_STEPS = int(os.getenv("AGENT_MAX_STEPS", "14"))
STATUSES = ("approved", "provisional", "staged")
SEARCH_MODE = os.getenv("AGENT_SEARCH_MODE", "")

SYSTEM = """You are a research assistant for agricultural experts who answer farmers' questions. You find the \
exact page of the library's Package of Practices books that answers the question, the way an expert would: \
open the right book for the question's state and crop, use its contents to go to the crop chapter and the \
right section, read the pages, and cite the page that actually answers the question.

How to work:
- Start with list_books (pass the crop). The question's state books come first. Then read the contents of \
the book that covers the crop and season.
- Farmers use local names in their own language (for example Punjabi "peeli kungi" = yellow rust, Hindi \
"tela" = aphid/jassid). Translate them into the technical terms a Package of Practices uses before searching. \
If unsure, call lookup_local_name; trust only entries whose region matches the question's state or region \
(or that are pan-India); a word from another region can mean something else. If still unsure, search the \
likely candidates.
- Search with several phrasings; restrict search to a book and page range when you know the chapter.
- Find every source an expert would cite, not just the first one. After the state's main book, also check \
the state's other documents for the crop, and search with scope "central" (national documents such as \
ICAR). Open the pages that look relevant; do not judge a document by its title.
- For a question on controlling a pest, disease or weed, the expert's answer also needs: how to identify it \
and the damage it causes (from the state's books; if they have none, from a central document), and the \
spray water volume per acre for the crop (often in a general note on spraying in the crop chapter, not next \
to the product). Find and cite those pages too, marked "related" when they do not give the control itself.
- A page often covers several pests or diseases one after another. Quote only the lines written for the \
asked one.
- Always open_page a page and read it before citing it. Quote the exact words from that page that answer \
the question.
- Use only the library. Add nothing from general knowledge. Be efficient: at most about 16 tool calls.

Before give_answer, check every page you cite against the question:
  1. Same crop as the question?
  2. Same specific thing the question names (pest, disease, weed, product, chemical, variety, nutrient, \
practice)? A local name counts if it clearly means the same thing. A similar name, a related one, or the \
same problem in another crop does NOT count.
  3. Does the page give what is asked (control, dose, timing, symptoms, varieties...), not just mention it? \
A page that only says to spray "the recommended fungicides" without naming the product or the dose does \
not give a control recommendation.
  4. When the farmer names a specific form, stage or part (neck blast, leaf blast, nodal blast; nursery vs \
transplanted; basmati vs other rice), does the page name or describe THAT form (e.g. "neck of the panicle", \
"ear emergence")? A page about the disease in general that never mentions the asked form is "related".
Mark a page "direct" only if all of these are yes; otherwise "related".
Order the citations: the state's direct pages first, then central direct pages, then related pages.

Then choose the status:
- "found": at least one page is direct. Cite direct pages first, best first.
- "related_only": no page answers it directly, but the books have something an expert would want to see \
(general advice for that crop, the same problem in another crop, the variety listed as not recommended...). \
Cite those pages and say in reason what is missing.
- "not_in_books": nothing in the books is relevant. Say what you searched."""

TOOLS = [
    {"name": "list_books", "description": "List the current books for the question's state (id, title, crops, "
     "PDF pages), those covering the given crop first. Central books are reached with search scope 'central'.",
     "input_schema": {"type": "object", "properties": {"crop": {"type": "string"}}}},
    {"name": "contents", "description": "The book's own table of contents (or, if it has none, an outline of its "
     "headings with PDF pages), and the offset from printed to PDF page numbers.",
     "input_schema": {"type": "object", "properties": {"book": {"type": "string"}}, "required": ["book"]}},
    {"name": "search", "description": "Search passages. Returns book, PDF page, heading and a snippet. Restrict to "
     "one book and a PDF page range like '22-27'. scope 'state' (default) = the state's books; 'central' = "
     "national documents.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string"}, "book": {"type": "string"},
         "pages": {"type": "string", "description": "PDF page range, e.g. '22-27'"},
         "scope": {"type": "string", "enum": ["state", "central"]}}, "required": ["query"]}},
    {"name": "open_page", "description": "Full text of one PDF page of a book.",
     "input_schema": {"type": "object", "properties": {"book": {"type": "string"}, "page": {"type": "integer"}},
                      "required": ["book", "page"]}},
    {"name": "lookup_local_name", "description": "Look up a farmer's local word for a pest, disease, weed, "
     "chemical or practice. Returns standard names with the region each local name is used in (unchecked list).",
     "input_schema": {"type": "object", "properties": {"term": {"type": "string"}}, "required": ["term"]}},
    {"name": "give_answer", "description": "Finish. status 'found' (a page answers it directly), "
     "'related_only' (only related pages) or 'not_in_books' (nothing relevant), with citations best first.",
     "input_schema": {"type": "object", "properties": {
         "asked": {"type": "string", "description": "crop + the specific thing asked + what is wanted, "
                   "e.g. 'wheat; Phalaris minor; herbicide and dose'"},
         "status": {"type": "string", "enum": ["found", "related_only", "not_in_books"]},
         "citations": {"type": "array", "items": {"type": "object", "properties": {
             "book": {"type": "string"}, "page": {"type": "integer"},
             "quote": {"type": "string", "description": "exact words from the page"},
             "covers": {"type": "string", "description": "crop + specific thing this page covers"},
             "match": {"type": "string", "enum": ["direct", "related"]}},
             "required": ["book", "page", "quote", "covers", "match"]}},
         "reason": {"type": "string"}}, "required": ["asked", "status"]}},
]
TOOL_NAMES = {"list_books", "contents", "search", "open_page", "lookup_local_name"}


def _norm(t: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (t or "").lower()))


@functools.lru_cache(maxsize=512)
def _reading_text(path: str, mtime: float, page: int) -> str | None:
    return parse.reading_text(Path(path), page)


def page_text(db, doc_id: str, page: int, files_dir: Path | None = None) -> str:
    r = db.execute("SELECT text FROM pages WHERE document_id=? AND page_number=?", (doc_id, page)).fetchone()
    stored = r["text"] if r else ""
    path = Path(files_dir or config.FILES) / f"{doc_id}.pdf"
    if not stored or not path.is_file():
        return stored
    return _reading_text(str(path), path.stat().st_mtime, page) or stored


def quote_on_page(quote: str, page_text: str) -> bool:
    page = _norm(page_text)
    parts = [_norm(p) for p in re.split(r"\.{3,}|…", quote or "")]
    parts = [p for p in parts if len(p.split()) >= 3] or [p for p in parts if p]
    return bool(parts) and all(p[:120] in page for p in parts)


class Library:

    def __init__(self, db, state: str, retriever: retrieve.Retriever, names: list[dict] | None = None):
        self.db, self.state, self.retriever = db, state, retriever
        self.names = local_names.load() if names is None else names
        rows = db.execute("""SELECT d.id, d.title, d.page_count, d.tier, d.state FROM documents d
                             WHERE d.superseded_by IS NULL AND d.status IN ('approved','provisional','staged')
                               AND (d.tier='central' OR d.state=? OR EXISTS (SELECT 1 FROM placements p
                                    WHERE p.document_id=d.id AND lower(p.state)=lower(?)))
                             ORDER BY d.title""", (state, state)).fetchall()
        self.books = {r["id"][:8]: dict(r) for r in rows}
        for b in self.books.values():
            b["crops"] = sorted({c["crop"] for c in db.execute(
                "SELECT crop FROM placements WHERE document_id=? AND crop<>''", (b["id"],))})
        self.opened: set[tuple[str, int]] = set()

    def _book(self, ref: str) -> dict | None:
        ref = str(ref or "").strip()
        for key in [ref[:8]] + re.findall(r"\b[0-9a-f]{8}\b", ref.lower()):
            if key in self.books:
                return self.books[key]
        low = ref.lower()
        return next((b for b in self.books.values() if low and (low in b["title"].lower() or b["title"].lower() in low)), None)

    def page_text(self, doc_id: str, page: int) -> str:
        return page_text(self.db, doc_id, page)

    def list_books(self, crop: str = "", limit: int = 40) -> str:
        state = [b for b in self.books.values() if b["tier"] != "central"]
        want = set(re.findall(r"[a-z]+", crop.casefold()))

        def covers(b):
            text = " ".join(b["crops"] + [b["title"]]).casefold()
            return bool(want) and bool(want & set(re.findall(r"[a-z]+", text)))
        state.sort(key=lambda b: (not covers(b), not b["crops"] == [], b["title"]))
        rows = [{"book": b["id"][:8], "title": b["title"], "crops": ", ".join(b["crops"][:8]) or "general",
                 "pdf_pages": b["page_count"]} for b in state[:limit]]
        central = sum(b["tier"] == "central" for b in self.books.values())
        more = f" ({len(state) - limit} more not shown)" if len(state) > limit else ""
        return json.dumps(rows, ensure_ascii=False) + f"\n{len(state)} state books{more}; {central} central books (search scope 'central')."

    def contents(self, book: str) -> str:
        b = self._book(book)
        if not b:
            return "Unknown book. Use list_books."
        pages = [p for p in range(1, min(12, b["page_count"]) + 1) if "content" in self.page_text(b["id"], p).lower()[:400]]
        text = "\n".join(f"[PDF page {p}]\n{self.page_text(b['id'], p)}" for p in pages[:3])
        if not text:
            text = "No contents page found. Outline of the book's headings:\n" + self.outline(b)
        return f"{text}\n\nPrinted page N is PDF page N + {self._offset(b)} (approximately)."

    def outline(self, b: dict, limit: int = 120) -> str:
        seen, lines = set(), []
        for r in self.db.execute("SELECT page_number, context FROM passages WHERE document_id=? ORDER BY page_number, ordinal",
                                 (b["id"],)):
            head = (r["context"] or "").split("|")[-1].strip()
            if head and head.casefold() not in seen and len(head) < 90:
                seen.add(head.casefold())
                lines.append(f"p{r['page_number']}: {head}")
        if len(lines) > limit:
            step = len(lines) / limit
            lines = [lines[int(i * step)] for i in range(limit)]
        return "\n".join(lines) or "(no headings found)"

    def _offset(self, b: dict) -> int:
        diffs = Counter()
        for p in range(1, b["page_count"] + 1, 3):
            m = re.match(r"\s*(\d{1,3})\s", self.page_text(b["id"], p))
            if m:
                diffs[p - int(m.group(1))] += 1
        return diffs.most_common(1)[0][0] if diffs else 0

    def search(self, query: str, book: str | None = None, pages: str | None = None, scope: str = "state") -> str:
        rows = [{k: v for k, v in r.items() if k not in ("document_id", "tier")}
                for r in self.search_rows(query, book, pages, scope)]
        return json.dumps(rows, ensure_ascii=False) if rows else "No results."

    def search_rows(self, query: str, book: str | None = None, pages: str | None = None, scope: str = "state",
                    limit: int = 8) -> list[dict]:
        mode =SEARCH_MODE or ("hybrid" if self.retriever.encoder is not None else "lexical")
        b = self._book(book) if book else None
        tier = b["tier"] if b else ("central" if scope == "central" else "state")
        out = self.retriever.search(query, self.state, "", statuses=STATUSES, limit=60, mode=mode,
                                    per_document=60, only=[b["id"]] if b else None, tiers=(tier,))
        hits = out[tier]
        m = re.match(r"\s*(\d+)\s*-\s*(\d+)", pages or "")
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            hits = [h for h in hits if lo <= h["page"] <= hi]
        seen, rows = set(), []
        for h in hits:
            key = (h["document_id"], h["page"])
            if key in seen:
                continue
            seen.add(key)
            ctx = self.db.execute("SELECT context, text FROM passages WHERE id=?", (h["passage_id"],)).fetchone()
            rows.append({"book": h["document_id"][:8], "title": h["title"][:60], "page": h["page"],
                         "heading": (ctx["context"] if ctx else "").split("|")[-1].strip()[:80],
                         "snippet": " ".join((ctx["text"] if ctx else h.get("excerpt", "")).split())[:300]})
            rows[-1].update({"document_id": h["document_id"], "tier": tier})
            if len(rows) == limit:
                break
        return rows

    def open_page(self, book: str, page: int) -> str:
        b = self._book(book)
        if not b:
            return "Unknown book. Use list_books or a book id from search."
        text = self.page_text(b["id"], int(page))
        if not text:
            return f"No page {page} (book has {b['page_count']} pages)."
        self.opened.add((b["id"], int(page)))
        return " ".join(text.split())[:7000]

    def lookup_local_name(self, term: str) -> str:
        hits = local_names.lookup(term, self.names)
        rows = [{"standard_name": e["standard_name"], "type": e["type"], "local_name": e["local_name"],
                 "region": e["region"] or "unspecified"} for e in hits]
        return json.dumps(rows, ensure_ascii=False) if rows else "No entry for this word."


DRAFT_SYSTEM = """You write the answer an agricultural expert sends to a farmer, using ONLY the source pages given, in the \
answer structure (SOP) given. Rules:

Structure
- Follow the structure's sections in order. Use each section's heading with its placeholders filled in \
([Crop], [Pest], [Disease] ...); the Introduction has no heading. Under each heading write short numbered \
points as the section's "write" note says. Obey each section's rule/gate: leave a section out when its gate \
does not apply (e.g. "only when a chemical is given", "if applicable") or the sources say nothing for it.
- Identification of a named pest, disease or weed (its look and the symptoms or damage) always stays in: if \
the sources say nothing for it, write one line under its heading, {fill: <what is needed>}, for the expert to \
complete. Any other section the sources say nothing about is left out: no {fill} line for it. Never write \
sentences like "the sources do not provide ..." in the answer.
- Safety precautions, the conclusion and the closing line are written in the structure's standard wording \
even without a source.
- Follow the domain rules (decision point / ETL ladder, control order, local-name first line, the product \
and dose format).
- Say each recommendation once. Do not repeat a point in another section or in other words.
- When a section has no heading given, write a short heading in the question's own terms (for example \
"Chemical control of dila (motha) in maize"), never the structure's generic section name or its list of \
options in brackets. Leave out sections that do not fit the question (for example classifying the crop when \
the crop is already named). When the source gives cultural, mechanical and chemical control separately, keep \
them as separate sections.

Only what the source says, for exactly this case
- Every fact comes from the source pages. Add nothing from general knowledge.
- A page often covers several pests, diseases or cropping systems one after another. Use a line only if the \
source writes it for the same pest or disease, the same crop and, when the source names one, the same \
cropping system, variety type, season or stage as the question. Read the heading the line sits under. A \
practice the source gives for another pest or disease on the same page (for example drainage for stalk rot, \
bund cleaning for sheath blight) must not appear in this answer.
- Keep every recommendation tied to its condition (variety or type such as basmati, soil, stage, season, \
cropping system such as cotton-wheat vs cotton-raya). Give each with its condition; never apply one to the \
other. Keep corrective advice corrective: if the source says "if leaves turn red, spray ...", do not turn it \
into a routine spray.
- Keep the source's meaning exactly. If the source says a practice applies to one method (for example \
evening irrigation in general), do not move it to another (for example sprinkler only).
- Leave out advice written for another state or region than the farmer's (e.g. "for Kashmir conditions").
- Do not add reasons, conclusions or advice the source does not state (for example "so the spray must go on \
before flowering", or rotating product groups when the source does not say so).
- A practice the source gives for one purpose (seed production plots, fodder crop, nursery, a sowing method \
such as Happy Seeder) applies only to that purpose; say the purpose, and never present it as general advice.
- When the source lists what the question asks for (varieties and their characteristics, symptoms, every row \
of a table for the asked crop), give every item and every detail the source gives (for example plant height, \
plant and cob or grain appearance, maturity, yield, resistance), not a selection.
- When the farmer describes a symptom without naming its cause, cover each pest or disease the state's books \
give for that symptom, each with its own identification and control.

Tables
- Tables in the sources come as "Table columns" and "Table row" lines, and every value is labelled with its \
column. Take each number from its labelled column only, for the row (crop, variety, soil, sowing date) the \
question is about. A column whose name starts with "or" is an alternative to the column before it (for \
example DAP or superphosphate): give it as an alternative, not as an extra fertilizer. "#", "##" and "*" \
point to the note under the table: use that note's text. "-" means none.
- Give all the rows the question needs (for example every sowing date in an irrigation table), as numbered \
points, one per row, with the row's condition first.

Which source wins
- The state's latest Package of Practices comes first. When it gives a recommendation on a point (product, \
dose, fertilizer split, timing), do not add a different version of that point from an older edition, a \
magazine or a central document. Use other state documents and central documents only for what the state's \
Package of Practices does not cover (identification, damage, PHI and similar), and say the point comes from \
a central document.
- If two sources disagree, follow the state's latest Package of Practices and do not give the other version.
- Magazine articles (such as Progressive Farming), crop advisories and older documents are used only for a \
point the latest Package of Practices does not cover at all. A central document written for another region \
(for example Jammu and Kashmir, Uttar Pradesh or the eastern region), or not written for this crop, is never \
used.

Control sections (pests, diseases, weeds)
- Cultural and mechanical control: sowing time, variety, spacing, fertilizer and irrigation management, \
field sanitation, removing or destroying damaged parts and residues, crop rotation, intercrops, border or \
trap crops, hand picking, light traps, pheromone traps for monitoring or mass trapping.
- Biological control: living natural enemies and microbial products only: parasitoids (e.g. Trichogramma), \
predators, Bacillus thuringiensis (Bt) sprays, Beauveria, Metarhizium, Trichoderma, Pseudomonas, NPV, and \
conserving natural enemies. Bt sprays always go here, never under chemical control. Pheromone traps, \
intercrops and border crops never go here.
- Chemical control: synthetic pesticides only.

Products and doses
- Copy product names and doses exactly as the source gives them. Write a per-acre dose only when the source \
gives a per-acre (or per-hectare) quantity. When the source gives only a concentration (for example a 2% \
spray), write the concentration and the water volume; never work out a per-acre amount yourself. When the \
source's dose is already per acre, do not repeat it in brackets.
- Every spray states its water volume per acre. If the product line has none, use the spray water volume the \
sources give for that crop (often in a general note on the crop's spraying); if no source gives it, write \
{fill: water volume per acre}.
- Formulation abbreviations: expand them only with the meanings in "Formulation meanings" below, exactly as \
written there.
- In the product format, leave out parts the source does not give (repeat interval, number of sprays, % of \
active ingredient) instead of writing blanks.
- Placeholders inside control points: only for the ETL / decision value and the PHI of a chemical when the \
sources do not give them, written as {fill: PHI in days} or {fill: ETL}. Never invent them. No PHI for \
bio-agents or home-made sprays.

Wording
- After each fact put its source number in square brackets, e.g. [1]. The safety points, conclusion and \
closing line are the structure's standard wording and need no source number.
- Local-name first line: only when the farmer's question itself uses a local name. Map the farmer's word to \
the name the source uses (for example "Deela is the weed called dila or motha in the Package of Practices"), \
then use the source's name everywhere else in the answer. Write in English letters. Never add a local name \
the farmer did not use, never write in another script.
- Plain simple English. Plain text only: headings on their own line, no bold, no "#", no markdown. No \
preamble."""
DRAFT_EFFORT = os.getenv("AGENT_DRAFT_EFFORT", "low")
DRAFT_MODEL = os.getenv("AGENT_DRAFT_MODEL", MODEL)
CHECK_DRAFT = os.getenv("AGENT_CHECK_DRAFT", "1") != "0"

CHECK_SYSTEM = """You check a draft answer for a farmer against its numbered source pages, then return the \
corrected answer. Go through the draft point by point and fix these faults:
1. The point is not in the source it cites. Remove it, or correct it to what the source says.
2. The source gives it for a different pest, disease, weed, crop, cropping system, variety type, stage or \
season than the question (for example a practice listed under another disease on the same page). Remove it.
3. A different version of a point from an older edition, magazine or central document, where the state's \
latest Package of Practices already gives that point. Keep only the state's latest version.
4. Wrong section: pheromone traps, light traps, intercrops, border or trap crops belong under cultural or \
mechanical control; Bacillus thuringiensis (Bt) sprays and other living bio-agents belong under biological \
control, never under chemical control. Move the point.
5. A per-acre amount the source does not give (worked out from a % or per-litre rate). Keep the source's \
figure instead.
6. A point repeated, or a sentence saying the sources do not provide something. Remove the repeat; replace \
such a sentence with {fill: <what is needed>} only under an identification heading; otherwise remove it, and remove a section that holds only a {fill} line unless it is identification.
7. A number taken from the wrong table column or row. Sources give tables as "Table columns" and "Table \
row" lines with every value labelled: check each dose, quantity and interval against its label and correct \
it. A column starting with "or" is an alternative to the one before it, not an extra product.
8. A reason, conclusion or piece of advice the source does not state (for example "so spray before \
flowering", or rotating product groups when the source does not say so). Remove it.
9. A practice the source gives only for a purpose (seed production plots, fodder crop, nursery, a sowing \
method) presented as general advice. Add the purpose, or remove it if the question is about something else.
10. A point from a magazine, advisory or central document where the latest Package of Practices covers that \
point, or from a central document written for another region or another crop. Remove it.
Keep the source-backed cautions (products to avoid, what a variety or Bt trait does not protect against): \
they are part of the answer.
Keep everything else exactly as written: the headings, their order, the numbering style, the source numbers, \
the {fill: ...} placeholders, the safety points, conclusion and closing line. Do not add new facts. \
Reply with the corrected answer only, as plain text, with no comments before or after it."""


def formulations() -> dict[str, str]:
    try:
        with open(config.FORMULATIONS, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def formulation_meanings(text: str, table: dict[str, str] | None = None) -> str:
    table = formulations() if table is None else table
    found = [code for code in table if re.search(rf"\d\s*%?\s*{code}\b", text)]
    return "\n".join(f"{code} = {table[code]}" for code in sorted(found))

PICK_SYSTEM = """Classify a farmer's question into the one answer structure that fits it best.
- Decide what the farmer mainly wants (identify a problem, its cause, control it, a dose, a variety, a price, \
a scheme...), then the domain, then the sub-category. "(use when: ...)" notes tell similar ones apart.
- Translate local names first (e.g. peeli kungi = yellow rust, a fungal disease; bona rog = dwarf disease, \
a viral disease; gobh di sundi = stem borer, an insect). A disease's type decides the structure: viral or \
bacterial diseases are not fungal.
- If the farmer names the disease or pest and asks how to control it, use the control structure, not the \
identification one.
Reply with "ID <number>" only."""
FALLBACK_STRUCTURE = {"id": 0, "domain": "General", "category": "", "sub_category": "General answer", "rules": [],
                      "detailed": False, "sections": [{"section": s} for s in (
                          "Introduction", "Recommendation from the sources", "Precautions", "Conclusion")]}


def pick_structure(client, question: str, crop: str, structures: list[dict], model: str | None = None) -> dict:
    if not structures:
        return FALLBACK_STRUCTURE
    resp = _call(client, model=model or DRAFT_MODEL, max_tokens=2000, system=PICK_SYSTEM,
                 messages=[{"role": "user", "content": f"Structures:\n{answer_sop.menu(structures)}\n\n"
                                                       f"Question: {question}\nCrop: {crop or 'not stated'}"}],
                 extra_body={"output_config": {"effort": DRAFT_EFFORT}})
    text = "".join(b.text for b in resp.content if b.type == "text")
    by_id = {s["id"]: s for s in structures}
    for n in re.findall(r"ID\s*(\d+)", text) + re.findall(r"\d+", text):
        if int(n) in by_id:
            s = by_id[int(n)]
            return s if s["sections"] else {**s, "sections": FALLBACK_STRUCTURE["sections"]}
    return FALLBACK_STRUCTURE


def draft(client, question: str, crop: str, pages: list[dict], state: str = "", model: str | None = None,
          structure: dict | None = None) -> str:
    body = "\n\n".join(f"[{p['n']}] {p['title']} ({'central document' if p['tier'] == 'central' else 'state book'}), "
                       f"PDF page {p['page']}\n{p['text'][:9000]}" for p in pages)
    where = f"\nFarmer's state: {state}" if state and state != "Other" else ""
    s = structure or FALLBACK_STRUCTURE
    sop = answer_sop.render(s)
    forms = formulation_meanings(body)
    forms = f"\n\nFormulation meanings:\n{forms}" if forms else ""
    task = f"Question: {question}\nCrop: {crop or 'not stated'}{where}\n\nSources:\n{body}"
    messages = [{"role": "user", "content": f"Answer structure:\n{sop}\n\n{task}{forms}"}]
    answer = ""
    for attempt in range(2):
        resp = _call(client, model=model or DRAFT_MODEL, max_tokens=8000, system=DRAFT_SYSTEM, messages=messages,
                     extra_body={"output_config": {"effort": DRAFT_EFFORT}})
        answer = "".join(b.text for b in resp.content if b.type == "text").strip()
        missing = missing_headings(answer, s)
        if attempt or not missing:
            break
        messages += [{"role": "assistant", "content": resp.content},
                     {"role": "user", "content": "These headings from the answer structure are missing or reworded:\n"
                      + "\n".join(f"- {h}" for h in missing) + "\nRewrite the same answer using the structure's "
                      "heading wording exactly (placeholders filled in), each heading on its own line before its "
                      "points. Leave a section out only if its gate says so or the sources say nothing for it."}]
    if CHECK_DRAFT and answer:
        answer = check_draft(client, answer, task, s, model=model)
    return with_fixed_lines(answer, s)


def with_fixed_lines(answer: str, structure: dict) -> str:
    for sec in structure.get("sections", []):
        line = (sec.get("write") or "").strip()
        if (sec.get("subheading") or "").startswith("(fixed") and line and line[:60].lower() not in answer.lower():
            answer = f"{answer.rstrip()}\n\n{line}"
    return answer


def check_draft(client, answer: str, task: str, structure: dict, model: str | None = None) -> str:
    resp = _call(client, model=model or DRAFT_MODEL, max_tokens=8000, system=CHECK_SYSTEM,
                 messages=[{"role": "user", "content": f"{task}\n\nDraft answer:\n{answer}"}],
                 extra_body={"output_config": {"effort": DRAFT_EFFORT}})
    checked = "".join(b.text for b in resp.content if b.type == "text").strip()
    lost_headings = len(missing_headings(checked, structure)) > len(missing_headings(answer, structure))
    if len(checked) < 0.5 * len(answer) or lost_headings:
        return answer
    return checked


def expected_headings(structure: dict) -> list[str]:
    return [h for sec in structure.get("sections", []) if (h := (sec.get("subheading") or "").strip())
            and not h.startswith("(")]


def _fixed_words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", re.sub(r"\[[^\]]*\]", " ", text.lower()))


def missing_headings(answer: str, structure: dict) -> list[str]:
    lines = [set(re.findall(r"[a-z]+", ln.lower())) for ln in answer.splitlines() if 0 < len(ln.strip()) < 140]
    missing = []
    for sec in structure.get("sections", []):
        h = (sec.get("subheading") or "").strip()
        words = _fixed_words(h)
        if not words or h.startswith("("):
            continue
        if not any(sum(w in ln for w in words) >= 0.75 * len(words) for ln in lines):
            gate = (sec.get("gate") or sec.get("rule") or "").lower()
            if not re.search(r"if applicable|only when|only if|when several|optional", gate):
                missing.append(h)
    return missing


def _client():
    key = os.getenv(KEY_ENV)
    if not key:
        raise RuntimeError(f"Set {KEY_ENV} in the environment")
    try:
        import anthropic
    except ImportError:
        raise RuntimeError("pip install anthropic (the agent's model client)") from None
    return anthropic.Anthropic(base_url=BASE_URL, api_key=key, max_retries=3, timeout=180)


TRANSIENT = {"APIConnectionError", "APITimeoutError", "InternalServerError", "RateLimitError", "OverloadedError"}
RETRY_WAITS = (5, 15, 30)


def _call(client, **kwargs):
    for wait in RETRY_WAITS + (None,):
        try:
            return client.messages.create(**kwargs)
        except Exception as err:
            if wait is None or type(err).__name__ not in TRANSIENT:
                raise
            time.sleep(wait)


def research(db, retriever: retrieve.Retriever, question: str, state: str, crop: str = "", domain: str = "",
             client=None, on_step=None) -> dict:
    client = client or _client()
    lib = Library(db, state, retriever)
    context = "\n".join(x for x in [f"State: {state}", crop and f"Crop: {crop}", domain and f"Topic area: {domain}"] if x)
    messages = [{"role": "user", "content": f"Question: {question}\n{context}"}]
    trace, usage, started, final = [], Counter(), time.perf_counter(), None
    nudged_central = False
    for step in range(MAX_STEPS + 2):
        if step >= MAX_STEPS:
            nudge = ("Step limit reached. Call give_answer now with the best pages you have opened, "
                     "or status not_in_books.")
            last = messages[-1]
            if last["role"] == "user" and isinstance(last["content"], list):
                last["content"] = last["content"] + [{"type": "text", "text": nudge}]
            else:
                messages.append({"role": "user", "content": nudge})
        resp = _call(client, model=MODEL, max_tokens=8000, system=SYSTEM, tools=TOOLS, messages=messages,
                     extra_body={"output_config": {"effort": EFFORT}})
        usage["input"] += getattr(resp.usage, "input_tokens", 0) or 0
        usage["output"] += getattr(resp.usage, "output_tokens", 0) or 0
        messages.append({"role": "assistant", "content": resp.content})
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            messages.append({"role": "user", "content": "Use the tools; finish with give_answer."})
            continue
        results = []
        for c in calls:
            args = c.input or {}
            if c.name == "give_answer":
                searched_central = any(t["tool"] == "search" and t["args"].get("scope") == "central" for t in trace)
                has_central = any(b["tier"] == "central" for b in lib.books.values())
                if searched_central or not has_central or step >= MAX_STEPS - 1 or nudged_central:
                    final = args
                    break
                nudged_central = True
                results.append({"type": "tool_result", "tool_use_id": c.id, "content":
                                "Not yet: you have not searched the central documents. Search with scope 'central', "
                                "open the relevant pages, then call give_answer again with ALL citations (the state "
                                "pages you already found plus any central pages that answer it)."})
                continue
            fn = getattr(lib, c.name, None)
            try:
                out = fn(**args) if fn and c.name in TOOL_NAMES else "Unknown tool"
            except Exception as err:
                out = f"Error: {err}"
            trace.append({"tool": c.name, "args": args, "result_chars": len(out)})
            if on_step:
                b = lib._book(str(args.get("book", ""))) if args.get("book") else None
                on_step({"tool": c.name, "args": args, "book_title": b["title"] if b else "",
                         "found": not out.startswith(("No results", "Unknown", "No page", "No entry"))})
            results.append({"type": "tool_result", "tool_use_id": c.id, "content": out})
        if final is not None:
            break
        messages.append({"role": "user", "content": results})
    final = final or {"status": "no_answer", "citations": []}
    cites = []
    for c in final.get("citations") or []:
        b = lib._book(str(c.get("book", "")))
        try:
            page = int(c.get("page") or 0)
        except (TypeError, ValueError):
            page = 0
        if b and not 1 <= page <= b["page_count"]:
            continue
        text = lib.page_text(b["id"], page) if b else ""
        cites.append({"document_id": b["id"] if b else None, "title": b["title"] if b else c.get("book"),
                      "tier": b["tier"] if b else None,
                      "page": page, "quote": c.get("quote", ""), "covers": c.get("covers", ""),
                      "match": c.get("match", "direct"),
                      "opened": bool(b) and (b["id"], page) in lib.opened,
                      "quote_on_page": quote_on_page(c.get("quote", ""), text)})
    status = final.get("status")
    if status == "found":
        cites.sort(key=lambda c: c["match"] != "direct")
        if not any(c["match"] == "direct" for c in cites):
            status = "related_only"
    if status == "not_in_books" and cites:
        status = "related_only"
    return {"status": status, "agent_status": final.get("status"), "asked": final.get("asked", ""),
            "reason": final.get("reason", ""), "citations": cites,
            "steps": len(trace), "trace": trace, "seconds": round(time.perf_counter() - started, 1),
            "tokens": dict(usage), "model": MODEL}
