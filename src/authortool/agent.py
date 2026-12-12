from __future__ import annotations

import functools
import json
import logging
import os
import re
import time
from collections import Counter
from pathlib import Path

from . import answer_sop, config, local_names, parse, retrieve

log = logging.getLogger(__name__)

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
- For biological or non-chemical control of a pest or disease, also search the state book's organic farming \
chapter: it often gives bio-agents, neem products, tricho-cards and mechanical methods for that pest.
- For a nutrient deficiency question, also find the page that describes its symptoms in the crop, and the \
dose with its water volume. For a symptom whose cause is not named, find each pest or disease the state's \
books give for that symptom.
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
    with parse.PDF_LOCK:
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


INDIAN_STATES = ("Punjab", "Haryana", "Himachal Pradesh", "Jammu", "Kashmir", "Ladakh", "Uttarakhand",
                 "Uttar Pradesh", "Bihar", "Jharkhand", "West Bengal", "Odisha", "Assam", "Rajasthan", "Gujarat",
                 "Maharashtra", "Madhya Pradesh", "Chhattisgarh", "Karnataka", "Kerala", "Tamil Nadu",
                 "Andhra Pradesh", "Telangana", "Delhi", "Goa", "Sikkim", "Manipur", "Meghalaya", "Mizoram",
                 "Nagaland", "Tripura", "Arunachal")
_STATE_HEAD = re.compile(r"(?i)\b(" + "|".join(INDIAN_STATES) + r")\b")
_page_regions: dict[str, dict[int, frozenset]] = {}


def page_regions(db, doc_id: str) -> dict[int, frozenset]:
    if doc_id not in _page_regions:
        heads = [(r["page_number"], frozenset(s.lower() for s in _STATE_HEAD.findall(" ".join(r["text"][:160].split()))))
                 for r in db.execute("SELECT page_number, text FROM pages WHERE document_id=? ORDER BY page_number",
                                     (doc_id,))]
        regions: dict[int, frozenset] = {}
        if len({s for _, found in heads for s in found}) >= 8:
            current = frozenset()
            for page, found in heads:
                current = found or current
                regions[page] = current
        _page_regions[doc_id] = regions
    return _page_regions[doc_id]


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

    def other_region(self, doc_id: str, page: int) -> bool:
        if not self.state or self.state == "Other":
            return False
        states = page_regions(self.db, doc_id).get(page)
        return bool(states) and self.state.lower() not in states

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
            if key in seen or self.other_region(*key):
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
        if self.other_region(b["id"], int(page)):
            states = ", ".join(sorted(s.title() for s in page_regions(self.db, b["id"])[int(page)]))
            return (f"This page is in the section written for {states}, not {self.state}. Do not cite it; look "
                    f"for the {self.state} section of this book instead.")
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
options in brackets. Leave out sections that do not fit the question, even when the structure gives their \
heading (for example identifying or classifying the crop or cropping system when the question already names \
the crop). When the source gives cultural, mechanical and chemical control separately, keep \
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
- Trial or research results (for example "the following were tested and found effective") are not \
recommendations: never give a product, dose or practice from them, and never quote trial figures such as \
"reduced damage by 33-76%".
- Do not explain terms the structure defines for you (for example what ETL means); give the ETL value and how \
to count it.
- A note that belongs to a control measure (for example the waiting period before cutting fodder after a \
spray) goes with that measure, never in the introduction or the "About" section.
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
point to the note under the table: use that note's text. When you give doses from a table that has a note \
under it marked "*" (for example "* These nutrients can also be supplied from other fertilizers ..."), copy \
that note once, word for word, right after those doses. A variety type the question names may sit in the \
table under another name (desi cotton varieties are non-Bt varieties): give that row's doses. A cell marked "none" means the source recommends nothing for that row and column: say so (for example "no phosphorus for medium-phosphorus soil"), and never fill it with a value from another cell, row or page.
- For fertilizer questions, when the sources give both the crop's own recommendation for when no soil test \
is available and a soil-test table, give both: first the no-soil-test quantities from the crop chapter, then \
the soil-test rows.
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

Symptom questions
- When the question describes a symptom (for example "blackening of grains") instead of naming the pest or \
disease, cover every cause the sources give for that symptom, the most common first, each with its own name, \
identification and control, using the structure's headings for each cause in turn. Never answer for one cause \
only when the sources give several.

Control sections (pests, diseases, weeds)
- Cultural and mechanical control: sowing time, variety, spacing, fertilizer and irrigation management, \
field sanitation, removing or destroying damaged parts and residues, crop rotation, intercrops, border or \
trap crops, hand picking, light traps, pheromone traps for monitoring or mass trapping.
- Biological control: living natural enemies and microbial products only: parasitoids (e.g. Trichogramma), \
predators, Bacillus thuringiensis (Bt) sprays, Beauveria, Metarhizium, Trichoderma, Pseudomonas, NPV, and \
conserving natural enemies. Bt sprays always go here, never under chemical control. Pheromone traps, \
mating disruption (pheromone paste, PB knot, gossyplure), intercrops and border crops never go here: they go \
under cultural and mechanical control.
- Chemical control: synthetic pesticides only.

Products and doses
- Copy product names and doses exactly as the source gives them. Write a per-acre dose only when the source \
gives a per-acre (or per-hectare) quantity. When the source gives only a concentration (for example a 2% \
spray), write the concentration and the water volume; never work out a per-acre amount yourself. When the \
source's dose is already per acre, do not repeat it in brackets.
- Give every product the source lists for this pest, crop and stage: each one in an "or" list, neem-based \
products, granules for standing water, and products given only for one type (for example "for basmati"), \
which you label with that type. Never shorten the source's list.
- A note that applies to the whole list (for example "Prefer Ecotin at pest initiation stage" or "use gloves \
with granules") is written once, after the list, never repeated on each product line.
- Every spray states its water volume per acre. If the product line has none, use the spray water volume the \
sources give for that crop (often in a general note on the crop's spraying); if no source gives it, write \
{fill: water volume per acre}.
- Formulation abbreviations: expand them only with the meanings in "Formulation meanings" below, exactly as \
written there.
- In the product format, leave out parts the source does not give (repeat interval, number of sprays, % of \
active ingredient) instead of writing blanks.
- PHI (waiting period before harvest): the "Major Uses of Pesticides" lists (CIB&RC, PPQS) give it as \
"waiting period / PHI (days)". For each chemical in the answer, use the row with the same active ingredient, \
the same strength and formulation, and the same crop, and write "PHI: N days" with that source's number. If \
that row gives "-" or no such row is in the sources, write {fill: PHI in days}. Never take a product, dose, \
water volume or pest from these lists: they are used for the PHI only.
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
it. A column marked "alternative to" another is an alternative, not an extra product. A cell marked "none" means nothing is recommended there: remove any amount the draft gives for it.
8. A reason, conclusion or piece of advice the source does not state (for example "so spray before \
flowering", or rotating product groups when the source does not say so). Remove it.
9. A practice the source gives only for a purpose (seed production plots, fodder crop, nursery, a sowing \
method) presented as general advice. Add the purpose, or remove it if the question is about something else.
10. A point from a magazine, advisory or central document where the latest Package of Practices covers that \
point, or from a central document written for another region or another crop. Remove it.
Keep the source-backed cautions (products to avoid): they are part of the answer. Remove any point that lists \
a variety or Bt cotton as a control for a pest it does not protect against (for example Bt cotton and pink \
bollworm).
11. A PHI that does not match the "Major Uses of Pesticides" row for the same active ingredient, strength, \
formulation and crop. Correct it to that row's waiting period, or {fill: PHI in days} if there is no such row \
or it gives "-". Keep correct PHI values from these lists: the Package of Practices does not cover PHI.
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
a viral disease; gobh di sundi = stem borer, an insect). "Names" gives what a local name means: a weed is \
never a disease or an insect. A disease's type decides the structure: viral or \
bacterial diseases are not fungal.
- If the farmer names the disease or pest and asks how to control it, use the control structure, not the \
identification one.
- Use a weather or climate structure only when the farmer asks about weather, frost, heat, rain, flood or drought. A \
question about when to sow or the seed rate uses the sowing or seed structure.
Reply with "ID <number>" only."""
FALLBACK_STRUCTURE = {"id": 0, "domain": "General", "category": "", "sub_category": "General answer", "rules": [],
                      "detailed": False, "sections": [{"section": s} for s in (
                          "Introduction", "Recommendation from the sources", "Precautions", "Conclusion")]}


_WEATHER = re.compile(r"(?i)weather|climat|frost|cold|heat|temperature|rain|flood|drought|water ?log|stress|hail|storm|wind|"
                      r"monsoon|forecast|advisor|fog|\b(?:pala|lu|sokha|gadde|loo)\b")


def pick_structure(client, question: str, crop: str, structures: list[dict], model: str | None = None) -> dict:
    if not structures:
        return FALLBACK_STRUCTURE
    names = "; ".join(local_names.mentioned(question, local_names.load()))
    if not _WEATHER.search(question):
        structures = [s for s in structures if not re.search(r"(?i)climate|weather", s["domain"])] or structures
    resp = _call(client, model=model or DRAFT_MODEL, max_tokens=2000, system=PICK_SYSTEM,
                 messages=[{"role": "user", "content": f"Structures:\n{answer_sop.menu(structures)}\n\n"
                                                       f"Question: {question}\nCrop: {crop or 'not stated'}"
                                                       + (f"\nNames: {names}" if names else "")}],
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
        state_body = "\n\n".join(p["text"][:9000] for p in pages if p["tier"] != "central")
        answer = check_draft(client, answer, task, s, model=model, issues=number_issues(answer, body),
                             missing=missing_products(answer, state_body)
                             + missing_table_products(answer, state_body, question, crop)
                             + missing_section_doses(answer, state_body, question, crop),
                             outside=outside_points(answer, pages))
        issues = number_issues(answer, body)
        unsupported = [f"{line} ({why})" for line, why in unsupported_points(fixed_phi(answer, pages, crop), pages, crop)]
        if issues or unsupported:
            answer = check_draft(client, answer, task, s, model=model, issues=issues, unsupported=unsupported)
    before = answer
    answer = strict_sources(fixed_phi(answer, pages, crop), pages, crop)
    answer = without_unsupported_rotation(answer, pages)
    answer = _REPEAT_FILL.sub("", with_book_sentences(answer, pages, question, crop))
    answer = fixed_strengths(answer, "\n".join(p["text"] for p in pages))
    answer = without_unsourced_mixes(answer, "\n".join(p["text"] for p in pages))
    answer = without_trial_results(without_extra_fills(answer))
    return with_fixed_lines(without_empty_headings(without_gap_notes(answer), before), s)


def _heading(line: str) -> bool:
    s = line.strip()
    return bool(s) and not _POINT.match(line) and len(s) < 100 and not s.startswith("{") \
        and not re.search(r"[.:;!?\]]$", s) and not line[:1].isspace()


def _empty_headings(text: str) -> set[str]:
    lines = text.splitlines()
    empty = set()
    for i, line in enumerate(lines):
        if _heading(line):
            nxt = next((l for l in lines[i + 1:] if l.strip()), None)
            if nxt is None or _heading(nxt):
                empty.add(line.strip())
    return empty


def without_empty_headings(answer: str, before: str = "") -> str:
    drop = _empty_headings(answer) - _empty_headings(before)
    if not drop:
        return answer
    keep = [l for l in answer.splitlines() if l.strip() not in drop]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(keep)).strip("\n")


_FILL = re.compile(r"\{fill:[^}]*\}")
_KEEP_FILL = re.compile(r"(?i)\{fill:\s*(?:PHI|water|dose|ETL)")


_NO_FILL_SECTION = re.compile(r"(?i)^about\b|^damage\b|severity|major or minor|impact if")


def without_extra_fills(answer: str) -> str:
    out, section, heading, emptied, dropped_point = [], "", None, set(), False
    for line in answer.splitlines():
        stripped = line.strip()
        if stripped and not _POINT.match(line) and not stripped.startswith("{fill"):
            section, heading = stripped, len(out)
        if not _FILL.search(line) or not _NO_FILL_SECTION.search(section):
            out.append(line)
            continue
        cut = _FILL.sub(lambda m: m.group(0) if _KEEP_FILL.match(m.group(0)) else "", line).rstrip()
        if cut != line.rstrip() and not re.search(r"[A-Za-z]{3}", re.sub(r"^\s*\d+\.\s*|\[\d+\]", "", cut)):
            dropped_point = dropped_point or bool(_POINT.match(line))
            if heading is not None:
                emptied.add(heading)
            continue
        out.append(re.sub(r"\s+(\[\d+\])", r" \1", cut))
    for i in sorted(emptied, reverse=True):
        rest = out[i + 1:]
        end = next((j for j, l in enumerate(rest) if l.strip() and not _POINT.match(l)), len(rest))
        if not any(l.strip() for l in rest[:end]):
            del out[i:i + 1 + end]
    return renumber(out) if dropped_point else "\n".join(out)


_TRIAL = re.compile(r"(?i)(?:^|(?<=[.;]))\s*[^.;]*\b(?:showed|recorded|resulted in|was found|were found|found effective|"
                    r"gave)\b[^.;]*\b(?:reduction|increase|increased|higher yield|yield of)\b[^.;\[]*[.;]?")


def without_trial_results(answer: str) -> str:
    out = []
    for line in answer.splitlines():
        cut = _TRIAL.sub("", line) if _POINT.match(line) else line
        if cut != line:
            cut = re.sub(r"\s*[;,]\s*(?=\[\d+\]|$)", ". ", cut).replace(". .", ".").replace("..", ".").rstrip()
        out.append(cut)
    return "\n".join(out)


_MIX = re.compile(r"(?i),?\s*\(?(?:using|by dissolving|by mixing|prepared with|i\.e\.,?|that is,?)?\s*"
                  r"(\d+(?:\.\d+)?)\s*(kg|g|ml|litres?)\s+(?:of\s+)?([a-z][a-z-]*)[a-z ()0-9:-]{0,40}?\s+in\s+"
                  r"(\d+)\s*(?:litres?|l)\s+(?:of\s+)?water(?:\s+per\s+acre)?\)?")


def without_unsourced_mixes(answer: str, sources: str) -> str:
    flat = re.sub(r"\s+", " ", sources).lower()

    def fix(m):
        amount, unit, word = m.group(1), m.group(2).lower(), m.group(3).lower()
        start, end = m.string.rfind("\n", 0, m.start()) + 1, m.string.find("\n", m.end())
        line = m.string[start:end if end >= 0 else None]
        if not re.search(rf"(?i)\d\s*%\s+(?:solution of\s+|spray of\s+)?{re.escape(word[:6])}", line):
            return m.group(0)
        near =rf"(?<![\d.]){re.escape(amount)}\s*{unit[:2]}\w*\.?\s+(?:of\s+)?{re.escape(word[:6])}"
        if re.search(near, flat):
            return m.group(0)
        log.info("removed unsourced mix: %s", m.group(0).strip())
        return ""
    return _MIX.sub(fix, answer)


_STRENGTH = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*%\s*(SC|WG|WDG|WP|EC|SE|DF|SL|CS|GR|FS|OD|ZC|EW|SG|SP|ME|DC|G)\b")


def fixed_strengths(answer: str, sources: str) -> str:
    def fix(m):
        if float(m.group(1)) <= 100:
            return m.group(0)
        return f"{m.group(1)} {m.group(2)}"
    return _STRENGTH.sub(fix, answer)


STANDARD_SECTIONS = re.compile(r"(?i)safe|precaution|conclusion|confirm current|contact|for further|for specific")
_NUMBER = re.compile(r"(?<![\d.])\d+(?:\.\d+)?(?![\d.])")
_POINT = re.compile(r"^\s*\d+\.\s+")
_BULLET = re.compile(r"^\s*[-•*]\s+")


def _plain_numbers(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", re.sub(r"\s+", " ", text))


def unsupported_points(answer: str, pages: list[dict], crop: str = "") -> list[tuple[str, str]]:
    texts = {p["n"]: _plain_numbers(p["text"]) for p in pages}
    found, section, stack, intro, parents = [], "", [], [], []
    for line in answer.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        depth = len(line) - len(line.lstrip())
        own = [int(n) for n in re.findall(r"\[(\d+)\]", line)]
        if not _POINT.match(line) and not _BULLET.match(line):
            if len(stripped) < 120 and not own:
                section = stripped
            intro, stack, parents = own, [], []
            continue
        stack = [(d, c) for d, c in stack if d < depth]
        parents = [(d, t) for d, t in parents if d < depth]
        context = " ".join(t for _, t in parents)
        parents.append((depth, stripped))
        inherited = next((c for d, c in reversed(stack) if c), intro)
        stack.append((depth, own or inherited))
        if STANDARD_SECTIONS.search(section) or stripped.endswith(":"):
            continue
        content = re.sub(r"\{fill[^}]*\}|PHI:[^.\[]*|\[\d+\]", " ", _POINT.sub("", line))
        if "{fill" in line and not _NUMBER.search(re.sub(r"^\s*\d+\.", "", content)):
            continue
        if len(re.findall(r"[A-Za-z]{3,}", content)) < 4:
            continue
        cites = own or inherited
        numbers = {n for n in _NUMBER.findall(_plain_numbers(content)) if float(n) > 10 or "." in n}
        if not cites:
            found.append((stripped, "no source number"))
            continue
        wrong = cell_mismatches(stripped, pages, crop, context)
        if wrong:
            found.append((stripped, "table: " + "; ".join(wrong)))
            continue
        wrong = dose_mismatch(stripped, pages)
        if wrong:
            found.append((stripped, "dose: " + wrong))
            continue
        if _INVENTED.search(content) and not any(_INVENTED.search(re.sub(r"\s+", " ", p["text"])) or
                                                 re.search(r"(?i)same\s+group", p["text"]) for p in pages):
            found.append((stripped, "invented: no source says this"))
            continue
        absent = [n for n in numbers if not _number_on(" ".join(texts.get(c, "") for c in cites), n)]
        if absent:
            found.append((stripped, f"{', '.join(sorted(absent))} not on the cited page"))
    return found


_INVENTED = re.compile(r"(?i)\brotat\w*\b[^.]*\b(?:group|insecticide|fungicide|herbicide|chemical|product)")
_CODE = r"(?:EC|SC|WP|WG|WDG|SG|SP|GR|SL|DF|FS|CS|EW|OD|SE|ZC|DC|G)"
_STRENGTH_CODE = re.compile(rf"([A-Za-z][A-Za-z-]{{3,}})\s+\d+(?:\.\d+)?\s*%?\s*{_CODE}\b(?:\s*\(([^)]*)\))?")
_DOSE = re.compile(r"(?i)(?<![\d.])(\d+(?:\.\d+)?)\s*(ml|g|kg|litres?|l)\b")
_FORM_WORDS = {"emulsifiable", "concentrate", "suspension", "wettable", "powder", "water", "soluble", "granule",
               "granules", "dispersible", "flowable", "capsule", "emulsion", "liquid", "dust", "oil", "dry"}


def _is_pop(page: dict) -> bool:
    return (page.get("title") or "").lower().startswith("package of practices")


def dose_mismatch(line: str, pages: list[dict]) -> str:
    body = re.sub(r"\[\d+\]|PHI:[^.\[]*|\{fill[^}]*\}", " ", line)
    products = list(_STRENGTH_CODE.finditer(body))
    dose = _DOSE.search(body)
    if len(products) != 1 or not dose or dose.start() < products[0].start():
        return ""
    m = products[0]
    names = {m.group(1).lower()} | {w.lower() for w in re.findall(r"[A-Za-z]{4,}", m.group(2) or "")}
    names = {_plain(n) for n in names} - _FORM_WORDS
    seen = False
    for p in pages:
        if p.get("tier") == "central" or not _is_pop(p):
            continue
        rows = [_plain(_plain_numbers(l)) for l in p["text"].splitlines() if l.lstrip().startswith("Table row")]
        prose = _plain(_plain_numbers("\n".join(l for l in p["text"].splitlines()
                                                if not l.lstrip().startswith("Table row"))))
        for name in names:
            pattern = rf"(?<![a-z]){re.escape(name)}"
            for row in rows:
                if re.search(pattern, row):
                    seen = True
                    if _has_number(row, dose.group(1)):
                        return ""
            for hit in re.finditer(pattern, prose):
                seen = True
                if _has_number(prose[max(0, hit.start() - 150):hit.end() + 150], dose.group(1)):
                    return ""
    return f"the Package of Practices gives another dose than {dose.group(0)}" if seen else ""


def _pages_by_words(line: str, pages: list[dict]) -> list[int]:
    words = {w for w in re.findall(r"[a-z]{5,}", _plain(re.sub(r"\[\d+\]|\{fill[^}]*\}", " ", line)))}
    if len(words) < 5:
        return []
    best = max(pages, key=lambda p: len(words & set(re.findall(r"[a-z]{5,}", _plain(p["text"])))), default=None)
    if best is None:
        return []
    share = len(words & set(re.findall(r"[a-z]{5,}", _plain(best["text"])))) / len(words)
    return [best["n"]] if share >= 0.8 else []


_TABLE_ROW = re.compile(r"Table row \(([^)]*(?:\([^)]*\)[^)]*)*)\):\s*(.*)")
_CATEGORY = re.compile(r"(?i)\b(very high|low|medium|high)\b")


def table_rows(pages: list[dict]) -> list[tuple[set[str], list[tuple[str, str, str]]]]:
    rows = []
    for p in pages:
        for line in p["text"].splitlines():
            m = _TABLE_ROW.search(line)
            if not m:
                continue
            label = m.group(1).split(",")[-1].lower()
            words = {w for w in re.findall(r"[a-z]{4,}", label)} - {"conditions", "direct", "seeded", "well",
                                                                      "transplanted", "irrigated", "rainfed"}
            cells = []
            for cell in m.group(2).split("; "):
                col, _, value = cell.partition(" = ")
                leaf = re.split(r"\s[\(\[]", col, maxsplit=1)[0]
                name = re.search(rf"(?i)\b({_NAMES})\b", leaf)
                if name and re.match(r"\s*\d", value):
                    cat = _CATEGORY.findall(col.split("[")[-1]) if "[" in col else []
                    cells.append((_fert(name.group(1)), cat[-1].lower() if cat else "", value.split()[0]))
            if words and cells:
                rows.append((words, cells))
    return rows


_SOIL_CATEGORY = re.compile(r"(?i)\b(very high|low|medium|high)[\s-]+(?:available\s+|soil\s+)?"
                           r"(?:fertility|nitrogen|phosphorus|potassium|organic|n\b|p\b|k\b)")
_NOT_A_CELL = re.compile(r"(?i)without (?:a )?soil test|no soil test|absence of (?:a )?soil test|split|\beach\b|"
                         r"irrigation|reduce|basal|nursery|instead|spray|per tonne|for every|top.?dress")

def cell_mismatches(line: str, pages: list[dict], crop: str = "", context: str = "") -> list[str]:
    low = line.lower()
    if not _SOIL_CATEGORY.search(line) or _NOT_A_CELL.search(line):
        return []
    all_rows = table_rows(pages)
    rows = [(w, c) for w, c in all_rows if all(x in low for x in w)]
    if not rows and context:
        rows = [(w, c) for w, c in all_rows if all(x in context.lower() for x in w)]
    if not rows and crop:
        names = set(_crop_names(crop)) | set(re.findall(r"[a-z]{4,}", crop.lower()))
        rows = [(w, c) for w, c in all_rows if w & names]
    if not rows:
        return []
    wrong, cat, name = [], "", ""
    for clause in re.split(r"[;,]|\band\b", line):
        found = _SOIL_CATEGORY.findall(clause)
        cat = found[0].lower() if found else cat
        for number, fert in _KG.findall(clause):
            name = _fert(fert) if fert else name
            if not name or not cat:
                continue
            cells = [v for _, cs in rows for f, c, v in cs if f == name and c == cat]
            if cells and number not in cells:
                wrong.append(f"{number} kg {name} for {cat} but the table gives {', '.join(sorted(set(cells)))}")
    return wrong


def _number_on(text: str, number: str) -> bool:
    if _has_number(text, number):
        return True
    if "." not in number:
        return False
    whole, part = number.split(".", 1)
    if part.strip("0") == "" and _has_number(text, whole):
        return True
    return bool(re.search(rf"(?<![\d.]){whole}\s*\.?\s*{part}(?![\d])", text))


def _has_number(text: str, number: str) -> bool:
    return bool(re.search(rf"(?<![\d.]){re.escape(number)}(?![\d])", text))


def _pages_with(line: str, pages: list[dict]) -> list[int]:
    content = re.sub(r"\{fill[^}]*\}|PHI:[^.\[]*|\[\d+\]", " ", _POINT.sub("", line))
    numbers = {n for n in _NUMBER.findall(_plain_numbers(content)) if float(n) > 10 or "." in n}
    if not numbers:
        return []
    ranked = sorted(pages, key=lambda p: p.get("tier") == "central")
    has = {p["n"]: {n for n in numbers if _has_number(_plain_numbers(p["text"]), n)} for p in ranked}
    for p in ranked:
        if has[p["n"]] == numbers:
            return [p["n"]]
    for p in ranked:
        rest = numbers - has[p["n"]]
        if has[p["n"]] and rest:
            other = next((q["n"] for q in ranked if q["n"] != p["n"] and rest <= has[q["n"]]), None)
            if other:
                return [p["n"], other]
    return []


def strict_sources(answer: str, pages: list[dict], crop: str = "") -> str:
    flagged = dict(unsupported_points(answer, pages, crop))
    if not flagged:
        return answer
    kept, removed = [], False
    for line in answer.splitlines():
        why = flagged.get(line.strip())
        if why is None:
            kept.append(line)
            continue
        if why == "no source number":
            found = _pages_with(line, pages) or _pages_by_words(line, pages)
        elif why.startswith(("table:", "dose:", "invented:")):
            found = []
        else:
            found = _pages_with(line, pages)
        if found:
            line = line.rstrip()
            add = "".join(f"[{n}]" for n in found if f"[{n}]" not in line)
            kept.append(f"{line}{add}" if line.endswith("]") else f"{line} {add}".rstrip())
            log.info("re-cited point to sources %s (%s): %s", found, why, line[:200])
        else:
            removed = True
            log.info("removed unsupported point (%s): %s", why, line[:200])
    return renumber(kept) if removed else "\n".join(kept)


def renumber(lines: list[str]) -> str:
    out, counters = [], {}
    for line in lines:
        m = re.match(r"^(\s*)(\d+)\.(\s+)", line)
        if m:
            depth = len(m.group(1))
            counters = {d: c for d, c in counters.items() if d <= depth}
            counters[depth] = counters.get(depth, 0) + 1
            line = f"{m.group(1)}{counters[depth]}.{m.group(3)}{line[m.end():]}"
        elif line.strip() and not line[:1].isspace() and not re.match(r"[-•*{]", line.strip()):
            counters = {}
        out.append(line)
    return "\n".join(out)


_GAP = re.compile(r"(?i)(?:[;,]\s*|\.\s+|^)[^.;]*\b(?:sources?|package of practices)\s+(?:do|does)\s+not\s+"
                  r"(?:give|provide|mention|specify|state|include|list)[^.;]*")


def without_gap_notes(answer: str) -> str:
    out = []
    for line in answer.splitlines():
        cut = _GAP.sub("", line).rstrip(" ,;")
        if cut != line:
            if not re.search(r"[a-z]{3}", re.sub(r"^\s*\d+\.\s*|\[\d+\]", "", cut)):
                continue
            if not re.search(r"[.!?\]]$", cut):
                cut += "."
        out.append(cut)
    return "\n".join(out)


_PHI = re.compile(r"PHI:\s*(\d+(?:\s*[-–]\s*\d+)?)\s*days?", re.I)


def _phi_value(text: str) -> str:
    return "-".join(str(int(x)) for x in re.findall(r"\d+", text))


_PHI_FILL = re.compile(r"(?i)(?:PHI:\s*)?\{fill:\s*PHI[^}]*\}")
_BIOLOGICAL = re.compile(r"(?i)bacillus|thuringiensis|metarhizium|beauveria|trichoderma|pseudomonas|\bnpv\b|"
                         r"trichogramma|verticillium|lecanicillium|paecilomyces|\bbt\b")
_PHI_DAYS = re.compile(r"^\s*\d+(?:\s*[-–]\s*\d+)?\s*$")


def fixed_phi(answer: str, sources, crop: str = "") -> str:
    pages = [{"n": 0, "text": sources}] if isinstance(sources, str) else sources
    names = _crop_names(crop)
    rows = [{**m.groupdict(), "n": p["n"]} for p in pages for line in p["text"].splitlines()
            if (m := _ROW.search(line.strip())) and (not names or any(c in m["crop"].lower() for c in names))]
    out = []
    for line in answer.splitlines():
        named = [r for r in rows if re.search(r"\d", r["phi"]) and _named_on(r["product"], line)]
        m = _PHI.search(line)
        if m and _phi_value(m.group(1)) not in {_phi_value(r["phi"]) for r in named}:
            line = line[:m.start()] + "PHI: {fill: PHI in days}" + line[m.end():]
        fill = _PHI_FILL.search(line)
        if fill and _BIOLOGICAL.search(line):
            head = line[:fill.start()].rstrip(" .;,")
            line = (head + ("" if head.endswith("]") else ".") + " " + line[fill.end():].lstrip(" .")).rstrip()
            fill = None
        exact = [r for r in named if _PHI_DAYS.match(r["phi"])]
        if fill and exact and len({_phi_value(r["phi"]) for r in exact}) == 1:
            r = exact[0]
            cite = f" [{r['n']}]" if r["n"] and f"[{r['n']}]" not in line else ""
            line = line[:fill.start()] + f"PHI: {_phi_value(r['phi']).replace('-', '–')} days{cite}" + line[fill.end():]
        out.append(line)
    return "\n".join(out)


def with_fixed_lines(answer: str, structure: dict) -> str:
    for sec in structure.get("sections", []):
        line = (sec.get("write") or "").strip()
        if (sec.get("subheading") or "").startswith("(fixed") and line and line[:60].lower() not in answer.lower():
            answer = f"{answer.rstrip()}\n\n{line}"
    return answer


FERTILIZERS = {
    "urea": "urea", "neem coated urea": "urea", "dap": "dap", "diammonium phosphate": "dap",
    "ssp": "superphosphate", "single superphosphate": "superphosphate", "single super phosphate": "superphosphate",
    "superphosphate": "superphosphate", "super phosphate": "superphosphate", "mop": "muriate of potash",
    "muriate of potash": "muriate of potash", "nitrophosphate": "nitrophosphate", "k2o": "k2o", "p2o5": "p2o5",
    "n": "n",
}
_NAMES = "|".join(sorted((re.escape(k) for k in FERTILIZERS), key=len, reverse=True))
_AMOUNT = re.compile(rf"(?<![\d.])(\d+(?:\.\d+)?)\s*kg\s+(?:of\s+)?({_NAMES})\b", re.I)
_KG = re.compile(rf"(?i)(?<![\d.])(\d+(?:\.\d+)?)\s*kg\b(?:\s+(?:of\s+)?({_NAMES})\b)?")
_CELL = re.compile(rf"\b({_NAMES})\b[^=;\n]*=\s*(\d+(?:\.\d+)?)", re.I)


def _fert(name: str) -> str:
    return FERTILIZERS[re.sub(r"\s+", " ", name.lower())]


def source_amounts(text: str) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for number, name in _AMOUNT.findall(text):
        found.setdefault(_fert(name), set()).add(number)
    for name, number in _CELL.findall(text):
        found.setdefault(_fert(name), set()).add(number)
    return found


def number_issues(answer: str, sources: str) -> list[str]:
    known = source_amounts(sources)
    issues = []
    for m in _AMOUNT.finditer(answer):
        number, name = m.group(1), _fert(m.group(2))
        if re.search(r"(?i)\b(?:every|each|per)\s*$", answer[max(0, m.start() - 12):m.start()]):
            continue
        if name in known and number not in known[name]:
            line = f'"{" ".join(m.group(0).split())}": the sources give {name} only as {", ".join(sorted(known[name], key=float))} kg'
            if line not in issues:
                issues.append(line)
    return issues


_INGREDIENT = re.compile(r"\(([a-z][a-z ,\-]{3,60}?)\*?\s*(?:\d+(?:\.\d+)?\s*%)?\)")
_SENTENCE = re.compile(r"(?<=\.)\s+(?=[A-Z])")


def missing_products(answer: str, sources: str) -> list[str]:
    low = answer.lower()
    text = re.sub(r"\s+", " ", sources)
    missing = []
    for sentence in _SENTENCE.split(text):
        names = [n.strip(" ,-").lower() for n in _INGREDIENT.findall(sentence.lower())]
        names = [n for n in names if len(n.split()) <= 4 and not re.search(
            r"\b(?:per|kg|litres?|ml|days?|level|etl|threshold|insecticides?|fungicides?|herbicides?)\b", n)]
        if len(names) < 2:
            continue
        present = [n for n in names if n.split()[0] in low]
        if not present or len(present) == len(names):
            continue
        for n in names:
            if n.split()[0] not in low:
                item = f'{n} (listed with {present[0]}: "{sentence[:160].strip()}...")'
                if not any(m.startswith(n + " ") for m in missing):
                    missing.append(item)
    return missing


_GROUP = re.compile(r"^[A-Z]\s+\S")
_ROW_PRODUCT = re.compile(r"Table row \([^,]*,\s*(.*)\):")


def table_blocks(text: str) -> list[tuple[str, list[tuple[str, str]]]]:
    blocks: list[tuple[str, list[tuple[str, str]]]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("Table columns:"):
            blocks.append((line.split(":", 1)[1].split("|")[0], []))
        elif line.startswith("Table section:"):
            name = line.split(":", 1)[1].strip()
            if not _GROUP.match(name):
                blocks.append((name, []))
        elif line.startswith("Table row") and blocks:
            m = _ROW_PRODUCT.match(line)
            names = re.findall(r"\(([^()]*[a-z][^()]*)\)", m.group(1)) if m else []
            if names:
                blocks[-1][1].append((re.sub(r"[^a-z]", "", names[-1].lower()), m.group(1).strip(" .l")))
    return blocks


def missing_table_products(answer: str, sources: str, question: str, crop: str = "") -> list[str]:
    words = _pest_words(question, _crop_names(crop) or _crop_names(question))
    if not words:
        return []
    flat = re.sub(r"[^a-z]", "", _plain(answer))
    missing = []
    for heading, rows in table_blocks(sources):
        head = re.sub(r"[^a-z]", "", heading.lower())
        if not rows or not all(w in head for w in words):
            continue
        for ingredient, label in rows:
            key = re.sub(r"[^a-z]", "", _plain(ingredient))
            brands = [b.lower() for b in re.findall(r"[A-Za-z]{4,}", label.split("(")[0])]
            if any(b in flat for b in brands):
                continue
            if key and key[:8] not in flat and f"{label} (book table: {heading.strip()})" not in missing:
                missing.append(f"{label} (book table: {heading.strip()})")
    return missing


_DOSE_OF = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(mL|ml|g|kg)\s+of\s+([A-Z][A-Za-z]{3,})([^()]{0,30}\(([^)]*)\))?")
_PEST_HEADER = re.compile(r"\n\s*[A-Z][A-Za-z ,\-]{3,80}:\s")


def pest_section(text: str, question: str, crop: str = "") -> str:
    words = _pest_words(question, _crop_names(crop) or _crop_names(question))
    if not words:
        return ""
    m = re.search(r"(?i)\b" + r"\s+".join(re.escape(w) for w in words) + r"\s*:", text)
    if not m:
        return ""
    end = _PEST_HEADER.search(text, m.end())
    return text[m.start():end.start() if end else len(text)]


def missing_section_doses(answer: str, sources: str, question: str, crop: str = "") -> list[str]:
    section = re.sub(r"\s+", " ", pest_section(sources, question, crop))
    low = answer.lower()
    missing = []
    for m in _DOSE_OF.finditer(section):
        amount, brand, ingredient = m.group(1), m.group(3).lower(), (m.group(5) or "").lower().strip("* ")
        names = [n for n in (brand, ingredient.split()[0] if ingredient else "") if n]
        hits = [h.start() for n in names for h in re.finditer(re.escape(n), low)]
        if not hits:
            continue
        if any(re.search(rf"(?<![\d.]){re.escape(amount)}\s*(?:mL|ml|g|kg)\b", answer[max(0, h - 120):h + 120])
               for h in hits):
            continue
        item = f"{amount} {m.group(2)} of {m.group(3)} (book: \"{_sentence_at(section, m.start(), m.end())}\")"
        if not any(item.split(" (book")[0] == x.split(" (book")[0] for x in missing):
            missing.append(item)
    return missing


def _sentence_at(text: str, start: int, end: int) -> str:
    before = [b.end() for b in re.finditer(r"\.\s+(?=[A-Z])", text[:start])]
    after = re.search(r"\.(?=\s+[A-Z]|\s*$)", text[end:])
    return text[before[-1] if before else 0:end + (after.end() if after else len(text) - end)].strip()


def with_book_sentences(answer: str, pages: list[dict], question: str, crop: str = "") -> str:
    state = [p for p in pages if p.get("tier") != "central"]
    missing = missing_section_doses(answer, "\n\n".join(p["text"] for p in state), question, crop)
    sentences = []
    for item in missing:
        sentence = item.split(' (book: "', 1)[1].rstrip('")')
        if sentence not in sentences:
            sentences.append(sentence)
    if not sentences:
        return answer
    lines = answer.splitlines()
    heads = [i for i, l in enumerate(lines) if re.match(r"(?i)\s*biological control", l)] or \
            [i for i, l in enumerate(lines) if re.match(r"(?i)\s*chemical control", l)]
    if not heads:
        return answer
    at = heads[0] + 1
    while at < len(lines) and not (lines[at].strip() and _heading(lines[at])):
        at += 1
    while at > heads[0] + 1 and not lines[at - 1].strip():
        at -= 1
    numbers = [int(m.group(1)) for l in lines[heads[0] + 1:at] if (m := re.match(r"\s*(\d+)\.", l))]
    flat = {p["n"]: re.sub(r"\s+", " ", p["text"]) for p in state}
    new = []
    for k, sentence in enumerate(sentences):
        cite = next((n for n, t in flat.items() if sentence[:60] in t), None)
        ref = f" [{cite}]" if cite else ""
        new.append(f"{(numbers[-1] if numbers else 0) + k + 1}. {sentence.replace('*', '')}{ref}")
    return "\n".join(lines[:at] + new + lines[at:])


_REPEAT_FILL = re.compile(r"\s*Repeat after \{fill[^}]*\}[^.]*?(?:\{fill[^}]*\}[^.]*?)?\.")


_ROTATE_CLAUSE = re.compile(r"(?i),?\s+and\s+rotate\s+(?:the\s+|between\s+)?(?:different\s+)?(?:chemical\s+|insecticide\s+)?"
                            r"groups?\b")


def without_unsupported_rotation(answer: str, pages: list[dict]) -> str:
    if any(_INVENTED.search(re.sub(r"\s+", " ", p["text"])) or re.search(r"(?i)same\s+group", p["text"])
           for p in pages):
        return answer
    lines = []
    for line in answer.splitlines():
        if _INVENTED.search(line) or re.search(r"(?i)\brotate\b", line):
            cut = _ROTATE_CLAUSE.sub("", line)
            if re.search(r"(?i)\brotat", cut):
                cut = " ".join(s for s in re.split(r"(?<=[.!?])\s+", cut) if not re.search(r"(?i)\brotat", s))
                if not cut.strip() or _POINT.match(line) and not _POINT.sub("", cut).strip():
                    continue
            line = cut
        lines.append(line)
    return "\n".join(lines)


def _table_edge(text: str, last: bool) -> bool:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    edge = lines[-6:] if last else lines[:6]
    return any(l.startswith(("Table row", "Table section:", "Table columns:")) for l in edge)


def table_continuations(lib, cites: list[dict]) -> list[dict]:
    have = {(c["document_id"], c["page"]) for c in cites}
    added = []
    for c in cites:
        doc, page = c["document_id"], c["page"]
        if not doc or c["tier"] == "central" or (doc, page + 1) in have:
            continue
        book = lib._book(doc)
        if not book or page + 1 > book["page_count"]:
            continue
        nxt = lib.page_text(doc, page + 1)
        if _table_edge(lib.page_text(doc, page), True) and _table_edge(nxt, False):
            have.add((doc, page + 1))
            added.append({"document_id": doc, "title": c["title"], "tier": c["tier"], "page": page + 1,
                          "quote": "", "covers": f"table continued from page {page}", "match": "related",
                          "opened": False, "quote_on_page": False})
    return added


def outside_points(answer: str, pages: list[dict]) -> list[str]:
    pop = {p["n"] for p in pages if p["tier"] != "central" and "package of practices" in p["title"].lower()}
    if not pop:
        return []
    points = []
    for line in answer.splitlines():
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", line)}
        if cited and not cited & pop:
            points.append(line.strip()[:220])
    return points


def check_draft(client, answer: str, task: str, structure: dict, model: str | None = None,
                issues: list[str] | None = None, missing: list[str] | None = None,
                outside: list[str] | None = None, unsupported: list[str] | None = None) -> str:
    note = ""
    if issues:
        note = ("\n\nThese amounts in the draft do not match what the sources give for that fertilizer. Find the "
                "right value in the labelled table column or the note it points to, and correct each one:\n"
                + "\n".join(f"- {i}" for i in issues))
    if missing:
        note += ("\n\nThese products are in the same source recommendation as products the draft gives, but the "
                 "draft leaves them out. Add each one that the source gives for this pest, crop and stage, in the "
                 "same product format with its dose, water volume and PHI rule, labelled with any type the source "
                 "limits it to (for example basmati). Skip one only if the source gives it for another pest:\n"
                 + "\n".join(f"- {m}" for m in missing))
    if outside:
        note += ("\n\nThese points cite no Package of Practices page, only a magazine, advisory or central "
                 "document. For each one, look at the Package of Practices pages in the sources: if they cover that "
                 "point (sowing time, seed rate, variety, dose, fertilizer, control method), remove it. Remove it "
                 "too if the document is written for another region or another crop. Keep it only for what the "
                 "Package of Practices does not cover, such as identification or damage:\n"
                 + "\n".join(f"- {o}" for o in outside))
    if unsupported:
        note += ("\n\nThese points are not backed by the page they cite: they have no source number, or a number in "
                 "them is not on the cited page. For each one, find the source page that gives it, put that page's "
                 "number in brackets and copy the figure exactly as that page gives it. If no source page gives the "
                 "point, remove it. Points left unsupported will be deleted:\n"
                 + "\n".join(f"- {u}" for u in unsupported))
    resp = _call(client, model=model or DRAFT_MODEL, max_tokens=8000, system=CHECK_SYSTEM,
                 messages=[{"role": "user", "content": f"{task}\n\nDraft answer:\n{answer}{note}"}],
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


REGISTRATION_LIST = "Pesticide registration list"
CROP_NAMES = {"paddy": ("paddy", "rice"), "rice": ("paddy", "rice"), "basmati": ("paddy", "rice"),
              "maize": ("maize", "corn"), "corn": ("maize", "corn"), "mustard": ("mustard", "rapeseed"),
              "rapeseed": ("mustard", "rapeseed"), "raya": ("mustard", "rapeseed"), "toria": ("mustard", "rapeseed"),
              "sarson": ("mustard", "rapeseed"), "taramira": ("taramira",), "gram": ("gram", "chickpea"),
              "chickpea": ("gram", "chickpea"), "moong": ("moong", "green gram", "mungbean"),
              "sugarcane": ("sugarcane",), "cotton": ("cotton",), "wheat": ("wheat",), "barley": ("barley",)}
_ROW = re.compile(r"Product (?P<product>.*?); crop (?P<crop>.*?); pest or disease (?P<pest>.*?);.*?"
                  r"waiting period / PHI \(days\) = (?P<phi>.*)$")
_registration_rows: dict = {}
_DOSE_CELL = re.compile(r"^\s*[\d.]+\s*(?:gm|g|ml|kg|l|litres?)?\s*$", re.I)


def _document_rows(doc_id: str, files_dir: Path) -> list[tuple[int, str]]:
    pdf = files_dir / f"{doc_id}.pdf"
    cache = files_dir / f"{doc_id}.rows.json"
    if cache.is_file() and cache.stat().st_mtime >= pdf.stat().st_mtime:
        return [tuple(x) for x in json.loads(cache.read_text(encoding="utf-8"))]
    rows = parse.major_uses_document(pdf)
    cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def registration_rows(db, files_dir: Path | None = None) -> list[dict]:
    files_dir = Path(files_dir or config.FILES)
    docs = tuple((d["id"], d["title"]) for d in db.execute(
        "SELECT id, title FROM documents WHERE advisory_type=? AND superseded_by IS NULL ORDER BY id",
        (REGISTRATION_LIST,)) if (files_dir / f"{d['id']}.pdf").is_file())
    if docs not in _registration_rows:
        rows = []
        for doc_id, title in docs:
            last: dict[str, str] = {}
            for n, line in _document_rows(doc_id, files_dir):
                m = _ROW.match(line)
                if not m:
                    continue
                row = m.groupdict()
                if _DOSE_CELL.match(row["pest"]) and row["product"] in last:
                    line = line.replace(f"; crop {row['crop']}; pest or disease {row['pest']};",
                                        f"; crop {last[row['product']]}; pest or disease {row['crop']};")
                    row["crop"], row["pest"] = last[row["product"]], row["crop"]
                else:
                    last[row["product"]] = row["crop"]
                rows.append({**row, "document_id": doc_id, "title": title, "page": n, "line": line})
        _registration_rows.clear()
        _registration_rows[docs] = rows
    return _registration_rows[docs]


def _crop_names(text: str) -> tuple[str, ...]:
    words = re.findall(r"[a-z]+", (text or "").lower())
    return next((CROP_NAMES[w] for w in words if w in CROP_NAMES), ())


def _named_on(product: str, text: str) -> bool:
    ingredients = [re.sub(r"\bdimethyl\s*", "", _plain(re.split(r"\d+(?:\.\d+)?\s*%", p)[0]))
                   for p in product.split("+")]
    ingredients = [i for i in ingredients if re.search(r"[a-z]{3}", i)]
    strength = re.search(r"(\d+(?:\.\d+)?)\s*%", product)
    code = re.findall(r"\b([A-Z]{1,3})\s*$", product.strip())
    if not ingredients or not strength or not code:
        return False
    low = _plain(text)
    if not all(i and i in low for i in ingredients):
        return False
    value = float(strength.group(1))
    for m in re.finditer(re.escape(ingredients[0]), low):
        window = low[max(0, m.start() - 90):m.end() + 90]
        near = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%?\s*(?:w w |w v )?" + code[0].lower() + r"\b", window)]
        if value in near:
            return True
    return False


SAME_INGREDIENT = {"alphamethrin": "alphacypermethrin", "alpha cypermethrin": "alphacypermethrin",
                   "chlorpyriphos": "chlorpyrifos", "beta cyfluthrin": "betacyfluthrin",
                   "lambda cyhalothrin": "lambdacyhalothrin"}


def _plain(text: str) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.%]", " ", text.lower())).strip()
    for name, same in SAME_INGREDIENT.items():
        text = re.sub(rf"\b{name}\b", same, text)
    return text


QUESTION_WORDS = {"how", "control", "manage", "management", "can", "what", "which", "the", "crop", "crops", "field",
                  "spray", "should", "use", "used", "for", "with", "from", "into", "about", "and", "against", "attack",
                  "insect", "pest", "pests", "disease", "diseases", "chemical", "best", "recommended", "insecticide",
                  "fungicide", "herbicide", "this", "that", "there", "when", "where"}


def _pest_words(question: str, crop_names: tuple[str, ...]) -> list[str]:
    words = re.findall(r"[a-z]+", question.lower())
    return [w for w in words if len(w) > 3 and w not in QUESTION_WORDS and w not in crop_names
            and w not in CROP_NAMES]


def phi_citations(db, crop: str, texts: list[str], question: str = "", limit: int = 8) -> list[dict]:
    names = _crop_names(crop) or _crop_names(question)
    text = "\n".join(texts)
    if not names or not text:
        return []
    pests = _pest_words(question, names)
    glossary = local_names.load()
    pests += [w for p in list(pests) for e in local_names.lookup(p, glossary, limit=3)
              for w in re.findall(r"[a-z]{4,}", e["standard_name"].lower())]
    rows = [r for r in registration_rows(db)
            if any(n in r["crop"].lower() for n in names) and _named_on(r["product"], text)]
    for_pest = [r for r in rows if any(w.rstrip("s") in re.sub(r"[^a-z]", "", r["pest"].lower()) for w in pests)]
    by_page: dict = {}
    for r in for_pest or rows:
        by_page.setdefault((r["document_id"], r["page"], r["title"]), []).append(r)
    out = []
    for (doc_id, page, title), rows in list(by_page.items())[:limit]:
        out.append({"document_id": doc_id, "title": title, "tier": "central", "page": page,
                    "quote": "\n".join(r["line"] for r in rows),
                    "covers": "registered use and waiting period (PHI) of " + ", ".join(sorted({r["product"] for r in rows})),
                    "match": "related", "opened": False, "quote_on_page": True})
    return out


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
        if b and (not 1 <= page <= b["page_count"] or lib.other_region(b["id"], page)):
            continue
        text = lib.page_text(b["id"], page) if b else ""
        cites.append({"document_id": b["id"] if b else None, "title": b["title"] if b else c.get("book"),
                      "tier": b["tier"] if b else None,
                      "page": page, "quote": c.get("quote", ""), "covers": c.get("covers", ""),
                      "match": c.get("match", "direct"),
                      "opened": bool(b) and (b["id"], page) in lib.opened,
                      "quote_on_page": quote_on_page(c.get("quote", ""), text)})
    cites += table_continuations(lib, cites)
    cites += phi_citations(db, crop or question, [lib.page_text(c["document_id"], c["page"]) for c in cites
                                                   if c["document_id"] and c["tier"] != "central"], question=question)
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
