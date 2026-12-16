from __future__ import annotations

import json
import re

from . import llm, pagemap

PLAN = """You plan the research for a farmer's question before anyone searches a library of farm handbooks.

The answer must follow the team's answer structure (SOP): its numbered sections are given with what each must contain. \
Return exactly one need per numbered section, with the same number and in the same order. Do not add, merge or drop \
sections. Make each need specific to this question, crop and problem. Set applies=false only for a section that cannot \
apply to this question at all (for example a local-name line when no local name is used); when unsure, it applies. For \
Introduction, search for general information about the problem or practice asked (what it is, the damage it does).

If no SOP is given, return 4 to 9 needs that an agricultural expert would cover for this question.

Translate local names first (peeli kungi = yellow rust, gobh di sundi = stem borer, tela or chepa = aphid).

Name the subject: the pest, disease, weed or deficiency the farmer asks about, with its other common and scientific \
names. Leave it empty when the question is not about one.

Each need has:
- n: the section number
- need: what must be found, specific to this crop and problem
- applies: true or false
- queries: 2 or 3 short search phrases of 2 to 6 words, in the words a handbook would use
- done_when: what a page must say for this need to count as found

Return only JSON: {"subject": ["name", "other name"], "needs": [{"n": 1, "need": "", "applies": true, "queries": [""], "done_when": ""}]}"""

GAPS = """You check whether the pages found so far cover each need of a farmer's answer. For each need you see snippets of \
the pages found for it. Mark found=true only when a snippet clearly gives what done_when asks, for this crop and problem. \
For a need that is not found, give 2 new short search phrases (2 to 6 words) with different words: other names of the \
pest or product, the handbook's own terms, or a broader phrase.

Return only JSON: {"needs": [{"n": 1, "found": true, "queries": []}]}"""


def read_json(text: str) -> dict:
    try:
        return json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return {}


def chapter_headings(lib, chapters) -> str:
    if not chapters:
        return "(no crop chapter found)"
    doc, pages = chapters[0]
    seen = []
    for p in pages:
        for s in pagemap.label(doc, p).get("sections", []):
            if s not in seen:
                seen.append(s)
    return f"{lib.books[doc]['title']}, chapter {pagemap.label(doc, pages[0]).get('chapter', '')}: {', '.join(seen)}"


def about_crop(lib, row: dict, crop_words: list[str]) -> bool:
    if not crop_words:
        return True
    text = lib.text(row["document_id"], row["page"]).lower()
    return any(re.search(rf"\b{re.escape(w)}", text) for w in crop_words)


def search_need(lib, query: str, chapters, crop_words=()) -> list[dict]:
    rows = []
    for doc, pages in chapters[:2]:
        rows += lib.search(query, "state", doc, set(pages), 3)
    if len(rows) < 2:
        rows += lib.search(query, "state", limit=3)
    outer = []
    for tier in ("central", "general"):
        outer += [r for r in lib.search(query, tier, limit=8) if about_crop(lib, r, list(crop_words)) and not NOT_ADVICE.search(r["title"])][:2]
    mixed = []
    for k in range(max(len(rows), len(outer))):
        mixed += rows[k:k + 1] + outer[k:k + 1]
    return mixed


def interleave(lists: list[list[dict]]) -> list[dict]:
    out = []
    for k in range(max((len(x) for x in lists), default=0)):
        out += [x[k] for x in lists if k < len(x)]
    return out


def unique(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for r in rows:
        if (r["document_id"], r["page"]) not in seen:
            seen.add((r["document_id"], r["page"]))
            out.append(r)
    return out


NOT_ADVICE = re.compile(r"(?i)\breport\b|\bminutes\b|\bstate agricultural plan|research highlight|proceedings|journal|thesis|abstracts?\b|"
                        r"newsletter|training schedule|parliament question|press information|\bPIB\b|research article")


NO_SEARCH = ("conclusion", "closing")


def find(lib, question: str, crop: str, sections: list[dict], budget: int = 22, log=None) -> dict:
    chapters = lib.crop_chapters(crop, question) if crop else []
    words = lib.crop_words(crop) if crop else []
    wanted = [x for x in sections if not str(x["section"]).lower().startswith(NO_SEARCH)]
    sop = "\n".join(f"{k + 1}. {x['section']}: {(x.get('write') or '')[:220]}" for k, x in enumerate(wanted))
    ask = (f"Question: {question}\nCrop: {crop or 'unknown'}\nState: {lib.state}\n\n"
           f"Chapter headings: {chapter_headings(lib, chapters)}\n\nSOP sections:\n{sop or '(none)'}")
    plan = read_json(llm.ask(PLAN, ask, 12000, "low", log=log))
    subject = [s for s in plan.get("subject") or [] if isinstance(s, str) and s.strip()]
    got = [n for n in plan.get("needs", []) if isinstance(n, dict)]
    if wanted:
        by = {int(n.get("n") or 0): n for n in got if str(n.get("n", "")).isdigit()}
        needs = []
        for k, x in enumerate(wanted):
            n = by.get(k + 1) or {}
            if n.get("applies") is False:
                continue
            queries = [q for q in n.get("queries") or [] if q] or [f"{crop} {x['section']}"]
            needs.append({"need": n.get("need") or x["section"], "section": x["section"], "queries": queries,
                          "done_when": n.get("done_when", "")})
    else:
        needs = [dict(n, section=n.get("need", "")) for n in got if n.get("queries")][:9]
    needs = needs or [{"need": question, "section": question, "queries": [question], "done_when": "answers the question"}]
    found = [unique(interleave([search_need(lib, q, chapters, words) for q in n["queries"][:3]])) for n in needs]
    lines = []
    for k, n in enumerate(needs):
        snips = "\n".join(f"   - {r['title'][:40]} p{r['page']}: {r['snippet']}" for r in found[k][:5])
        lines.append(f"{k + 1}. need: {n['need']}\n   done_when: {n.get('done_when', '')}\n{snips or '   (nothing found)'}")
    check = read_json(llm.ask(GAPS, f"Question: {question}\nCrop: {crop}\n\n" + "\n\n".join(lines), 12000, "low", log=log))
    for g in check.get("needs", []):
        k = int(g.get("n") or 0) - 1
        if 0 <= k < len(needs) and not g.get("found"):
            needs[k]["searched_again"] = True
            found[k] = unique([r for q in (g.get("queries") or [])[:2] for r in search_need(lib, q, chapters, words)] + found[k])
    pages, seen = [], set()

    def add(r, why):
        key = (r["document_id"], r["page"])
        chapter = pagemap.label(*key).get("chapter", "")
        if pagemap.other_use(chapter, f"{question} {crop}") or NOT_ADVICE.search(r.get("title", "")):
            return
        if key not in seen and len(pages) < budget:
            seen.add(key)
            pages.append(dict(r, why=why))
    for r in lib.search(question, "state", limit=3):
        add(r, "question")
    for depth in range(max((len(x) for x in found), default=0)):
        for k, rows in enumerate(found):
            if depth < len(rows):
                add(rows[depth], f"need {k + 1}")
    return {"needs": needs, "subject": subject, "pages": pages, "chapters": [(lib.books[d]["title"], len(p)) for d, p in chapters[:2]]}
