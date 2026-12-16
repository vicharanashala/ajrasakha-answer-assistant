from __future__ import annotations

import json
import re

from .. import config
from . import layout, llm, pagemap
from .find import read_json

PICK = """You select, from numbered lines of source pages, every line a farmer's answer needs. You do not write the answer.

You get the farmer's question, the needs of a complete expert answer, and pages split into numbered lines like P3.12 \
(page 3, line 12). Some lines are broken table text: read them as table rows.

For each need, list every line that gives facts for it for exactly this crop, problem and state: products with doses, \
varieties with their yield, maturity and resistance, thresholds, timings, methods, numbers, warnings. Include a line when \
you are unsure: leaving out a needed line is worse than including an extra one. Include the line before or after when a \
fact runs over several lines or a table row continues. Do not select lines about another crop, pest, disease or region, or \
general text that does not act on this question; for look-alikes select only a line that names the sign telling them apart. \
A line marked "-- under:" belongs to that heading: never select lines under a heading for another pest, disease or crop \
type (fodder, seed crop, organic) than the one asked. For a question about a pest, disease or weed, do not select general crop husbandry \
(irrigation schedules, fertilizer doses, rotations, soil, spacing, sowing dates) unless the line itself ties it to that problem.

List useful lines that fit no need under "other", and the page numbers that have nothing for this question under "nothing".

Return only JSON: {"needs": [{"n": 1, "lines": ["P1.4", "P1.5"]}], "other": ["P2.3"], "nothing": [4]}"""

WRITE = """You are a senior extension expert at a state agricultural university. You write the answer a farmer receives, \
using only the selected source lines given to you, grouped by the sections of the team's answer structure (SOP). Each \
line starts with a bracketed number.

Structure. Follow the SOP: write its sections in the given order, and follow each section's guidance and the SOP rules \
for what goes in it and in what order. The Introduction is the first paragraph, without a heading: general information \
about what the farmer asked (what the problem is and the damage it does, or what the practice is for) and the direct \
answer, in 2 to 4 sentences. Every other section gets a short plain heading taken from the SOP section name, alone on \
its line. A section marked NO LINES FOUND gets its heading and only this sentence: Not given in the available sources. \
Where the guidance or a rule asks for a value (ETL, waiting period, dose per acre, number of sprays) that no selected \
line gives, write that the value is not given in the available sources; never guess it. Never fill a section with \
lines that do not answer it: use the sentence Not given in the available sources instead and never write a placeholder \
in square brackets. Where the SOP asks for numbered points, write each point as its own paragraph starting with its \
number, like "1. ". End with the Conclusion section: 2 to 4 sentences restating the answer, each with its bracketed \
number.

Citations. Every sentence and every numbered point ends with the bracketed number of the line it comes from, like [2]. \
A sentence without a bracketed number is deleted, also in the Conclusion, except the sentence Not given in the \
available sources. Use the words of the lines: a sentence whose words are not on the cited page is deleted.

Season and crop type. Each document is listed with its chapter, and lines may show the heading they sit under. When a \
timing, dose or practice is for one season or crop type (kharif or spring maize, grain or fodder, seed crop, organic), \
say so; never present it as true for every season or crop type. When the lines give separate advice for different \
seasons or crop types, keep them apart under the same section, each named.

Content. Every fact comes from the selected lines. Add nothing from your own knowledge. Where a STATE document and a \
CENTRAL or OTHER document give different advice for the same purpose, give the state advice and use the others only for \
what the state document does not cover.

Numbers. Copy every dose, quantity, unit, date, day count and percentage exactly as the line gives it, together with the \
crop, stage or situation it is for. Never add, combine, convert, average or compute numbers, and never join doses from \
different lines into one new dose. For each variety give its name with its yield, maturity, height and resistance as \
its lines give them; never describe a variety without its name. For products give the active ingredient and formulation \
with dose and water, never a brand.

Style. Plain words a farmer understands, sentences of 12 to 25 words, no bold. Say each thing once. Apart from the \
bracketed numbers, never mention pages, lines, sources or books."""

GAP = "Not given in the available sources."
GAP_ONLY = re.compile(r"(?i)\bnot given in the available sources\b")
GAP_TEXT = re.compile(r"(?i)\(?[^.()]*?\bnot given in the available sources\b[^.()]*\)?|\b(?:ETL|crosses?|threshold|value|below|rotate|groups?)\b")

SPLIT = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(•\d])|\s*•\s*")
JOINS = re.compile(r"(?:It|Its|They|Their|This|These|Both|Each|The (?:variety|crop|pest|disease))\b|[a-z(]")
NUM = re.compile(r"\d+(?:[.,]\d+)?")
CITE = re.compile(r"\[(\d+)\]")


KINDS = ("pest", "disease", "weed")
PROBLEM = re.compile(r"(?i)\b((?:[a-z]+[ -]){0,2}(?:borer|bug|rot|wilt|rust|blight|smut|fly|flies|hopper|aphids?|mites?|termites?|"
                     r"scale|caterpillar|worm|mildew|spot|mosaic|scald|stripe|weevil|thrips|jassid|beetle|virus|nematode)s?)\b")
STOP = {"of", "the", "and", "a", "in", "on", "to", "for", "with", "leaf", "stem", "shoot", "top", "root", "plant", "crop"}


def known_problems() -> list[str]:
    path = config.LOCAL_NAMES
    entries = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    names = {re.sub(r"\s*\(.*?\)", "", e["standard_name"]).strip().lower() for e in entries if e.get("type") in KINDS}
    return sorted((n for n in names if len(n) > 3), key=len, reverse=True)


KNOWN = known_problems()


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOP}


def off_topic(line: str, subject: list[str], crop: str = "") -> bool:
    if not subject:
        return False
    low = line.lower()
    mine = set().union(*(words(s) for s in subject)) - words(crop)
    if any(s.lower() in low for s in subject) or (mine and mine <= words(low)):
        return False
    named = [n for n in KNOWN if n in low] + [m.group(1).lower() for m in PROBLEM.finditer(line)]
    return any(words(n) for n in named) and not any(s.lower() in n for n in named for s in subject)


def lines_of(text: str) -> list[str]:
    flat = re.sub(r"[ \t]+", " ", re.sub(r"-\n(?=[a-z])", "", text or ""))
    flat = re.sub(r"\n(?=[a-z(])", " ", flat)
    out = []
    for block in flat.split("\n"):
        for piece in SPLIT.split(block):
            piece = piece.strip(" •\t")
            if not piece:
                continue
            if out and (len(out[-1]) < 40 or len(piece) < 25 or JOINS.match(piece)) and len(out[-1]) + len(piece) < 500:
                out[-1] += " " + piece
            else:
                out.append(piece)
    return [u for u in out if re.search(r"[A-Za-z]{3}", u)]


LEAD = re.compile(r"^\s*(?:\d{1,2}\.|[ivxIVX]{1,4}\.|\([a-z]\))?\s*([A-Z][A-Za-z'’ -]{2,50}?)\s*(?:\([A-Z][a-z]+ [a-z]+[^)]{0,40}\))?\s*:")


def owners(lines: list[str]) -> list[str]:
    out, current = [], ""
    for u in lines:
        m = LEAD.match(u)
        if m and len(m.group(1).split()) <= 6:
            current = m.group(1).strip()
        elif is_heading(u) and len(u) < 60:
            current = u.strip()
        out.append(current)
    return out


def page_lines(page: dict, stored: str) -> tuple[list[str], list[str]]:
    segs = layout.segments(page["document_id"], page["page"], stored or "")
    if not segs:
        found = lines_of(stored)
        return found, owners(found)
    carry = layout.last_heading(page["document_id"], page["page"])
    out, own = [], []
    for head, text in segs:
        for piece in lines_of(text):
            out.append(piece)
            own.append(head or carry)
    return out, own


def page_block(k: int, page: dict, lines: list[str], own: list[str] | None = None) -> str:
    lab = pagemap.label(page["document_id"], page["page"])
    where = " > ".join(x for x in [page["title"][:70], lab.get("chapter", ""), ", ".join(lab.get("sections", []))] if x)
    kind = {"central": "CENTRAL", "general": "OTHER"}.get(page["tier"], "STATE")
    rows, last = [], ""
    for j, (u, o) in enumerate(zip(lines, own or owners(lines))):
        if o and o != last:
            rows.append(f"-- under: {o}")
            last = o
        rows.append(f"P{k}.{j + 1} {u}")
    return f"=== Page {k} ({kind}) {where}\n" + "\n".join(rows)


def pick(question, crop, state, needs, pages, lines, batch=8, log=None, own=None):
    need_text = "\n".join(f"{n + 1}. {x['need']}" for n, x in enumerate(needs))
    chosen = {n: set() for n in range(len(needs))}
    other, nothing = set(), set()

    def ref(x):
        m = re.fullmatch(r"P(\d+)\.(\d+)", str(x).strip())
        k, j = (int(m.group(1)) - 1, int(m.group(2)) - 1) if m else (-1, -1)
        return (k, j) if 0 <= k < len(lines) and 0 <= j < len(lines[k]) else None
    for start in range(0, len(pages), batch):
        body = "\n\n".join(page_block(k + 1, pages[k], lines[k], own[k] if own else None) for k in range(start, min(len(pages), start + batch)))
        got = read_json(llm.ask(PICK, f"Question: {question}\nCrop: {crop}\nState: {state}\n\nNeeds:\n{need_text}\n\n{body}",
                                16000, "low", log=log))
        for g in got.get("needs", []):
            n = int(g.get("n") or 0) - 1
            if n in chosen:
                chosen[n] |= {r for r in map(ref, g.get("lines") or []) if r}
        other |= {r for r in map(ref, got.get("other") or []) if r}
        nothing |= {int(x) for x in got.get("nothing") or [] if str(x).isdigit()}
    return chosen, other, nothing


def number_problems(sentence: str, source: str) -> list[str]:
    have = {n.replace(",", "") for n in NUM.findall(source)}
    have |= {n.rstrip("0").rstrip(".") for n in have if "." in n}
    body = CITE.sub("", sentence)
    return [n for n in NUM.findall(body) if n.replace(",", "") not in have and n.replace(",", "").rstrip("0").rstrip(".") not in have]


def is_heading(line: str) -> bool:
    s = line.strip()
    return bool(s) and len(s) < 80 and not re.search(r"[.!?\]]$", s)


COMMON = set("""that this these those with from into onto when then than there their they them have has had been being were
which while where what also only more most less such other each every both either very much many should would could
will shall must about after before during within without under over between against through first second third same
your farmer farmers crop crops field fields plant plants apply applied give given used using make made help helps keep
time times good well best recommended recommend control controls manage management follow following another option options include includes including also alternatively""".split())
CLOSING = "For specific recommendations, please contact your nearest Krishi Vigyan Kendra (KVK) or Block Agriculture Office."


def stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]{4,}", re.sub(r"(?<=[a-z])-\s?(?=[a-z])", "", text.lower())) if w not in COMMON}


def unsupported(sentence: str, source: str, need: float = 0.75) -> list[str]:
    mine = stems(CITE.sub("", sentence))
    have = stems(source)
    missing = sorted(mine - have)
    return missing if mine and len(missing) > (1 - need) * len(mine) else []


ITEM = re.compile(r"^(\d{1,2}[.)])\s+")


def check(text: str, texts: list[str]) -> tuple[str, list[dict]]:
    out, dropped = [], []
    for para in text.split("\n"):
        s = para.strip().strip("*").strip()
        if not s or s.startswith("For specific recommendations"):
            continue
        if is_heading(s) and not ITEM.match(s):
            out.append(s.strip("#").strip())
            continue
        mark = ITEM.match(s)
        if mark:
            s = s[mark.end():]
        keep = []
        for sent in re.split(r"(?<=[.!?\]])\s+(?=[A-Z])", s):
            refs = [int(x) for x in CITE.findall(sent)]
            if not refs and GAP_ONLY.search(sent) and not NUM.search(sent):
                keep.append(sent)
                continue
            if not refs:
                refs = [k + 1 for k in range(len(texts)) if stems(GAP_TEXT.sub("", sent)) and texts[k] and not number_problems(sent, texts[k])
                        and not unsupported(GAP_TEXT.sub("", sent), texts[k])][:1]
                if refs:
                    sent = sent.rstrip() + f" [{refs[0]}]" if not sent.rstrip().endswith(".") else sent.rstrip()[:-1] + f" [{refs[0]}]."
            source = " ".join(texts[r - 1] for r in refs if 0 < r <= len(texts))
            if not refs or not source:
                dropped.append({"sentence": sent, "why": "no source cited"})
                continue
            bad = number_problems(sent, source)
            if bad:
                dropped.append({"sentence": sent, "why": f"numbers not on the cited page: {bad}"})
                continue
            words = unsupported(GAP_TEXT.sub("", sent), source)
            if words:
                dropped.append({"sentence": sent, "why": f"words not on the cited page: {words}"})
                continue
            keep.append(sent)
        if keep:
            out.append((mark.group(1) + " " if mark else "") + " ".join(keep))
    count = 0
    for k, line in enumerate(out):
        item = ITEM.match(line)
        if item:
            count += 1
            out[k] = f"{count}. " + line[item.end():]
        elif is_heading(line):
            count = 0
    body = []
    for k, line in enumerate(out):
        nxt = out[k + 1] if k + 1 < len(out) else ""
        if is_heading(line) and not ITEM.match(line) and (not nxt or (is_heading(nxt) and not ITEM.match(nxt))):
            continue
        body.append(line)
    return "\n\n".join(body + [CLOSING]) if body else "", dropped


def write(question, crop, state, needs, pages, texts, log=None, example: str = "", subject=(), sop=None) -> dict:
    built = [page_lines(p, t) for p, t in zip(pages, texts)]
    lines = [b[0] for b in built]
    own = [b[1] for b in built]
    chosen, other, nothing = pick(question, crop, state, needs, pages, lines, log=log, own=own)
    asked = f"{question} {crop}"

    def wrong(k, j):
        chapter = pagemap.label(pages[k]["document_id"], pages[k]["page"]).get("chapter", "")
        topic = own[k][j] or lines[k][j]
        named = any(x.lower() in lines[k][j].lower() for x in subject)
        return (off_topic(topic, list(subject), crop) and not named) or bool(pagemap.other_use(f"{chapter} {own[k][j]}", asked))
    removed = [lines[k][j] for refs in list(chosen.values()) + [other] for k, j in refs if wrong(k, j)]
    chosen = {n: {(k, j) for k, j in refs if not wrong(k, j)} for n, refs in chosen.items()}
    other = {(k, j) for k, j in other if not wrong(k, j)}

    def row(k, j):
        head = own[k][j]
        return f"[{k + 1}] {lines[k][j]}" + (f"   (under: {head})" if head and not lines[k][j].startswith(head) else "")
    groups, used = [], set()
    for n, need in enumerate(needs):
        refs = chosen.get(n, set())
        used |= {k for k, _ in refs}
        body = "\n".join(row(k, j) for k, j in sorted(refs)) or "NO LINES FOUND"
        groups.append(f"SECTION: {need.get('section') or need['need']}\nLOOKING FOR: {need['need']}\n{body}")
    extra = other - set().union(*chosen.values()) if chosen else other
    if extra:
        used |= {k for k, _ in extra}
        groups.append("OTHER USEFUL LINES (use them in the section where they fit)\n" + "\n".join(row(k, j) for k, j in sorted(extra)))
    if not used:
        return {"answer": "", "draft": "", "dropped": [], "chosen": {}, "nothing": sorted(nothing)}

    def chapter(k):
        ch = pagemap.label(pages[k]["document_id"], pages[k]["page"]).get("chapter", "")
        return f" > chapter: {ch}" if ch else ""
    docs = "\n".join(f"[{k + 1}] { {'central': 'CENTRAL', 'general': 'OTHER'}.get(pages[k]['tier'], 'STATE') }: {pages[k]['title'][:80]}{chapter(k)}"
                     for k in sorted(used))
    sop = sop or {}
    outline = "\n".join(f"- {x['section']}: {x.get('write') or ''}" for x in sop.get("sections", [])
                        if not str(x["section"]).lower().startswith("closing"))
    rules = "\n".join(f"- {r}" for r in sop.get("rules", []))
    ask = (f"Question: {question}\nCrop: {crop}\nState: {state}\n\n"
           + (f"SOP: {sop.get('sub_category', '')}\nSections in order, with what each must contain:\n{outline}\n\n" if outline else "")
           + (f"SOP rules:\n{rules}\n\n" if rules else "")
           + f"Documents:\n{docs}\n\nSELECTED LINES BY SECTION\n\n" + "\n\n".join(groups)
           + (f"\n\nEXPERT EXAMPLE of another question, only for depth and style:\n{example}" if example else ""))
    draft = llm.ask(WRITE, ask, 32000, "low", log=log)
    text, dropped = check(draft, texts)
    return {"answer": text, "draft": draft, "dropped": dropped, "nothing": sorted(nothing), "off_topic": removed,
            "chosen": {needs[n]["need"]: len(v) for n, v in chosen.items()}, "pages_used": sorted(k + 1 for k in used),
            "page_lines": {k + 1: [lines[k][j] for kk, j in sorted(set().union(other, *chosen.values())) if kk == k]
                           for k in used}}
