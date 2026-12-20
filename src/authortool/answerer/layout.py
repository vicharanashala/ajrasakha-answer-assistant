from __future__ import annotations

import functools
import re
import statistics

from .. import config

try:
    import fitz
except ImportError:
    fitz = None


def bold(span: dict) -> bool:
    font = span.get("font", "").lower()
    return bool(span.get("flags", 0) & 16) or "bold" in font or "black" in font or "heavy" in font


def stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower())}


@functools.lru_cache(maxsize=64)
def document(doc_id: str):
    path = config.FILES / f"{doc_id}.pdf"
    if fitz is None or not path.is_file():
        return None
    try:
        return fitz.open(path)
    except Exception:
        return None


def ordered_blocks(page) -> list:
    width = page.rect.width
    blocks = []
    for b in page.get_text("dict").get("blocks", []):
        if b.get("type") != 0:
            continue
        rows = [[s for s in line["spans"] if s["text"].strip()] for line in b.get("lines", [])]
        rows = [r for r in rows if r]
        if rows:
            blocks.append((b["bbox"], rows))
    out, band = [], []

    def flush():
        band.sort(key=lambda x: (int(x[0][0] // (width / 3)), x[0][1]))
        out.extend(band)
        band.clear()
    for b in sorted(blocks, key=lambda x: x[0][1]):
        if b[0][2] - b[0][0] > 0.62 * width:
            flush()
            out.append(b)
        else:
            band.append(b)
    flush()
    return out


MARK = re.compile(r"\s*(?:\d{1,2}[.)]?|[ivxIVX]{1,4}[.)]|\([a-z0-9]{1,3}\)|[•\-–])?\s*")


NUMBERED = re.compile(r"^\s*(?:\d{1,2}[.)]|[ivxIVX]{1,4}[.)]|\([a-z0-9]{1,3}\))\s*")


def heading_of(row: list[dict], body: float) -> tuple[str, bool]:
    while row and MARK.fullmatch(row[0]["text"]):
        row = row[1:]
    text = "".join(s["text"] for s in row).strip()
    lead = ""
    for s in row:
        if not bold(s):
            break
        lead += s["text"]
    rest = text[len(lead.strip()):].lstrip()
    lead = lead.strip()
    if lead and len(lead) < 90 and (lead.endswith(":") or re.match(r"(?:\([^)]{0,60}\))?\s*:", rest)) and len(text) > len(lead) + 1:
        return lead.rstrip(":").strip(), True
    sizes = [s["size"] for s in row]
    if (all(bold(s) for s in row) and 2 < len(text) < 70 and not re.search(r"[.,;]$", text)
            and re.search(r"[A-Za-z]{3}", text) and min(sizes) >= body - 0.3):
        return text.rstrip(":").strip(), False
    return "", False


@functools.lru_cache(maxsize=4096)
def segments(doc_id: str, number: int, stored: str = "") -> tuple | None:
    doc = document(doc_id)
    if doc is None or not 0 < number <= doc.page_count:
        return None
    page = doc[number - 1]
    blocks = ordered_blocks(page)
    spans = [s for _, rows in blocks for r in rows for s in r]
    if not spans:
        return None
    body = statistics.median(s["size"] for s in spans for _ in range(max(1, len(s["text"]) // 10)))
    out, current, text = [], "", []

    def close():
        if text:
            out.append((current, "\n".join(re.sub(r"(?<=[a-z])- (?=[a-z])", "", " ".join(b)) for b in text if b)))
    for _, rows in blocks:
        text.append([])
        for row in rows:
            head, runin = heading_of(row, body)
            line = "".join(s["text"] for s in row).strip()
            reset = re.match(r"(?i)^(?:in order to |to )(?:control|manage|prevent|monitor)\s+([a-z -]{3,42})(?=[,:])", line)
            if reset and not head:
                head, runin = reset.group(1).strip(), True
            if head:
                head = NUMBERED.sub("", head)
                close()
                current, text = head, [[line] if runin else []]
            else:
                text[-1].append(line)
    close()
    flat = " ".join(t for _, t in out)
    if stored and len(stems(stored)) > 20 and len(stems(stored) & stems(flat)) < 0.6 * len(stems(stored)):
        return None
    return tuple(out)


def last_heading(doc_id: str, number: int) -> str:
    segs = segments(doc_id, number - 1) if number > 1 else None
    return next((h for h, _ in reversed(segs) if h), "") if segs else ""


@functools.lru_cache(maxsize=256)
def dose_grid(doc_id, number):
    doc = document(doc_id)
    if not doc or not 0 < number <= len(doc):
        return ()
    page = doc[number - 1]
    if not hasattr(page, "find_tables"):
        return ()
    from .products import CODE, DOSE
    result = []
    for grid in page.find_tables().tables:
        if grid.col_count != 2:
            continue
        rows = [tuple(" ".join(page.get_text("text", clip=c).split()) if c else ""
                      for c in row.cells) for row in grid.rows]
        if sum(bool(CODE.search(name) and re.fullmatch(DOSE, dose)) for name, dose in rows) < 2:
            continue
        scope = ""
        for name, dose in rows:
            if name and not dose and not re.match(r"^(?:[A-Z]|\d+)[.)]\s", name):
                scope = name
            if CODE.search(name) and re.fullmatch(DOSE, dose):
                result.append((scope, name, dose))
    return tuple(result)
