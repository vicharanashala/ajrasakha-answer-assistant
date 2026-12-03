"""PDF -> pages and citable passages with page, bbox and an extraction-quality flag.

Government PoPs are often scans with an OCR text layer, so ruled-line table detection finds
nothing and digits can be wrong. The parser therefore (1) flags pages by how trustworthy their
text layer is, (2) drops repeated stamps/headers, (3) rebuilds tables from word geometry, and
(4) merges tiny text blocks into passages that are big enough to embed and to cite.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

MIN_WORDS, MAX_WORDS = 40, 200
CELL_GAP = 14.0          # points of whitespace that separate two cells on one line
ANCHOR_TOL = 12.0        # points within which cell left edges share a column
MARGIN = 0.12            # top/bottom fraction of the page searched for repeated boilerplate
SPARSE_CHARS = 25
SCAN_COVER = 0.6         # an image covering this share of the page marks an OCR text layer


@dataclass
class Page:
    number: int
    text: str
    width: float
    height: float
    chars: int
    quality: str  # ok | ocr_layer | no_text


@dataclass
class Passage:
    page: int
    ordinal: int
    kind: str  # text | table_row | table
    text: str
    bbox: tuple[float, float, float, float]
    locator: str
    extraction: str  # text_layer | geometry
    quality: str


@dataclass
class Parsed:
    pages: list[Page]
    passages: list[Passage]
    boilerplate_blocks: int = 0
    notes: list[str] = field(default_factory=list)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _union(boxes):
    return (min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes))


def _overlap(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    return w * h / area


def _scan_cover(page) -> float:
    area = page.rect.width * page.rect.height
    covered = 0.0
    for info in page.get_image_info():
        x0, y0, x1, y1 = info["bbox"]
        covered = max(covered, max(0.0, min(x1, page.rect.x1) - max(x0, page.rect.x0)) *
                      max(0.0, min(y1, page.rect.y1) - max(y0, page.rect.y0)))
    return covered / area if area else 0.0


def _signature(text: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"[a-z]{4,}", text.casefold()))


def _boilerplate(page_blocks: list[list[tuple]], heights: list[float]) -> set[tuple[int, int]]:
    """(page_index, block_no) of blocks that repeat in the top/bottom margin on many pages."""
    n = len(page_blocks)
    need = max(3, math.ceil(0.25 * n))
    margin_items = []
    for p, blocks in enumerate(page_blocks):
        h = heights[p]
        for b in blocks:
            if b[6] != 0:
                continue
            yc = (b[1] + b[3]) / 2
            if yc < MARGIN * h or yc > (1 - MARGIN) * h:
                sig = _signature(b[4])
                if len(sig) >= 3:
                    margin_items.append((p, b[5], round(yc / h * 25), sig))
    flagged = set()
    for i, (p, bn, bucket, sig) in enumerate(margin_items):
        pages = {p}
        for q, _, bucket2, sig2 in margin_items:
            if q != p and abs(bucket - bucket2) <= 1 and len(sig & sig2) / max(len(sig | sig2), 1) >= 0.5:
                pages.add(q)
        if len(pages) >= need:
            flagged.add((p, bn))
    return flagged


_MARKER = re.compile(r"^(?:[ivxlc]+|\d{1,2}|[a-z])[).]$", re.IGNORECASE)


def _lines(words):
    ordered = sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines = []
    for w in ordered:
        yc, h = (w[1] + w[3]) / 2, w[3] - w[1]
        if lines and abs(yc - lines[-1]["yc"]) <= max(3.0, 0.5 * h):
            lines[-1]["words"].append(w)
            n = len(lines[-1]["words"])
            lines[-1]["yc"] += (yc - lines[-1]["yc"]) / n
        else:
            lines.append({"yc": yc, "words": [w]})
    for line in lines:
        line["words"].sort(key=lambda w: w[0])
        cells, cur = [], [line["words"][0]]
        for w in line["words"][1:]:
            if w[0] - cur[-1][2] > CELL_GAP:
                cells.append(cur)
                cur = [w]
            else:
                cur.append(w)
        cells.append(cur)
        line["cells"] = [{"x0": c[0][0], "x1": c[-1][2], "y0": min(w[1] for w in c),
                          "y1": max(w[3] for w in c), "text": " ".join(w[4] for w in c)} for c in cells]
        # A list marker such as "iv)" or "a)" is not a column: fold it into the next cell.
        if len(line["cells"]) >= 2 and _MARKER.match(line["cells"][0]["text"]):
            first, second = line["cells"][0], line["cells"][1]
            second["text"] = first["text"] + " " + second["text"]
            second["x0"] = first["x0"]
            del line["cells"][0]
        line["h"] = max(w[3] - w[1] for w in line["words"])
        line["y0"] = min(w[1] for w in line["words"])
        line["y1"] = max(w[3] for w in line["words"])
    return lines


def _anchors(tab_lines):
    xs = sorted(c["x0"] for ln in tab_lines for c in ln["cells"])
    groups = []
    for x in xs:
        if groups and x - groups[-1][-1] <= ANCHOR_TOL:
            groups[-1].append(x)
        else:
            groups.append([x])
    return [sum(g) / len(g) for g in groups if len(g) >= 2]


def _nearest(anchors, x):
    return min(range(len(anchors)), key=lambda i: abs(anchors[i] - x))


def geometry_tables(words, page_width: float = 600.0) -> list[dict]:
    """Rebuild ruled-or-unruled tables from word positions. Returns
    [{"bbox", "header", "rows": [[cell,...]]}] with one cell per column anchor.

    A run of lines is a table when it has at least three multi-cell lines sharing at least two
    column anchors. A single-cell line continues the run only if it is narrow, sits under a
    known column and follows closely; a wide line is prose and ends the table."""
    lines = _lines(words)
    tables, i = [], 0
    while i < len(lines):
        if len(lines[i]["cells"]) < 2:
            i += 1
            continue
        run, j = [lines[i]], i + 1
        while j < len(lines):
            ln, prev = lines[j], run[-1]
            gap = ln["y0"] - prev["y1"]
            if gap > 2.5 * max(ln["h"], prev["h"]):
                break
            if len(ln["cells"]) >= 2:
                run.append(ln)
                j += 1
                continue
            cell = ln["cells"][0]
            anchors_now = _anchors([r for r in run if len(r["cells"]) >= 2])
            narrow = (cell["x1"] - cell["x0"]) < 0.4 * page_width
            under_column = any(abs(cell["x0"] - a) <= ANCHOR_TOL for a in anchors_now)
            if narrow and under_column and gap < 1.0 * ln["h"] and not _is_heading(cell["text"]):
                run.append(ln)
                j += 1
            else:
                break
        tab_lines = [ln for ln in run if len(ln["cells"]) >= 2]
        anchors = _anchors(tab_lines)
        if len(tab_lines) >= 3 and len(anchors) >= 2 and len(tab_lines) >= 0.5 * len(run):
            rows = []
            for ln in run:
                if len(ln["cells"]) >= 2 or not rows:
                    row = [""] * len(anchors)
                    for c in ln["cells"]:
                        k = _nearest(anchors, c["x0"])
                        row[k] = (row[k] + " " + c["text"]).strip()
                    rows.append(row)
                else:  # continuation of the previous row's cell(s)
                    for c in ln["cells"]:
                        k = _nearest(anchors, c["x0"])
                        rows[-1][k] = (rows[-1][k] + " " + c["text"]).strip()
            box = (min(c["x0"] for ln in run for c in ln["cells"]), min(ln["y0"] for ln in run),
                   max(c["x1"] for ln in run for c in ln["cells"]), max(ln["y1"] for ln in run))
            complete = sum(bool(c) for c in rows[0]) >= 0.6 * len(anchors)
            tables.append({"bbox": box, "header": rows[0], "rows": rows[1:], "header_ok": complete})
            i = j
        else:
            i += 1
    return tables


def _is_heading(text: str) -> bool:
    t = norm(text)
    words = t.split()
    return (len(words) <= 12 and (t.endswith(":") or t.isupper() or
                                  bool(re.match(r"^(?:[ivxlc]+|\d+|[a-z])[).]\s", t, re.I))))


def parse_pdf(path: Path) -> Parsed:
    pdf = pymupdf.open(path)
    if not 1 <= pdf.page_count <= 3000:
        raise ValueError("PDF page count out of range")
    page_blocks, heights = [], []
    for page in pdf:
        page_blocks.append(page.get_text("blocks"))
        heights.append(page.rect.height)
    boiler = _boilerplate(page_blocks, heights)

    pages: list[Page] = []
    passages: list[Passage] = []
    notes: list[str] = []
    for index, page in enumerate(pdf):
        number = index + 1
        text = page.get_text()
        chars = len(text.strip())
        cover = _scan_cover(page)
        quality = "no_text" if chars < SPARSE_CHARS else ("ocr_layer" if cover >= SCAN_COVER else "ok")
        pages.append(Page(number, text, page.rect.width, page.rect.height, chars, quality))
        if quality == "no_text":
            continue
        skip_blocks = {bn for (p, bn) in boiler if p == index}
        words = [w for w in page.get_text("words") if w[5] not in skip_blocks]
        ordinal = 0
        tables = geometry_tables(words, page.rect.width)
        for table_no, table in enumerate(tables, 1):
            header = table["header"]
            for row_no, row in enumerate(table["rows"], 1):
                cells = [f"{h}: {c}" if table["header_ok"] and h and c else c for h, c in zip(header, row)]
                content = " | ".join(c for c in cells if c)
                if not content:
                    continue
                ordinal += 1
                passages.append(Passage(number, ordinal, "table_row", content, table["bbox"],
                                        f"table {table_no}, row {row_no}", "geometry",
                                        "low" if quality != "ok" else "ok"))
            whole = "\n".join(" | ".join(c for c in r if c) for r in [header, *table["rows"]])
            if not table["header_ok"]:
                notes.append(f"page {number} table {table_no}: incomplete header, cells not qualified")
            ordinal += 1
            passages.append(Passage(number, ordinal, "table", whole, table["bbox"], f"table {table_no}",
                                    "geometry", "low" if quality != "ok" else "ok"))
        table_boxes = [t["bbox"] for t in tables]
        pending: list[tuple] = []

        def flush():
            nonlocal ordinal, pending
            if not pending:
                return
            text_ = norm(" ".join(b[4] for b in pending))
            if len(text_.split()) >= 3:
                ordinal += 1
                passages.append(Passage(number, ordinal, "text", text_, _union([b[:4] for b in pending]),
                                        "", "text_layer", quality))
            pending = []

        for b in sorted(page_blocks[index], key=lambda b: (round(b[1]), b[0])):
            if b[6] != 0 or b[5] in skip_blocks or not norm(b[4]):
                continue
            if any(_overlap(b[:4], tb) > 0.5 for tb in table_boxes):
                flush()
                continue
            size = len(norm(" ".join(x[4] for x in pending)).split())
            words_here = len(norm(b[4]).split())
            if pending and (size + words_here > MAX_WORDS or (_is_heading(b[4]) and size >= MIN_WORDS)):
                flush()
            pending.append(b)
        flush()
    return Parsed(pages, passages, len(boiler), notes)
