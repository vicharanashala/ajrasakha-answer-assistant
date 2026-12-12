from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

MIN_WORDS, MAX_WORDS = 40, 200
CELL_GAP = 14.0
ANCHOR_TOL = 12.0
MARGIN = 0.12
SPARSE_CHARS = 25
SCAN_COVER = 0.6


@dataclass
class Page:
    number: int
    text: str
    width: float
    height: float
    chars: int
    quality: str


@dataclass
class Passage:
    page: int
    ordinal: int
    kind: str
    text: str
    bbox: tuple[float, float, float, float]
    locator: str
    extraction: str
    quality: str


@dataclass
class Parsed:
    pages: list[Page]
    passages: list[Passage]
    boilerplate_blocks: int = 0
    notes: list[str] = field(default_factory=list)

PDF_LOCK = threading.RLock()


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
                else:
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


def _cell(text) -> str:
    text = (text or "").replace("\xad\n", "").replace("\xad ", "").replace("\xad", "")
    text = re.sub(r"\bP\s*O\s*\n\s*2\s+5\b", "P2O5", text)
    text = re.sub(r"\bK\s*O\s*\n\s*2\b", "K2O", text)
    text = " ".join(text.split())
    return re.sub(r"([a-z])- ([a-z])", r"\1\2", text)


def _numeric(text: str) -> bool:
    return bool(re.fullmatch(r"[\d.,\-–/#*%()\s]+", text)) and bool(re.search(r"[\d#\-–]", text))


def _value(text: str) -> str:
    if re.fullmatch(r"[#*]+", text):
        return f"no amount in the table, see the note marked {text}"
    if re.fullmatch(r"[-–—]+", text):
        return "none (the source recommends nothing here)"
    return text


def table_lines(rows: list[list]) -> list[str]:
    rows = [[_cell(c) for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]

    def is_data(r):
        filled = [c for c in r[1:] if c]
        return bool(filled) and sum(_numeric(c) for c in filled) * 2 >= len(filled)

    def is_section(r):
        return bool(r[0]) and not any(r[1:])

    n_head = 1
    while n_head < len(rows) and not rows[n_head][0] and any(rows[n_head][1:]) and not is_data(rows[n_head]):
        n_head += 1
    first_data = next((i for i, r in enumerate(rows) if is_data(r)), None)
    if first_data and all(not is_section(r) for r in rows[:first_data]):
        n_head = max(n_head, first_data)
    head = [r[:] for r in rows[:n_head]]
    for r in head[:-1]:
        for j in range(1, width):
            if not r[j] and r[j - 1]:
                r[j] = r[j - 1]
    if n_head > 1:
        last = head[-1]
        for j in range(2, width):
            if not last[j] and last[j - 1] and head[0][j] == head[0][j - 1]:
                last[j] = last[j - 1]
    groups, leaves = [], []
    for j in range(width):
        parts = []
        for r in head:
            if r[j] and r[j] not in parts:
                parts.append(r[j])
        leaves.append(parts[-1] if parts else f"column {j + 1}")
        groups.append(" - ".join(parts[:-1]))
    names = []
    for j in range(width):
        leaf = leaves[j]
        if re.match(r"(?i)or\b", leaf) and j > 0:
            leaf = f"{leaf[2:].strip()} (alternative to {re.sub(r'(?i)^or ', '', leaves[j - 1])})"
        elif re.search(r"(?i)\bor$", leaf) and j + 1 < width:
            leaf = f"{leaf[:-2].strip()} (alternative to {leaves[j + 1]})"
        names.append(f"{leaf} [{groups[j]}]" if groups[j] else leaf)
    body = rows[n_head:]
    labelled = sum(bool(r[0]) and not _numeric(r[0]) for r in body) * 2 >= sum(bool(r[0]) for r in body) > 0
    start = 1 if labelled or not any(r[0] for r in body) else 0
    out = ["Table columns: " + " | ".join(names)]
    section, label = "", ""
    for r in body:
        if is_section(r) and start == 1:
            section = r[0]
            out.append(f"Table section: {section}")
            continue
        if start == 1 and r[0]:
            label = r[0]
        cells = [f"{names[j]} = {_value(r[j])}" for j in range(start, width) if r[j]]
        if not cells:
            continue
        lead = ", ".join(x for x in (section, label) if x) if start == 1 else ""
        out.append("Table row" + (f" ({lead})" if lead else "") + ": " + "; ".join(cells))
    return out


MAJOR_USES_HEAD = re.compile(r"(?i)^(crop|name of commodity|common name|a\.\s*i|formulation|dilution|waiting|"
                             r"dosage|dose|agricultural use|exposure|aeration)")


def _major_uses_rows(page) -> list[list[str]]:
    rows = []
    for t in sorted(page.find_tables().tables, key=lambda t: t.bbox[1]):
        rows += [[_cell(c) for c in r if _cell(c)] for r in t.extract()]
    return [r for r in rows if r]


FORMULATION_CODE = re.compile(r"(?i:\d\s*%|\d\s*g\s*/\s*l\b)|\b(EC|SC|WP|WG|WDG|SG|SP|GR|DP|SL|DF|FS|WS|EW|OD|ZC|CS|SE|ME|AS|ES|G|L|"
                              r"Tablet|Pouch|Paste|Granules?|Powder)\b")


def _is_product(row: list[str]) -> bool:
    return (len(row) == 1 and len(row[0]) < 120 and not _numeric(row[0]) and not MAJOR_USES_HEAD.match(row[0])
            and bool(FORMULATION_CODE.search(row[0])))


def major_uses_lines(rows: list[list[str]], product: str = "") -> tuple[list[str], str]:
    out, crop = [], ""
    for r in rows:
        if _is_product(r):
            product, crop = r[0], ""
            continue
        if any(MAJOR_USES_HEAD.match(c) for c in r) or len(r) < 2:
            continue
        if _numeric(r[1]) or r[1] == "-":
            pest, values = r[0], r[1:]
        elif len(r) >= 3:
            crop, pest, values = r[0], r[1], r[2:]
        else:
            continue
        names = ["a.i. (g per ha)", "formulation (g or mL per ha)", "water (litres per ha)",
                 "waiting period / PHI (days)"][-len(values):] if len(values) <= 4 else []
        if names and len(values) == 3 and not _phi_like(values[-1]):
            names = names[:0] + ["a.i. (g per ha)", "formulation (g or mL per ha)", "water (litres per ha)"]
        if names:
            parts = [f"{n} = {v}" for n, v in zip(names, values)]
        else:
            parts = [f"values = {' | '.join(values)}"]
        out.append(f"Product {product or 'not named'}; crop {crop}; pest or disease {pest}; " + "; ".join(parts))
    return out, product


def _phi_like(value: str) -> bool:
    numbers = [int(n) for n in re.findall(r"\d+", value)]
    return value.strip() in {"-", "NA", "N.A.", "Nil"} or (
        bool(numbers) and all(n <= 365 for n in numbers) and bool(re.fullmatch(r"[\d\s\-–()days.]+", value)))


def major_uses_document(path: Path) -> list[tuple[int, str]]:
    out, product = [], ""
    with pymupdf.open(path) as pdf:
        for n in range(pdf.page_count):
            lines, product = major_uses_lines(_major_uses_rows(pdf[n]), product)
            out += [(n + 1, line) for line in lines]
    return out


def _last_product(pdf, upto: int) -> str:
    for n in range(upto - 1, -1, -1):
        found = [r[0] for r in _major_uses_rows(pdf[n]) if _is_product(r)]
        if found:
            return found[-1]
    return ""


def is_major_uses(pdf) -> bool:
    text = " ".join(" ".join(pdf[n].get_text() for n in range(min(3, pdf.page_count))).lower().split())
    return bool(re.search(r"major uses? of (bio-)?pesticide", text)) or (
        "waiting period" in text and "dilution in water" in text)


def reading_text(path: Path, page_number: int) -> str | None:
    try:
        with pymupdf.open(path) as pdf:
            if not 1 <= page_number <= pdf.page_count:
                return None
            page = pdf[page_number - 1]
            if is_major_uses(pdf):
                lines, _ = major_uses_lines(_major_uses_rows(page), _last_product(pdf, page_number - 1))
                head = "Major uses of pesticides (CIB&RC, PPQS): registered crop, pest, dose per hectare and waiting period"
                return "\n".join([head, *lines]) if lines else None
            tables = [t for t in page.find_tables().tables if t.row_count >= 2 and t.col_count >= 2]
            if not tables:
                return None
            boxes = [pymupdf.Rect(t.bbox) for t in tables]
            rendered = ["\n".join(["[Table]", *table_lines(t.extract()), "[End of table]"]) for t in tables]
            out, done = [], set()
            for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
                centre = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
                inside = next((i for i, b in enumerate(boxes) if b.contains(centre)), None)
                if inside is None:
                    out.append(text.strip())
                elif inside not in done:
                    done.add(inside)
                    out.append(rendered[inside])
            out.extend(rendered[i] for i in range(len(tables)) if i not in done)
            return "\n".join(x for x in out if x)
    except Exception:
        return None
