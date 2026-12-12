import re
from collections import Counter
from difflib import SequenceMatcher

import pymupdf

LIGATURES = str.maketrans({"ϐ": "f", "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"})
SPLIT = re.compile(r"[/–—-]")
TABLE_QUOTE = re.compile(r"(?i)\btable row\b|\bcolumn \d+ =|[^=]{3,}:\s*[^=:]{2,40}=\s*\S|\s\|\s")
REGISTERED = re.compile(r"(?i)^product (?P<product>.*?); crop (?P<crop>.*?); pest or disease (?P<pest>.*?); (?P<rest>.+)$")


def tokens(text: str) -> list[str]:
    out = []
    for part in SPLIT.split((text or "").translate(LIGATURES).lower()):
        out += [t for t in (re.sub(r"[^0-9a-zβ]", "", w) for w in part.split()) if t]
    return out


def page_tokens(page, ordered: bool = False) -> list[tuple[str, list]]:
    words = page.get_text("words", sort=ordered)
    out = []
    i = 0
    while i < len(words):
        w = words[i]
        text, rects = w[4], [pymupdf.Rect(w[:4])]
        while text.endswith(("-", "­")) and i + 1 < len(words) and words[i + 1][5:7] != w[5:7]:
            i += 1
            text = text.rstrip("-­") + words[i][4]
            rects.append(pymupdf.Rect(words[i][:4]))
        out += [(t, rects) for t in tokens(text)]
        i += 1
    return out


def merge(rects: list, gap: float = 25) -> list:
    out: list = []
    for r in sorted((pymupdf.Rect(r) for r in rects), key=lambda r: (round(r.y0), r.x0)):
        for i, o in enumerate(out):
            overlap = min(o.y1, r.y1) - max(o.y0, r.y0)
            if overlap > 0.6 * min(o.height, r.height) and r.x0 - o.x1 < gap and o.x0 - r.x1 < gap:
                out[i] = o | r
                break
        else:
            out.append(r)
    return out


def _passage(toks: list[tuple[str, list]], quote: str) -> tuple[float, list]:
    q = tokens(quote)
    words = [t for t, _ in toks]
    if len(q) < 2 or not words:
        return 0.0, []
    size = min(len(words), int(len(q) * 1.25) + 2)
    need, have = Counter(q), Counter(words[:size])
    score = sum(min(n, have[t]) for t, n in need.items())
    best, at = score, [0]
    for i in range(1, len(words) - size + 1):
        old, new = words[i - 1], words[i + size - 1]
        if old != new:
            if old in need and have[old] <= need[old]:
                score -= 1
            have[old] -= 1
            if new in need and have[new] < need[new]:
                score += 1
            have[new] += 1
        if score > best:
            best, at = score, [i]
        elif score == best:
            at.append(i)
    if best < 0.6 * len(q):
        return 0.0, []
    top, span = 0.0, None
    for start in {at[0], at[len(at) // 2], at[-1]}:
        blocks = [b for b in SequenceMatcher(None, q, words[start:start + size], autojunk=False).get_matching_blocks()
                  if b.size]
        matched = sum(b.size for b in blocks)
        if matched / len(q) > top:
            top = matched / len(q)
            span = (start + blocks[0].b, start + blocks[-1].b + blocks[-1].size)
    if top < 0.6:
        return 0.0, []
    return top, [r for j in range(*span) for r in toks[j][1]]


def _rows(page) -> list[tuple[list[str], int, pymupdf.Rect]]:
    out = []
    for table in page.find_tables().tables:
        for row, cells in zip(table.rows, table.extract()):
            filled = [c for c in cells if (c or "").strip()]
            if filled:
                out.append((tokens(" ".join(filled)), len(filled), pymupdf.Rect(row.bbox)))
    return out


def _lines(page) -> list[tuple[list[str], int, pymupdf.Rect]]:
    lines: list[list] = []
    for w in sorted(page.get_text("words"), key=lambda w: (w[1], w[0])):
        r = pymupdf.Rect(w[:4])
        for line in reversed(lines[-4:]):
            if min(line[1].y1, r.y1) - max(line[1].y0, r.y0) > 0.6 * min(line[1].height, r.height):
                line[0].append((r.x0, w[4]))
                line[1] |= r
                break
        else:
            lines.append([[(r.x0, w[4])], r])
    return [(tokens(" ".join(t for _, t in sorted(words))), 2, box) for words, box in lines]


def _share(part: list[str], whole: list[str]) -> float:
    return len(set(part) & set(whole)) / len(set(part)) if part else 0.0


def _table_row(rows: list, quote: str) -> tuple[float, list]:
    q = tokens(quote)
    numbers = {t for t in tokens(quote.rpartition("=")[2] or quote) if t[0].isdigit()}
    best, found = 0.0, []
    for have, _, box in rows:
        same = len(set(have) & set(q))
        if same < 2 or (numbers and not numbers & set(have)):
            continue
        score = _share(have, q) * 0.5 + _share(q, have) * 0.5
        if _share(have, q) >= 0.6 and score > best:
            best, found = score, [box]
    return best, found


def _registered(rows: list, m: re.Match) -> list:
    product, crop, pest = tokens(m["product"]), tokens(m["crop"]), tokens(m["pest"])
    values = [t for part in m["rest"].split(";") for t in tokens(part.rpartition("=")[2])]
    heading, inside, best, found = None, True, 0.0, []
    seen_crop: list[str] = []
    started = False
    for have, cells, box in rows:
        if cells == 1 and _share(have, product) >= 0.8 and _share(product, have) >= 0.8:
            heading, inside, started, seen_crop = box, True, True, []
            continue
        if cells == 1 and not set(have) & set(values) and len(have) > 1:
            inside, seen_crop = False, []
            continue
        if not inside:
            continue
        if _share(crop, have) >= 0.6:
            seen_crop = crop
        elif cells >= 5:
            seen_crop = []
        score = _share(values, have) + _share(pest, have) + (1 if seen_crop else 0) + (0.5 if started else 0)
        if _share(values, have) >= 0.7 and score > best:
            best, found = score, [box] + ([heading] if heading is not None and started else [])
    return found


def rects(page, quote: str) -> list:
    parts = [p.strip() for line in (quote or "").splitlines() for p in re.split(r"\.{3,}|…", line) if p.strip()]
    orders = rows = None
    out = []
    for part in dict.fromkeys(parts):
        m = REGISTERED.match(part)
        if m or TABLE_QUOTE.search(part):
            rows = _rows(page) if rows is None else rows
            found = _registered(rows, m) if m else _table_row(rows, part)[1]
            if not found:
                found = _registered(_lines(page), m) if m else _table_row(_lines(page), part)[1]
            if found:
                out += found
                continue
        if orders is None:
            orders = [page_tokens(page), page_tokens(page, True)]
        share, found = max((_passage(t, part) for t in orders), key=lambda x: x[0])
        if not found:
            rows = _rows(page) if rows is None else rows
            found = _table_row(rows, part)[1] or _table_row(_lines(page), part)[1]
        out += merge(found)
    unique = []
    for r in out:
        if not any(abs(r.x0 - u.x0) + abs(r.y0 - u.y0) + abs(r.x1 - u.x1) + abs(r.y1 - u.y1) < 2 for u in unique):
            unique.append(r)
    return unique
