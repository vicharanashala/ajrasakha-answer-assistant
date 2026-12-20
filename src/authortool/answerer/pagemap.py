import json, re, sqlite3
from collections import Counter

from .. import config, textnorm

FILE = config.DATA / "pagemap.json"
TOC_LINE = re.compile(r"^\s*(?:\d+\.|[IVX]+\.)?\s*([A-Za-z][^\t]{2,90}?)[\s.…]{3,}(\d{1,3})(?:\s*-\s*(\d{1,3}))?\s*$")
SECTIONS = [
    ("climate and soil", r"climat|soil type|soil and climate|^soils?$"),
    ("rotations", r"rotation|cropping system"),
    ("varieties", r"variet|hybrid"),
    ("land preparation", r"land preparation|preparation of (?:field|land)|seed ?bed|tillage"),
    ("sowing", r"sowing|planting|transplant|seed rate|spacing|seed treatment|time of|nursery|method of"),
    ("fertilizers", r"fertili[sz]|manur|nutrient|micronutrient|zinc|iron|deficienc|fertigation"),
    ("weed control", r"weed"),
    ("irrigation", r"irrigat|water management|drainage"),
    ("insect pests", r"insect|pest|borer|bug|aphid|jassid|whitefly|thrips|mite|termite|caterpillar|armyworm|hopper|pyrilla|bollworm|plant protection"),
    ("diseases", r"disease|rust|blight|rot\b|wilt|smut|mildew|blast|spot|virus|nematode"),
    ("harvesting and storage", r"harvest|threshing|storage|post.?harvest|marketing|ratoon|gur|jaggery"),
    ("precautions", r"precaution|caution|safety|hints"),
]
_SEC = [(n, re.compile(p, re.I)) for n, p in SECTIONS]


def page_texts(db, doc):
    return {p: textnorm.mend(t or "") for p, t in db.execute("SELECT page_number, text FROM pages WHERE document_id=? ORDER BY page_number", (doc,))}


def offset(texts):
    diffs = Counter()
    for p, t in texts.items():
        m = re.match(r"\s*(\d{1,3})\s", t)
        if m and p - int(m.group(1)) >= 0:
            diffs[p - int(m.group(1))] += 1
    return diffs.most_common(1)[0][0] if diffs and diffs.most_common(1)[0][1] >= 5 else None


def toc_lines(text):
    out = []
    for line in text.replace("\t", "  ").split("\n"):
        line = line[:200].rstrip()
        if not line.strip():
            continue
        if out and (re.fullmatch(r"[\s.…]+", line) or re.fullmatch(r"\s*\d{1,3}\.\s*", out[-1])):
            out[-1] = out[-1] + " " + line.strip()
        elif out and re.fullmatch(r"\s*\.*\s*\d{1,3}(?:\s*-\s*\d{1,3})?\s*", line) and not re.search(r"\d\s*$", out[-1]):
            out[-1] = out[-1] + "   " + line.strip()
        else:
            out.append(line)
    return out


def toc(texts):
    entries = []
    first = next((p for p in texts if p <= 14 and re.search(r"(?i)\bcontents\b|\bindex\b", texts[p][:600])), None)
    if first is None:
        return entries
    for p in range(first, first + 4):
        got = []
        for line in toc_lines(texts.get(p, "")):
            m = TOC_LINE.match(line)
            if m:
                name = re.sub(r"[.\s…]+$", "", m.group(1)).strip(" .-–")
                if len(name) > 2 and not name.isdigit():
                    got.append((name, int(m.group(2)), int(m.group(3)) if m.group(3) else None))
        if p > first and len(got) < 3:
            break
        entries += got
    return entries


def section_of(line):
    line = line.strip()
    if not (3 <= len(line) <= 60) or line.endswith((".", ",", ";")) or re.search(r"\d+\s*(?:kg|ml|g|litre|%)", line, re.I):
        return None
    if not re.match(r"^(?:[A-Z]|\d+\.\s*[A-Z]|[a-z]\)\s*[A-Z])", line):
        return None
    for name, rx in _SEC:
        if rx.search(line):
            return name
    return None


def build_document(db, doc):
    texts = page_texts(db, doc)
    if not texts:
        return {}
    off, entries = offset(texts), toc(texts)
    chapters = []
    if off is not None and entries:
        leaves = []
        groups = [(st, en, nm) for nm, st, en in entries if en]
        for name, start, end in entries:
            parent = next((g for g in groups if not end and g[0] <= start <= g[1] and g[2] != name), None)
            full = f"{parent[2]} > {name}" if parent else name
            leaves.append((start + off, (end + off) if end else None, full))
        leaves.sort(key=lambda x: (x[0], -(x[1] or 10**6)))
        last = max(texts)
        for k, (s, e, name) in enumerate(leaves):
            nxt = next((x[0] for x in leaves[k + 1:] if x[0] > s), last + 1)
            chapters.append((s, min(e, nxt - 1) if e else nxt - 1, name))
    out, section = {}, ""
    for p in sorted(texts):
        chap = ""
        for s, e, name in chapters:
            if s <= p <= e and (not chap or (e - s) < chap[1]):
                chap = (name, e - s)
        chap = chap[0] if chap else ""
        heads = [section_of(l) for l in texts[p].split("\n")]
        heads = [h for h in heads if h]
        if out and out[max(out)]["chapter"] != chap:
            section = ""
        start = section
        section = heads[-1] if heads else section
        out[p] = {"chapter": chap, "sections": sorted(set([start] + heads) - {""}), "printed": (p - off) if off is not None else None}
    return out


def build(db, docs=None):
    docs = docs or [r[0] for r in db.execute("SELECT id FROM documents")]
    result = {d: build_document(db, d) for d in docs}
    FILE.write_text(json.dumps(result), encoding="utf-8")
    global _MAP
    _MAP = json.loads(FILE.read_text(encoding="utf-8"))
    return result


_MAP = None


def load():
    global _MAP
    if _MAP is None:
        _MAP = json.loads(FILE.read_text(encoding="utf-8")) if FILE.is_file() else {}
    return _MAP


def label(doc, page):
    return load().get(doc, {}).get(str(page), {})


USES = ("fodder", "organic", "seed production", "baby corn", "sweet corn", "popcorn", "nursery raising")


def other_use(text, asked):
    low, asked = text.casefold(), asked.casefold()
    return next((u for u in USES if u in low and u not in asked), None)


def heading_fit(chapter, crop_words):
    leaf = chapter.casefold().split(" > ")[-1]
    best = 0.0
    for part in (re.sub(r"\(.*?\)", " ", leaf), " ".join(re.findall(r"\((.*?)\)", leaf))):
        heads = [w for w in re.findall(r"[a-z]+", part) if w not in ("and", "of", "the", "in", "for")]
        hits = sum(any(h in (w, w + "s", w + "es") for w in crop_words) for h in heads)
        best = max(best, hits / len(heads) if heads else 0.0)
    return best


def crop_pages(doc, crop_words, asked="", allow_fodder=False):
    words = [w for w in crop_words if w]
    pages = []
    for p, v in load().get(doc, {}).items():
        chap = v.get("chapter", "").casefold()
        leaf = chap.split(" > ")[-1]
        excluded = other_use(chap, asked + " " + " ".join(words))
        if excluded and not (allow_fodder and excluded=="fodder" and heading_fit(chap,words)==1):
            continue
        if any(re.search(rf"\b{re.escape(w)}(?:e?s)?\b",leaf) for w in words):
            pages.append(int(p))
    return sorted(pages)
