from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import re
import tempfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from . import catalog, config, store
from .parse import parse_pdf

ZOHO_DOWNLOAD = "https://workdrive.zoho.in/api/v1/download/{}"
MIN_TEXT_PAGES = 0.3
SKIP_SHEETS = {"Sample", "Reference"}
STATE_NAMES = {"uttarpradesh": "Uttar Pradesh", "tamilnadu": "Tamil Nadu", "j&k": "Jammu and Kashmir"}


def state_name(raw: str) -> str:
    s = re.sub(r"\s*\(.*?\)", "", str(raw or "")).strip()
    return STATE_NAMES.get(s.casefold().replace(" ", ""), s)


def file_id(link) -> str | None:
    m = re.search(r"/file/([a-z0-9]+)", str(link or ""))
    return m.group(1) if m else None


def _links(record: dict) -> list[str]:
    out = [record.get("shareable_link")]
    for d in record.get("duplicate_links") or []:
        out.append(d if isinstance(d, str) else (d or {}).get("link"))
    return [x for x in out if x]


def entries(registry: Path, snapshot: Path, unscoped: bool = False) -> list[tuple[dict, list[dict]]]:
    from openpyxl import load_workbook
    records = catalog.load_snapshot(snapshot)
    by_file = {file_id(u): r for r in records for u in _links(r) if file_id(u)}
    placements: dict[str, list[dict]] = defaultdict(list)
    chosen: dict[str, dict] = {}
    wb = load_workbook(registry, read_only=True)
    for ws in wb.worksheets:
        if ws.title in SKIP_SHEETS:
            continue
        rows = ws.iter_rows(values_only=True)
        head = [str(c or "").strip() for c in next(rows)]
        col = {name: head.index(name) for name in ("Crop Name", "State Name", "Season", "Advisory Name") if name in head}
        for row in rows:
            fid = next((file_id(c) for c in row if c and "/file/" in str(c)), None)
            rec = by_file.get(fid)
            if not rec:
                continue
            state = state_name(row[col["State Name"]] or ws.title if "State Name" in col else ws.title)
            crop = str(row[col["Crop Name"]] or "").strip() if "Crop Name" in col else ""
            rec = {**rec, "advisory_scope": rec.get("advisory_scope") or "State"}
            title = str(row[col["Advisory Name"]] or "").strip() if "Advisory Name" in col else ""
            if not rec.get("advisory_name") and title not in ("", "None"):
                rec["advisory_name"] = title
            if not rec.get("advisory_name") and rec.get("shareable_name"):
                rec["advisory_name"] = re.sub(r"\.pdf$", "", rec["shareable_name"], flags=re.I)
            if rec.get("season") is None and "Season" in col and row[col["Season"]]:
                rec["season"] = str(row[col["Season"]])
            chosen[rec["id"]] = rec
            p = {"state": state, "crop": "" if crop in ("None", "General") else crop}
            if p not in placements[rec["id"]]:
                placements[rec["id"]].append(p)
    for r in records:
        if catalog.tier_of(r) == "central" and r["id"] not in chosen:
            chosen[r["id"]] = r
        elif unscoped is True and r["id"] not in chosen and not catalog.tier_of(r):
            chosen[r["id"]] = {**r, "advisory_scope": "General"}
    if unscoped == "labels":
        for r in records:
            if r["id"] not in chosen and not catalog.passes(r, "english") and not r.get("translation_shareable_link"):
                chosen[r["id"]] = {**r, "advisory_scope": r.get("advisory_scope") if catalog.tier_of(r) else "General",
                                   "check_language": True}
    out = []
    for rid, rec in chosen.items():
        gates = [g for g in catalog.failures(rec, catalog.PROVISIONAL) if not (g == "english" and rec.get("check_language"))]
        if gates or not file_id(rec.get("shareable_link")):
            continue
        if not rec.get("advisory_name") and rec.get("shareable_name"):
            rec = {**rec, "advisory_name": re.sub(r"\.pdf$", "", rec["shareable_name"], flags=re.I)}
        out.append((rec, placements.get(rid, [])))
    return out


def english_text(text: str) -> bool:
    latin = len(re.findall(r"[A-Za-z]", text))
    other = len(re.findall(r"[\u0900-\u0DFF\u0600-\u06FF]", text))
    common = len(re.findall(r"(?i)\b(?:the|and|of|to|in|for|is|with)\b", text))
    return latin > 500 and latin > 4 * other and common > 30


def download(fid: str, dest: Path, tries: int = 3) -> None:
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(ZOHO_DOWNLOAD.format(fid), headers={"User-Agent": "authortool-library"})
            with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as f:
                while chunk := resp.read(1 << 20):
                    f.write(chunk)
            if dest.read_bytes()[:5] != b"%PDF-":
                raise ValueError("not a PDF (link may be private or removed)")
            return
        except Exception as err:
            last = err
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed: {last}")


def build(db, registry: Path, snapshot: Path, workers: int = 4, limit: int | None = None,
          log=print, failures_path: Path | None = None, unscoped: bool = False) -> dict:
    todo = [(r, p) for r, p in entries(registry, snapshot, unscoped)
            if not db.execute("SELECT 1 FROM documents WHERE sha256=?", (r["sha256"].lower(),)).fetchone()]
    todo = todo[:limit] if limit else todo
    log(f"{len(todo)} documents to fetch")
    counts = defaultdict(int)
    fail = (failures_path or config.DATA / "library_failures.jsonl").open("a", encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(workers) as pool:
        def fetch(item):
            rec, _ = item
            path = Path(tmp) / f"{rec['sha256'][:16]}.pdf"
            download(file_id(rec["shareable_link"]), path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != rec["sha256"].lower():
                raise ValueError("hash differs from the catalog")
            return path

        futures = {pool.submit(fetch, item): item for item in todo}
        for i, fut in enumerate(cf.as_completed(futures), 1):
            rec, places = futures[fut]
            name = rec.get("advisory_name") or rec["document_id"]
            try:
                path = fut.result()
                parsed = parse_pdf(path)
                text_pages = sum(p.quality != "no_text" for p in parsed.pages) / max(1, len(parsed.pages))
                if text_pages < MIN_TEXT_PAGES:
                    raise ValueError(f"no text layer on {1 - text_pages:.0%} of pages (scan)")
                if rec.get("check_language") and not english_text(" ".join(p.text for p in parsed.pages)):
                    raise ValueError("text is not English")
                store.ingest(db, pdf=path, parsed=parsed, record=rec, placements=places, status="provisional",
                             gate_failures=catalog.failures(rec, catalog.STRICT))
                db.commit()
                path.unlink(missing_ok=True)
                counts["stored"] += 1
            except Exception as err:
                counts["skipped"] += 1
                fail.write(json.dumps({"document_id": rec["document_id"], "name": name, "error": str(err)[:300]},
                                      ensure_ascii=False) + "\n")
                fail.flush()
            if i % 10 == 0 or i == len(todo):
                log(f"{i}/{len(todo)} done: {dict(counts)}")
    fail.close()
    fix_titles(db, {r["id"]: r for r, _ in entries(registry, snapshot, unscoped)})
    counts["duplicates_hidden"] = dedupe(db)
    counts["older_editions_hidden"] = len(hide_older_editions(db))
    db.commit()
    return dict(counts)


def fix_titles(db, records: dict[str, dict]) -> int:
    n = 0
    for doc_id, uid, title in db.execute("SELECT id, pop_unique_id, title FROM documents").fetchall():
        rec = records.get(uid)
        if rec and rec.get("advisory_name") and re.fullmatch(r"ANNAM_\d+", title or ""):
            db.execute("UPDATE documents SET title=? WHERE id=?", (rec["advisory_name"], doc_id))
            n += 1
    return n


def dedupe(db) -> int:
    import hashlib
    groups: dict[str, list] = defaultdict(list)
    for doc_id, title in db.execute("SELECT id, title FROM documents WHERE superseded_by IS NULL ORDER BY ingested_at, id"):
        words = re.findall(r"[a-z]{4,}", " ".join(
            r[0] for r in db.execute("SELECT text FROM pages WHERE document_id=? ORDER BY page_number", (doc_id,))).lower())
        if len(words) > 200:
            groups[hashlib.md5(" ".join(words).encode()).hexdigest()].append((doc_id, title))
    hidden = 0
    for docs in groups.values():
        if len(docs) > 1:
            keep = next((d for d in docs if not re.fullmatch(r"ANNAM_\d+", d[1] or "")), docs[0])[0]
            for doc_id, _ in docs:
                if doc_id != keep:
                    db.execute("UPDATE documents SET superseded_by=? WHERE id=?", (keep, doc_id))
                    hidden += 1
    return hidden


def _year(db, doc_id: str, title: str) -> int | None:
    def latest(text):
        years = [int(y) for y in re.findall(r"\b(20[0-3]\d)\b", text or "")]
        return max(years) if years else None
    return latest(title) or latest(" ".join(r[0] for r in db.execute(
        "SELECT text FROM pages WHERE document_id=? AND page_number<=2", (doc_id,))))


def hide_older_editions(db, overlap: float = 0.6, copy: float = 0.9) -> list[tuple[str, str, str]]:
    lines: dict[str, set[int]] = {}
    for (doc_id,) in db.execute("SELECT id FROM documents WHERE superseded_by IS NULL"):
        found = set()
        for (text,) in db.execute("SELECT text FROM pages WHERE document_id=?", (doc_id,)):
            for line in text.splitlines():
                norm = " ".join(re.findall(r"[a-z]+", line.lower()))
                if len(norm) >= 30:
                    found.add(hash(norm))
        if len(found) >= 30:
            lines[doc_id] = found
    index: dict[int, list[str]] = defaultdict(list)
    for doc_id, found in lines.items():
        for h in found:
            index[h].append(doc_id)
    shared: dict[tuple[str, str], int] = defaultdict(int)
    for docs in index.values():
        if 1 < len(docs) <= 20:
            for i, a in enumerate(docs):
                for b in docs[i + 1:]:
                    shared[(a, b) if a < b else (b, a)] += 1
    titles = dict(db.execute("SELECT id, title FROM documents"))
    changes = []
    for (a, b), n in sorted(shared.items(), key=lambda x: -x[1]):
        small, large = sorted((a, b), key=lambda d: len(lines[d]))
        contained = n / len(lines[small])
        if contained < overlap:
            continue
        live = {r[0] for r in db.execute("SELECT id FROM documents WHERE id IN (?,?) AND superseded_by IS NULL", (a, b))}
        if len(live) < 2:
            continue
        ya, yb = _year(db, a, titles[a]), _year(db, b, titles[b])
        if ya and yb and ya != yb:
            old, new = (a, b) if ya < yb else (b, a)
            why = f"older edition ({min(ya, yb)} vs {max(ya, yb)}), {contained:.0%} shared text"
        elif contained >= copy:
            old, new, why = small, large, f"copy or extract: {contained:.0%} of it is inside the other"
        else:
            continue
        db.execute("UPDATE documents SET superseded_by=? WHERE id=?", (new, old))
        changes.append((old, new, why))
    return changes


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
PAGE_MARK = re.compile(r"page_(\d{1,4})\s*$")


def _docx_pages(data: bytes) -> dict[int, list[tuple[str, str]]]:
    import io
    import zipfile
    import xml.etree.ElementTree as ET
    root = ET.fromstring(zipfile.ZipFile(io.BytesIO(data)).read("word/document.xml"))
    body = root.find(f"{W}body")
    pages: dict[int, list[tuple[str, str]]] = defaultdict(list)
    page = 1

    def text_of(node):
        return re.sub(r"\s+", " ", "".join(t.text or "" for t in node.iter(f"{W}t"))).strip()

    for node in body:
        if node.tag == f"{W}p":
            line = text_of(node)
            mark = PAGE_MARK.search(line)
            if mark and len(line) < 400:
                page = int(mark.group(1))
                continue
            if line:
                pages[page].append(("text", line))
        elif node.tag == f"{W}tbl":
            for row in node.iter(f"{W}tr"):
                cells = [text_of(c) for c in row.iter(f"{W}tc")]
                line = " | ".join(c for c in cells if c)
                if line:
                    pages[page].append(("table_row", line))
    return pages


def _translated_parsed(pdf_path: Path, pages: dict[int, list[tuple[str, str]]]):
    import pymupdf
    from .parse import MAX_WORDS, Page, Parsed, Passage, norm
    pdf = pymupdf.open(pdf_path)
    out_pages, passages = [], []
    for index, page in enumerate(pdf):
        number = index + 1
        items = pages.get(number, [])
        text = "\n".join(t for _, t in items)
        quality = "ok" if len(text) >= 40 else "no_text"
        out_pages.append(Page(number, text, page.rect.width, page.rect.height, len(text), quality))
        ordinal, pending = 0, []

        def flush():
            nonlocal ordinal, pending
            joined = norm(" ".join(pending))
            if len(joined.split()) >= 3:
                ordinal += 1
                passages.append(Passage(number, ordinal, "text", joined, (0, 0, 0, 0), "", "translation", "ok"))
            pending = []

        for kind, line in items:
            if kind == "table_row":
                flush()
                ordinal += 1
                passages.append(Passage(number, ordinal, "table_row", line, (0, 0, 0, 0), "", "translation", "ok"))
                continue
            if pending and len(" ".join(pending).split()) + len(line.split()) > MAX_WORDS:
                flush()
            pending.append(line)
        flush()
    return Parsed(out_pages, passages, 0, ["English translation from the PoP translation pipeline"])


def build_translated(db, snapshot: Path, workers: int = 4, log=print) -> dict:
    records = catalog.load_snapshot(snapshot)
    todo = [r for r in records if r.get("translation_shareable_link") and file_id(r.get("shareable_link"))
            and str(r.get("format_original", "")).casefold() == "pdf" and r.get("sha256")
            and not db.execute("SELECT 1 FROM documents WHERE sha256=?", (r["sha256"].lower(),)).fetchone()]
    log(f"{len(todo)} translated documents to fetch")
    counts = defaultdict(int)
    fail = (config.DATA / "library_failures.jsonl").open("a", encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(workers) as pool:
        def fetch(rec):
            pdf = Path(tmp) / f"{rec['sha256'][:16]}.pdf"
            download(file_id(rec["shareable_link"]), pdf)
            if hashlib.sha256(pdf.read_bytes()).hexdigest() != rec["sha256"].lower():
                raise ValueError("hash differs from the catalog")
            req = urllib.request.Request(ZOHO_DOWNLOAD.format(file_id(rec["translation_shareable_link"])),
                                         headers={"User-Agent": "authortool-library"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            if data[:2] != b"PK":
                raise ValueError("translation is not a Word file")
            return pdf, _docx_pages(data)

        futures = {pool.submit(fetch, r): r for r in todo}
        for i, fut in enumerate(cf.as_completed(futures), 1):
            rec = futures[fut]
            name = rec.get("advisory_name") or re.sub(r"\.pdf$", "", rec.get("shareable_name") or "", flags=re.I)
            try:
                pdf, pages = fut.result()
                parsed = _translated_parsed(pdf, pages)
                if sum(p.quality == "ok" for p in parsed.pages) < max(1, len(parsed.pages) * MIN_TEXT_PAGES):
                    raise ValueError("translation covers too few pages")
                scope = rec.get("advisory_scope") if catalog.tier_of(rec) else "General"
                store.ingest(db, pdf=pdf, parsed=parsed,
                             record={**rec, "advisory_scope": scope, "advisory_name": f"{name} (English translation)"},
                             placements=[], status="provisional", gate_failures=[])
                db.commit()
                counts["stored"] += 1
            except Exception as err:
                counts["skipped"] += 1
                fail.write(json.dumps({"document_id": rec.get("document_id"), "name": name, "translated": True,
                                       "error": str(err)[:300]}, ensure_ascii=False) + "\n")
                fail.flush()
            if i % 10 == 0 or i == len(todo):
                log(f"{i}/{len(todo)} done: {dict(counts)}")
    fail.close()
    return dict(counts)


def build_reviewed(db, snapshot: Path, workers: int = 4, log=print) -> dict:
    records = [r for r in catalog.load_snapshot(snapshot) if file_id(r.get("review_shareable_link"))]
    log(f"{len(records)} reviewed translations to fetch")
    counts = defaultdict(int)
    fail = (config.DATA / "library_failures.jsonl").open("a", encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(workers) as pool:
        def fetch(rec):
            path = Path(tmp) / f"review_{file_id(rec['review_shareable_link'])}.pdf"
            req = urllib.request.Request(ZOHO_DOWNLOAD.format(file_id(rec["review_shareable_link"])),
                                         headers={"User-Agent": "authortool-library"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            if data[:5] == b"%PDF-":
                path.write_bytes(data)
                return path, None
            if data[:2] != b"PK":
                raise ValueError("reviewed file is neither PDF nor Word")
            original = Path(tmp) / f"orig_{rec['sha256'][:16]}.pdf"
            download(file_id(rec["shareable_link"]), original)
            return original, _docx_pages(data)

        futures = {pool.submit(fetch, r): r for r in records}
        for i, fut in enumerate(cf.as_completed(futures), 1):
            rec = futures[fut]
            name = rec.get("advisory_name") or re.sub(r"\.pdf$", "", rec.get("shareable_name") or "", flags=re.I)
            try:
                path, pages = fut.result()
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                if pages is not None:
                    sha = hashlib.sha256((sha + "reviewed").encode()).hexdigest()
                if db.execute("SELECT 1 FROM documents WHERE sha256=?", (sha,)).fetchone():
                    counts["already"] += 1
                    continue
                parsed = parse_pdf(path) if pages is None else _translated_parsed(path, pages)
                text_pages = sum(p.quality != "no_text" for p in parsed.pages) / max(1, len(parsed.pages))
                if text_pages < MIN_TEXT_PAGES:
                    raise ValueError("reviewed translation has no text layer")
                scope = rec.get("advisory_scope") if catalog.tier_of(rec) else "General"
                doc = store.ingest(db, pdf=path, parsed=parsed,
                                   record={**rec, "sha256": sha if pages is None else "",
                                           "document_id": rec["document_id"] if pages is None else f"{rec['document_id']}#reviewed",
                                           "advisory_scope": scope,
                                           "advisory_name": f"{name} (English translation, expert reviewed)"},
                                   placements=[], status="provisional", gate_failures=[])
                db.execute("""UPDATE documents SET superseded_by=? WHERE pop_document_id IN (?, ?) AND id<>?
                              AND title LIKE '%(English translation)'""",
                           (doc, rec.get("document_id"), f"{rec.get('document_id')}#reviewed", doc))
                db.commit()
                path.unlink(missing_ok=True)
                counts["stored"] += 1
            except Exception as err:
                counts["skipped"] += 1
                fail.write(json.dumps({"document_id": rec.get("document_id"), "name": name, "reviewed": True,
                                       "error": str(err)[:300]}, ensure_ascii=False) + "\n")
                fail.flush()
            if i % 10 == 0 or i == len(records):
                log(f"{i}/{len(records)} done: {dict(counts)}")
    fail.close()
    return dict(counts)
