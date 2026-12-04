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


def entries(registry: Path, snapshot: Path) -> list[tuple[dict, list[dict]]]:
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
    out = []
    for rid, rec in chosen.items():
        if catalog.failures(rec, catalog.PROVISIONAL) or not file_id(rec.get("shareable_link")):
            continue
        if not rec.get("advisory_name") and rec.get("shareable_name"):
            rec = {**rec, "advisory_name": re.sub(r"\.pdf$", "", rec["shareable_name"], flags=re.I)}
        out.append((rec, placements.get(rid, [])))
    return out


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
          log=print, failures_path: Path | None = None) -> dict:
    todo = [(r, p) for r, p in entries(registry, snapshot)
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
    fix_titles(db, {r["id"]: r for r, _ in entries(registry, snapshot)})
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
