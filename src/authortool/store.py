"""Local SQLite store: documents, placements, pages, passages and an FTS5 index.

Nothing here talks to an upstream database. Approval is a status on the document, so the
policy "approved only" vs "also show provisional with a badge" is a query parameter.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from . import config
from .parse import Parsed

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,                -- immutable edition id: hash of source key + file sha256
  pop_unique_id TEXT NOT NULL, pop_document_id TEXT NOT NULL DEFAULT '',
  title TEXT NOT NULL, tier TEXT NOT NULL DEFAULT '', state TEXT NOT NULL DEFAULT '',
  language TEXT NOT NULL DEFAULT 'English', feed TEXT NOT NULL DEFAULT 'zoho_english',
  year INTEGER, edition TEXT NOT NULL DEFAULT '',
  canonical_work_id TEXT NOT NULL DEFAULT '',
  sha256 TEXT NOT NULL, page_count INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'staged' CHECK(status IN ('staged','provisional','approved')),
  curator TEXT NOT NULL DEFAULT '', superseded_by TEXT,
  gate_failures TEXT NOT NULL DEFAULT '[]', source_url TEXT NOT NULL DEFAULT '',
  ingested_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  season TEXT NOT NULL DEFAULT '', advisory_type TEXT NOT NULL DEFAULT '', domains TEXT NOT NULL DEFAULT '[]',
  org TEXT NOT NULL DEFAULT '', release_date TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS placements (
  document_id TEXT NOT NULL REFERENCES documents(id), state TEXT NOT NULL, crop TEXT NOT NULL,
  district TEXT NOT NULL DEFAULT '', row_id TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS placements_scope ON placements(state, document_id);
CREATE TABLE IF NOT EXISTS pages (
  document_id TEXT NOT NULL REFERENCES documents(id), page_number INTEGER NOT NULL,
  text TEXT NOT NULL, quality TEXT NOT NULL, width REAL NOT NULL, height REAL NOT NULL,
  PRIMARY KEY(document_id, page_number)
);
CREATE TABLE IF NOT EXISTS passages (
  id INTEGER PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id),
  page_number INTEGER NOT NULL, ordinal INTEGER NOT NULL, kind TEXT NOT NULL,
  text TEXT NOT NULL, bbox TEXT NOT NULL, locator TEXT NOT NULL DEFAULT '',
  extraction TEXT NOT NULL, quality TEXT NOT NULL,
  context TEXT NOT NULL DEFAULT '',   -- document title, crops, state, section: indexed with the passage
  UNIQUE(document_id, page_number, ordinal)
);
CREATE TABLE IF NOT EXISTS passage_vectors (
  passage_id INTEGER NOT NULL REFERENCES passages(id), model TEXT NOT NULL, vec BLOB NOT NULL,
  PRIMARY KEY(passage_id, model)
);
"""

# Contextual retrieval: the passage's own words plus a short deterministic header (title, crops, state,
# section heading), so "sucker treatment" can find a passage of a banana document that never repeats
# the word banana. The header is indexed as its own column and down-weighted in bm25().
FTS = """
CREATE VIRTUAL TABLE IF NOT EXISTS passage_fts USING fts5(
  context, text, content='passages', content_rowid='id', tokenize='porter unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS passages_ai AFTER INSERT ON passages BEGIN
  INSERT INTO passage_fts(rowid, context, text) VALUES (new.id, new.context, new.text);
END;
CREATE TRIGGER IF NOT EXISTS passages_ad AFTER DELETE ON passages BEGIN
  INSERT INTO passage_fts(passage_fts, rowid, context, text) VALUES ('delete', old.id, old.context, old.text);
END;
CREATE TRIGGER IF NOT EXISTS passages_au AFTER UPDATE OF context, text ON passages BEGIN
  INSERT INTO passage_fts(passage_fts, rowid, context, text) VALUES ('delete', old.id, old.context, old.text);
  INSERT INTO passage_fts(rowid, context, text) VALUES (new.id, new.context, new.text);
END;
"""


EXTRA_COLUMNS = {"season": "TEXT NOT NULL DEFAULT ''", "advisory_type": "TEXT NOT NULL DEFAULT ''",
                 "domains": "TEXT NOT NULL DEFAULT '[]'", "org": "TEXT NOT NULL DEFAULT ''",
                 "release_date": "TEXT NOT NULL DEFAULT ''"}


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=120)        # wait for other writers (indexing, server) instead of failing
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    have = {r["name"] for r in db.execute("PRAGMA table_info(documents)")}
    for column, ddl in EXTRA_COLUMNS.items():          # databases created before these existed
        if column not in have:
            db.execute(f"ALTER TABLE documents ADD COLUMN {column} {ddl}")
    if "context" not in {r["name"] for r in db.execute("PRAGMA table_info(passages)")}:
        db.execute("ALTER TABLE passages ADD COLUMN context TEXT NOT NULL DEFAULT ''")
    fts_cols = {r["name"] for r in db.execute("PRAGMA table_info(passage_fts)")}
    rebuild = bool(fts_cols) and "context" not in fts_cols    # index from before contextual retrieval
    if rebuild:
        # headers are filled while no index trigger exists, then the new index is built in one pass
        db.executescript("DROP TRIGGER IF EXISTS passages_ai; DROP TRIGGER IF EXISTS passages_ad;"
                         "DROP TRIGGER IF EXISTS passages_au; DROP TABLE passage_fts;")
        for (doc_id,) in db.execute("SELECT id FROM documents").fetchall():
            set_context(db, doc_id)
    db.executescript(FTS)
    if rebuild:
        db.execute("INSERT INTO passage_fts(passage_fts) VALUES('rebuild')")
        db.commit()
    return db


_HEAD_COLON = re.compile(r"^([^:.;|]{3,80}):\s")
_HEAD_UPPER = re.compile(r"^((?:[A-Z][A-Z&/()-]+\s+){1,8}[A-Z][A-Z&/()-]+)\b")


def _heading_of(text: str) -> str:
    """Leading heading of a passage, if it starts with one ("Planting material: ...", "SUCKER TREATMENT ...").
    A heuristic; a wrong heading only adds a few header words to the index."""
    m = _HEAD_COLON.match(text) or _HEAD_UPPER.match(text)
    if m and len(m.group(1).split()) <= 10:
        return m.group(1).strip()
    return ""


def set_context(db: sqlite3.Connection, doc_id: str) -> None:
    """Fill each passage's context header from the document's metadata and the nearest heading above it."""
    doc = db.execute("SELECT title, state, tier FROM documents WHERE id=?", (doc_id,)).fetchone()
    crops = sorted({r["crop"] for r in db.execute("SELECT crop FROM placements WHERE document_id=?", (doc_id,))
                    if r["crop"] and r["crop"].casefold() not in ("all", "multiple crops", "general")})
    base = " | ".join(x for x in (doc["title"], ", ".join(crops), doc["state"]) if x)
    heading, updates = "", []
    for p in db.execute("SELECT id, kind, text FROM passages WHERE document_id=? ORDER BY page_number, ordinal",
                        (doc_id,)).fetchall():
        if p["kind"] == "text":
            heading = _heading_of(p["text"]) or heading
        updates.append((" | ".join(x for x in (base, heading) if x), p["id"]))
    db.executemany("UPDATE passages SET context=? WHERE id=?", updates)


@contextmanager
def session(path: Path | None = None):
    db = connect(path)
    try:
        with db:
            yield db
    finally:
        db.close()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _edition_label(value) -> str:
    text = str(value or "").strip()
    return "" if text.casefold() in ("", "none", "n/a", "na") else text


def edition_id(source_key: str, sha256: str) -> str:
    return hashlib.sha256(f"{source_key}\0{sha256}".encode()).hexdigest()[:24]


def ingest(db: sqlite3.Connection, *, pdf: Path, parsed: Parsed, record: dict, placements: list[dict],
           status: str, gate_failures: list[str], files_dir: Path | None = None) -> str:
    """Store one real edition. The PDF is copied to an immutable, hash-named file. Re-ingesting the
    same bytes is a no-op; a changed file is a new edition. Returns the edition id."""
    sha = file_sha256(pdf)
    expected = str(record.get("sha256", "")).lower()
    if expected and expected != sha:
        raise ValueError("PDF hash disagrees with the PoP catalog; refusing to ingest")
    doc_id = edition_id(record["document_id"], sha)
    if db.execute("SELECT 1 FROM documents WHERE id=?", (doc_id,)).fetchone():
        return doc_id
    files_dir = Path(files_dir or config.FILES)
    files_dir.mkdir(parents=True, exist_ok=True)
    target = files_dir / f"{doc_id}.pdf"
    if not target.exists():
        shutil.copyfile(pdf, target)
    from .catalog import tier_of
    tier = tier_of(record) or ""
    states = sorted({p.get("state", "") for p in placements if p.get("state")})
    db.execute(
        """INSERT INTO documents(id,pop_unique_id,pop_document_id,title,tier,state,year,edition,sha256,
           page_count,status,gate_failures,source_url,season,advisory_type,domains,org,release_date)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (doc_id, record["id"], record["document_id"], record.get("advisory_name") or record["document_id"],
         tier, states[0] if len(states) == 1 else "", record.get("year_of_release"),
         _edition_label(record.get("edition_revision_volume")), sha, len(parsed.pages),
         status, json.dumps(gate_failures), record.get("live_source_link") or record.get("shareable_link") or "",
         record.get("season") or "", record.get("advisory_type") or "", json.dumps(record.get("domain") or []),
         record.get("advisory_released_org") or "", record.get("date_of_release") or ""))
    db.executemany("INSERT INTO placements(document_id,state,crop,district,row_id) VALUES(?,?,?,?,?)",
                   [(doc_id, p.get("state", ""), p.get("crop", ""), p.get("district", "") or "",
                     p.get("row_id", "") or "") for p in placements])
    db.executemany("INSERT INTO pages VALUES(?,?,?,?,?,?)",
                   [(doc_id, p.number, p.text, p.quality, p.width, p.height) for p in parsed.pages])
    db.executemany(
        """INSERT INTO passages(document_id,page_number,ordinal,kind,text,bbox,locator,extraction,quality)
           VALUES(?,?,?,?,?,?,?,?,?)""",
        [(doc_id, q.page, q.ordinal, q.kind, q.text, json.dumps(q.bbox), q.locator, q.extraction, q.quality)
         for q in parsed.passages])
    set_context(db, doc_id)
    return doc_id


def approve(db: sqlite3.Connection, doc_id: str, curator: str, canonical_work_id: str = "") -> None:
    """Record a curator's approval. A newer approved edition of the same verified work family
    supersedes older ones; an older year cannot displace a newer approved edition."""
    if not curator.strip():
        raise ValueError("A curator name is required")
    row = db.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
    if row is None:
        raise ValueError("Unknown edition")
    work = canonical_work_id or row["canonical_work_id"]
    if work:
        peers = db.execute("""SELECT id, year FROM documents WHERE canonical_work_id=? AND status='approved'
                              AND superseded_by IS NULL AND id<>? AND tier=? AND state=?""",
                           (work, doc_id, row["tier"], row["state"])).fetchall()
        if any((p["year"] or 0) > (row["year"] or 0) for p in peers):
            raise ValueError("A newer edition of this work is already approved")
        for peer in peers:
            db.execute("UPDATE documents SET superseded_by=? WHERE id=?", (doc_id, peer["id"]))
    db.execute("UPDATE documents SET status='approved', curator=?, canonical_work_id=? WHERE id=?",
               (curator, work, doc_id))
