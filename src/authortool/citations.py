"""Evidence records and pointer-validity checks.

A valid pointer means the edition, page, passage and quote exist. It does not mean the passage
supports the answer; `support` is a separate field set by a reviewer.
"""
from __future__ import annotations

import json
import re
import sqlite3

from . import config
from .store import file_sha256


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def make_evidence(db: sqlite3.Connection, passage_id: int, quote: str | None = None) -> dict:
    row = db.execute(
        """SELECT p.*, d.title, d.tier, d.state, d.year, d.edition, d.sha256, d.status, d.superseded_by,
                  d.pop_unique_id, d.pop_document_id, d.canonical_work_id, d.language, d.feed
           FROM passages p JOIN documents d ON d.id=p.document_id WHERE p.id=?""", (passage_id,)).fetchone()
    if row is None:
        raise ValueError("Unknown passage")
    page = db.execute("SELECT width, height FROM pages WHERE document_id=? AND page_number=?",
                      (row["document_id"], row["page_number"])).fetchone()
    quote = _flat(quote if quote is not None else row["text"])[:800]
    return {
        "edition": {"doc_uid": row["document_id"], "pop_unique_id": row["pop_unique_id"],
                    "pop_document_id": row["pop_document_id"], "sha256": row["sha256"],
                    "canonical_work_id": row["canonical_work_id"] or None, "year": row["year"],
                    "edition": row["edition"], "status": row["status"], "superseded_by": row["superseded_by"]},
        "file": {"kind": "original_english" if row["feed"] == "zoho_english" else "translated_rendered_pdf",
                 "language": row["language"]},
        "locator": {"page_index": row["page_number"], "passage_id": row["id"], "bbox": json.loads(row["bbox"]),
                    "page_size": [page["width"], page["height"]], "table_locator": row["locator"] or None},
        "text": {"quote": quote},
        "extraction": {"method": row["extraction"], "quality": row["quality"]},
        "authority": {"tier": row["tier"], "state": row["state"], "title": row["title"]},
        "original_page": {"status": "unverified"},
        "support": {"status": "unchecked"},
    }


def check_pointer(db: sqlite3.Connection, evidence: dict, files_dir=None) -> list[dict]:
    """Return a list of problems; empty means the pointer is valid."""
    issues: list[dict] = []

    def bad(code, message):
        issues.append({"code": code, "message": message})

    ed, loc = evidence["edition"], evidence["locator"]
    doc = db.execute("SELECT * FROM documents WHERE id=?", (ed["doc_uid"],)).fetchone()
    if doc is None:
        return [{"code": "unknown_edition", "message": "Edition is not in the library"}]
    if doc["sha256"] != ed["sha256"]:
        bad("hash_mismatch", "Cited file hash differs from the stored edition")
    stored = (files_dir or config.FILES) / f"{doc['id']}.pdf"
    if not stored.is_file() or file_sha256(stored) != doc["sha256"]:
        bad("file_missing_or_changed", "Stored PDF is missing or its bytes changed")
    if not 1 <= loc["page_index"] <= doc["page_count"]:
        bad("page_out_of_range", "Page is outside the document")
    passage = db.execute("SELECT * FROM passages WHERE id=? AND document_id=? AND page_number=?",
                         (loc["passage_id"], doc["id"], loc["page_index"])).fetchone()
    if passage is None:
        bad("passage_not_on_page", "Passage does not belong to this page of this edition")
    else:
        quote = _flat(evidence["text"]["quote"])
        if not quote or quote not in _flat(passage["text"]):
            bad("quote_not_in_passage", "Quote is not an exact substring of the passage")
        page_text = db.execute("SELECT text FROM pages WHERE document_id=? AND page_number=?",
                               (doc["id"], loc["page_index"])).fetchone()["text"]
        if passage["kind"] == "text" and passage["quality"] == "ok" and quote and quote not in _flat(page_text):
            bad("quote_not_in_page", "Quote is not found in the page text")
        w, h = loc["page_size"]
        x0, y0, x1, y1 = loc["bbox"]
        if not (-5 <= x0 < x1 <= w + 5 and -5 <= y0 < y1 <= h + 5):
            bad("bbox_outside_page", "Highlight box lies outside the page")
    if doc["superseded_by"]:
        bad("superseded", f"Edition superseded by {doc['superseded_by']}")
    if doc["status"] != "approved":
        bad("not_approved", f"Edition status is {doc['status']}")
    return issues
