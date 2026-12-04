from __future__ import annotations

import json
import re
import sqlite3

from . import textnorm

BOOSTS = {"crop": 1.25, "title": 0.20}
WILDCARD_CROPS = {"all", "all crops", "multiple crops", "general", ""}
PER_DOCUMENT = 3
CONTEXT_WEIGHT = 0.3
COLUMNS = """p.id AS passage_id, p.document_id, p.page_number, p.kind, p.text, p.context, p.bbox, p.locator,
             p.extraction, p.quality, d.title, d.tier, d.state, d.year, d.edition, d.status, d.superseded_by,
             d.source_url, d.season, d.domains, d.advisory_type, d.release_date"""


def crop_tokens(crop: str) -> set[str]:
    return set(re.findall(r"[a-z]+", re.sub(r"\(.*?\)", " ", crop.casefold())))


def crop_matches(query_crop: str, placement_crops: list[str]) -> bool:
    want = crop_tokens(query_crop)
    return any(c.casefold().strip() in WILDCARD_CROPS or (want & crop_tokens(c)) for c in placement_crops)


def _allowed(statuses: tuple[str, ...]) -> str:
    return ",".join("'%s'" % s for s in statuses if s in ("approved", "provisional", "staged"))


def gate(tier: str, state: str, statuses, editions: str = "current", only=None) -> tuple[str, list]:
    where = [f"d.status IN ({_allowed(statuses)})", "d.tier=?",
             "d.superseded_by IS NULL" if editions == "current" else "d.superseded_by IS NOT NULL"]
    params: list = [tier]
    if tier == "state":
        where.append("EXISTS (SELECT 1 FROM placements pl WHERE pl.document_id=d.id AND lower(pl.state)=lower(?))")
        params.append(state)
    if only:
        where.append(f"d.id IN ({','.join('?' * len(only))})")
        params.extend(only)
    return " AND ".join(where), params


def _run(db, tier: str, state: str, match: str, statuses, depth: int, editions: str = "current",
         only=None) -> list[sqlite3.Row]:
    where, params = gate(tier, state, statuses, editions, only)
    rank = f"bm25(passage_fts, {CONTEXT_WEIGHT}, 1.0)"
    sql = f"""SELECT {COLUMNS}, {rank} AS score
              FROM passage_fts JOIN passages p ON p.id = passage_fts.rowid
              JOIN documents d ON d.id = p.document_id
              WHERE passage_fts MATCH ? AND {where}
              ORDER BY {rank} LIMIT ?"""
    return db.execute(sql, [match, *params, depth]).fetchall()


def excerpt(text: str, terms: list[str], width: int = 600) -> str:
    flat = re.sub(r"\s+", " ", text)
    hits = [i for t in terms if (i := flat.casefold().find(t.casefold())) >= 0]
    start = max(0, min(hits) - 120) if hits else 0
    return flat[start:start + width]


def _boosts(r, base, crop, placements) -> tuple[float, list[str]]:
    factor, why = 1.0, []
    if crop and crop_matches(crop, placements):
        factor *= BOOSTS["crop"]; why.append("crop")
    if base:
        overlap = len(set(base) & set(textnorm.tokens(r["title"]))) / len(base)
        if overlap:
            factor *= 1 + BOOSTS["title"] * overlap; why.append("title")
    return factor, why


def neighbours(db, passage_id: int) -> dict:
    p = db.execute("SELECT document_id, page_number, ordinal, kind, locator FROM passages WHERE id=?",
                   (passage_id,)).fetchone()
    if p is None:
        return {}

    def one(sql, args):
        r = db.execute(f"SELECT id, page_number, kind, locator, text FROM passages WHERE {sql}", args).fetchone()
        return None if r is None else {"passage_id": r["id"], "page": r["page_number"], "kind": r["kind"],
                                       "locator": r["locator"], "text": r["text"]}

    doc, page, ordinal = p["document_id"], p["page_number"], p["ordinal"]
    before = (one("document_id=? AND page_number=? AND ordinal<? AND kind<>'table_row' ORDER BY ordinal DESC LIMIT 1",
                  (doc, page, ordinal))
              or one("document_id=? AND page_number<? AND kind<>'table_row' ORDER BY page_number DESC, ordinal DESC LIMIT 1",
                     (doc, page)))
    after = one("document_id=? AND page_number=? AND ordinal>? AND kind<>'table_row' ORDER BY ordinal LIMIT 1",
                (doc, page, ordinal))
    out = {"before": before, "after": after}
    if p["kind"] == "table_row":
        table = p["locator"].split(",")[0]
        out["table"] = one("document_id=? AND page_number=? AND kind='table' AND locator=?", (doc, page, table))
    return out


def load_placements(db, doc_ids) -> dict[str, list[str]]:
    return {doc_id: [x["crop"] for x in db.execute("SELECT crop FROM placements WHERE document_id=?", (doc_id,))]
            for doc_id in doc_ids}


def hit(r, score: float, why: list[str], terms: list[str], crop: str, placements) -> dict:
    return {
        "passage_id": r["passage_id"], "document_id": r["document_id"], "title": r["title"],
        "tier": r["tier"], "state": r["state"], "year": r["year"], "edition": r["edition"],
        "status": r["status"], "superseded_by": r["superseded_by"], "page": r["page_number"], "kind": r["kind"],
        "locator": r["locator"], "quality": r["quality"], "extraction": r["extraction"],
        "bbox": json.loads(r["bbox"]), "score": round(score, 4), "excerpt": excerpt(r["text"], terms),
        "crop_match": bool(crop and crop_matches(crop, placements)),
        "original_page_verified": False, "boosts": why,
        "metadata": {"season": r["season"], "advisory_type": r["advisory_type"],
                     "domains": json.loads(r["domains"] or "[]"), "release_date": r["release_date"]},
    }
