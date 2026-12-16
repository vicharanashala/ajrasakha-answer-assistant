from __future__ import annotations

import re

from .. import retrieve
from . import pagemap

STATUSES = ("approved", "provisional", "staged")
STATES = ("Punjab", "Haryana", "Himachal Pradesh", "Jammu", "Kashmir", "Ladakh", "Uttarakhand", "Uttar Pradesh", "Bihar",
          "Jharkhand", "West Bengal", "Odisha", "Assam", "Rajasthan", "Gujarat", "Maharashtra", "Madhya Pradesh",
          "Chhattisgarh", "Karnataka", "Kerala", "Tamil Nadu", "Andhra Pradesh", "Telangana", "Delhi", "Goa", "Sikkim",
          "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Tripura", "Arunachal")
STATE_WORD = re.compile(r"(?i)\b(" + "|".join(STATES) + r")\b")
ALIASES = {"paddy": ["rice"], "rice": ["paddy"], "mustard": ["raya", "rapeseed"], "gram": ["chickpea"],
           "maize": ["corn"], "bajra": ["pearl millet"], "moong": ["green gram"], "mash": ["black gram"]}


class Library:

    def __init__(self, db, state: str = "Punjab"):
        self.db, self.state = db, state
        self.retriever = retrieve.best_available(db)[0]
        if not pagemap.load():
            pagemap.build(db)
        self._regions: dict[str, dict[int, frozenset]] = {}
        rows = db.execute(
            """SELECT d.id, d.title, d.tier, d.year, d.page_count FROM documents d
               WHERE d.superseded_by IS NULL AND d.status IN ('approved','provisional','staged')
                 AND (d.tier IN ('central','general') OR d.state=? OR EXISTS (SELECT 1 FROM placements p
                      WHERE p.document_id=d.id AND lower(p.state)=lower(?)))""", (state, state)).fetchall()
        self.books = {r["id"]: dict(r) for r in rows}

    def text(self, doc: str, page: int) -> str:
        r = self.db.execute("SELECT text FROM pages WHERE document_id=? AND page_number=?", (doc, page)).fetchone()
        return r["text"] if r else ""

    def other_state(self, doc: str, page: int) -> bool:
        if doc not in self._regions:
            heads = [(r["page_number"], frozenset(s.lower() for s in STATE_WORD.findall(" ".join((r["text"] or "")[:160].split()))))
                     for r in self.db.execute("SELECT page_number, text FROM pages WHERE document_id=? ORDER BY page_number", (doc,))]
            regions, current = {}, frozenset()
            if len({s for _, f in heads for s in f}) >= 8:
                for page_no, found in heads:
                    current = found or current
                    regions[page_no] = current
            self._regions[doc] = regions
        states = self._regions[doc].get(page)
        return bool(states) and self.state.lower() not in states

    def crop_words(self, crop: str) -> list[str]:
        words = [w for w in re.findall(r"[a-z]+", crop.lower()) if len(w) > 2]
        return words + [a for w in list(words) for a in ALIASES.get(w, [])]

    def crop_chapters(self, crop: str, asked: str = "") -> list[tuple[str, list[int]]]:
        words = self.crop_words(crop)
        out = []
        for doc, b in self.books.items():
            if b["tier"] == "state":
                pages = pagemap.crop_pages(doc, words, asked)
                if pages:
                    out.append((doc, pages))
        breadth = {d: len({v.get("chapter") for v in (pagemap.load() or {}).get(d, {}).values() if v.get("chapter")}) for d, _ in out}
        out.sort(key=lambda x: (breadth[x[0]], str(self.books[x[0]]["year"] or ""), self.books[x[0]]["title"]), reverse=True)
        return [x for x in out if breadth[x[0]] * 2 >= breadth[out[0][0]]] if out else out

    def search(self, query: str, tier: str = "state", doc: str | None = None, pages: set[int] | None = None,
               limit: int = 5) -> list[dict]:
        out = self.retriever.search(query, self.state, "", statuses=STATUSES, limit=80, per_document=80,
                                    only=[doc] if doc else None, tiers=(tier,))
        rows, seen = [], set()
        for h in out[tier]:
            key = (h["document_id"], h["page"])
            if key in seen or (pages and h["page"] not in pages) or h["document_id"] not in self.books:
                continue
            if self.other_state(*key):
                continue
            seen.add(key)
            rows.append({"document_id": h["document_id"], "page": h["page"], "title": self.books[h["document_id"]]["title"],
                         "tier": tier, "snippet": " ".join((h.get("excerpt") or "").split())[:240]})
            if len(rows) >= limit:
                break
        return rows
