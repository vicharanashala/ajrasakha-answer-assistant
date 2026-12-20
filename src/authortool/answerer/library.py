from __future__ import annotations

import math
import re

from .. import retrieve, textnorm
from . import pagemap, trace

STATUSES = ("approved", "provisional", "staged")
STATES = ("Punjab", "Haryana", "Himachal Pradesh", "Jammu", "Kashmir", "Ladakh", "Uttarakhand", "Uttar Pradesh", "Bihar",
          "Jharkhand", "West Bengal", "Odisha", "Assam", "Rajasthan", "Gujarat", "Maharashtra", "Madhya Pradesh",
          "Chhattisgarh", "Karnataka", "Kerala", "Tamil Nadu", "Andhra Pradesh", "Telangana", "Delhi", "Goa", "Sikkim",
          "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Tripura", "Arunachal")
STATE_WORD = re.compile(r"(?i)\b(" + "|".join(STATES) + r")\b")
ALIASES = {"paddy": ["rice"], "rice": ["paddy"], "mustard": ["raya", "rapeseed"], "gram": ["chickpea"],
           "maize": ["corn"], "bajra": ["pearl millet"], "moong": ["green gram"], "mash": ["black gram"],
           "kinnow": ["citrus"], "lemon": ["citrus"], "mandarin": ["citrus"], "orange": ["citrus"]}


class Library:

    FUSE = 60

    def __init__(self, db, state: str = "Punjab"):
        self.db, self.state = db, state
        self.retriever = None
        self._pages = {}
        if not pagemap.load():
            raise RuntimeError("Chapter map missing. Build the page map before answering.")
        self._regions: dict[str, dict[int, frozenset]] = {}
        rows = db.execute(
            """SELECT d.id, d.title, d.tier, d.year, d.sha256, d.page_count FROM documents d
               WHERE d.superseded_by IS NULL AND d.status IN ('approved','provisional','staged')
                 AND (d.tier IN ('central','general') OR d.state=? OR EXISTS (SELECT 1 FROM placements p
                      WHERE p.document_id=d.id AND lower(p.state)=lower(?)))""", (state, state)).fetchall()
        self.books = {r["id"]: dict(r, own=r["tier"] == "state" or self.own_handbook(r["title"])) for r in rows}

    def own_handbook(self, title: str) -> bool:
        return bool(re.search(r"(?i)packages? of practices?", title)) and bool(self.state.strip() and re.search(r"(?<![a-z])"+re.escape(self.state.lower())+r"(?![a-z])",title.lower()))

    def region_names(self, text):
        return {s.lower() for s in STATE_WORD.findall(text)}

    def read_pages(self, doc, numbers):
        missing = [p for p in numbers if (doc, p) not in self._pages]
        if missing:
            sql = "SELECT page_number, text FROM pages WHERE document_id=? AND page_number IN (" + ",".join("?" * len(missing)) + ")"
            for p, text in self.db.execute(sql, (doc, *missing)):
                self._pages[doc, p] = textnorm.mend(text or "")
        return {p: self._pages[doc, p] for p in numbers if (doc, p) in self._pages}

    def text(self, doc: str, page: int) -> str:
        if (doc, page) in self._pages:
            return self._pages[doc, page]
        r = self.db.execute("SELECT text FROM pages WHERE document_id=? AND page_number=?", (doc, page)).fetchone()
        return textnorm.mend(r["text"] or "") if r else ""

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
        if {"moong", "mung"} & set(words) or re.search(r"\bgreen[ -]+gram\b", crop, re.I):
            return ["moong", "mung", "green gram"]
        if "mash" in words or re.search(r"\bblack[ -]+gram\b", crop, re.I):
            return ["mash", "black gram"]
        modifiers = {"spring", "summer", "winter", "autumn", "rainy", "season", "crop", "crops"}
        words = [w for w in words if w not in modifiers] or words
        words += [w[:-1] for w in words if len(w) > 3 and w.endswith("s") and not w.endswith("ss")]
        return words + [a for w in list(words) for a in ALIASES.get(w, [])]

    def crop_chapters(self, crop: str, asked: str = "") -> list[tuple[str, list[int]]]:
        return self._chapters(crop, asked) or self._chapters(crop, asked, True)

    def _chapters(self, crop: str, asked: str, allow_fodder: bool = False) -> list[tuple[str, list[int]]]:
        words = self.crop_words(crop)
        out = []
        for doc, b in self.books.items():
            if b["own"]:
                pages = pagemap.crop_pages(doc, words, asked, allow_fodder)
                if pages:
                    out.append((doc, pages))
        if not out:
            return out
        breadth = {d: len({v.get("chapter") for v in (pagemap.load() or {}).get(d, {}).values() if v.get("chapter")}) for d, _ in out}
        fit = {d: max(pagemap.heading_fit(pagemap.label(d, p).get("chapter", ""), words) for p in pages) for d, pages in out}
        widest, best = max(breadth.values()), max(fit.values())
        out = [x for x in out if breadth[x[0]] * 2 >= widest and fit[x[0]] >= min(best, 0.5)] or out
        season = re.compile(r"\b(?:spring|summer|winter|autumn|rainy season)\b",re.I)
        requested = {x.lower() for x in season.findall(crop+" "+asked)}
        def seasons(doc_pages):
            doc, ps = doc_pages
            return {x.lower() for p in ps for x in season.findall(pagemap.label(doc,p).get("chapter",""))}
        explicit = [pair for pair in out if requested & seasons(pair)]
        primary = [pair for pair in out if not seasons(pair) and fit[pair[0]]==1]
        if explicit:
            out = explicit
        elif not requested and primary and len(crop.split()) == 1:
            out = [pair for pair in out if not seasons(pair)]
        return sorted(out, key=lambda x: (fit[x[0]], breadth[x[0]], str(self.books[x[0]]["year"] or ""), x[0]), reverse=True)

    def _by_rare_words(self, query: str, doc: str, pages: set[int], hits: list[dict]) -> list[dict]:
        pages = sorted(pages)
        texts = {p: self.text(doc, p) for p in pages}
        score = dict.fromkeys(pages, 0.0)
        topical = set()
        patterns = [(name, re.compile(pattern, re.I)) for name, pattern in pagemap.SECTIONS]
        terms = textnorm.tokens(query)
        for term in terms:
            sections = {name for name, pattern in patterns if pattern.match(term)}
            stem = term[:-1] if len(term) > 4 and term.endswith("s") else term
            found = {p: len(re.findall(rf"\b{re.escape(stem)}(?:s|es|ing|ed)?\b", t, re.I)) for p, t in texts.items()}
            named = sum(n > 0 for n in found.values())
            if named:
                worth = math.log(1 + (len(pages) - named + 0.5) / (named + 0.5))
                for p, n in found.items():
                    if n and sections.intersection(pagemap.label(doc, p).get("sections", ())):
                        topical.add(p)
                    score[p] += worth * n * 2.2 / (n + 1.2)
        first = {}
        for h in hits:
            if h["page"] in pages:
                first.setdefault(h["page"], h)
        by_words = [p for p in sorted(pages, key=lambda p: -score[p]) if score[p] > 0]
        phrases = [re.compile(rf"\b{re.escape(a)}[\s-]+{re.escape(b)}s?\b", re.I)
                   for a, b in zip(terms, terms[1:])]
        for p in topical:
            if any(pattern.search(texts[p]) for pattern in phrases):
                score[p] *= 1.5
        by_words.sort(key=lambda p: -score[p])
        total = dict.fromkeys(pages, 0.0)
        for ranked in (list(first), by_words, [p for p in by_words if p in topical]):
            for k, p in enumerate(ranked):
                total[p] += 1 / (self.FUSE + k)
        return [first.get(p) or {"document_id": doc, "page": p, "excerpt": texts[p][:600]}
                for p in sorted(pages, key=lambda p: -total[p]) if total[p]]

    def search(self, query: str, tier: str = "state", doc: str | None = None, pages: set[int] | None = None,
               limit: int = 5) -> list[dict]:
        if doc is not None:
            if doc not in self.books or (pages is not None and not pages):
                return []
            tier = self.books[doc]["tier"]
        if self.retriever is None:
            self.retriever, self.mode, self.notice = retrieve.best_available(self.db)
        out = self.retriever.search(query, self.state, "", statuses=STATUSES, limit=80, per_document=80,
                                    only=[doc] if doc else None, tiers=(tier,), mode=self.mode)
        rows, seen_all, ranked = [], set(), []
        hits = out[tier]
        if doc and pages:
            hits = self._by_rare_words(query, doc, pages, hits)
        for h in hits:
            key = (h["document_id"], h["page"])
            if key in seen_all:
                continue
            seen_all.add(key)
            if len(rows) >= limit:
                status = "cut: limit reached"
            elif h["document_id"] not in self.books:
                status = "rejected: document not visible for this state"
            elif pages and h["page"] not in pages:
                status = "rejected: outside the crop chapter pages"
            elif self.other_state(*key):
                status = "rejected: another state's section"
            else:
                status = "kept"
                rows.append({"document_id": h["document_id"], "page": h["page"], "title": self.books[h["document_id"]]["title"],
                             "tier": tier, "snippet": " ".join(textnorm.mend(h.get("excerpt") or "").split())[:240]})
            ranked.append([h["document_id"], h["page"], status])
        trace.add("searches", {"query": query, "tier": tier, "only_document": doc, "chapter_pages": sorted(pages) if pages else None,
                               "limit": limit, "candidates": ranked})
        return rows
