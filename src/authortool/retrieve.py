from __future__ import annotations

import sqlite3

import numpy as np

from . import search as lexical
from . import textnorm

RRF_K = 60
CANDIDATES = 100
DENSE_FOUND = 0.55
MODES = ("lexical", "dense", "hybrid")


def passage_input(context: str, text: str) -> str:
    return f"{context}\n{text}" if context else text


def index_vectors(db: sqlite3.Connection, encoder, batch: int = 16, progress=None,
                  include_older: bool = False) -> int:
    todo = db.execute(f"""SELECT p.id, p.context, p.text FROM passages p JOIN documents d ON d.id = p.document_id
                          WHERE NOT EXISTS (SELECT 1 FROM passage_vectors v WHERE v.passage_id=p.id AND v.model=?)
                          {'' if include_older else 'AND d.superseded_by IS NULL'}""", (encoder.name,)).fetchall()
    todo.sort(key=lambda r: len(r["context"]) + len(r["text"]))
    for i in range(0, len(todo), batch):
        rows = todo[i:i + batch]
        vecs = encoder.encode([passage_input(r["context"], r["text"]) for r in rows])
        db.executemany("INSERT OR REPLACE INTO passage_vectors(passage_id, model, vec) VALUES(?,?,?)",
                       [(r["id"], encoder.name, v.astype(np.float32).tobytes()) for r, v in zip(rows, vecs)])
        db.commit()
        if progress:
            progress(min(i + batch, len(todo)), len(todo))
    return len(todo)


class _Matrix:

    def __init__(self):
        self.model, self.last_rowid, self.count = None, 0, 0
        self.ids, self.mat, self.pos = np.zeros(0, dtype=np.int64), None, {}

    def get(self, db, model: str):
        top, count = db.execute("SELECT coalesce(max(rowid), 0), count(*) FROM passage_vectors WHERE model=?",
                                (model,)).fetchone()
        if self.model != model or count < self.count:
            self.model, self.last_rowid, self.ids, self.mat, self.pos = model, 0, np.zeros(0, dtype=np.int64), None, {}
        if top > self.last_rowid:
            rows = db.execute("SELECT passage_id, vec FROM passage_vectors WHERE model=? AND rowid>?",
                              (model, self.last_rowid)).fetchall()
            new_ids, new_vecs = [], []
            for pid, blob in rows:
                vec = np.frombuffer(blob, dtype=np.float32)
                if pid in self.pos:
                    self.mat[self.pos[pid]] = vec
                else:
                    self.pos[pid] = len(self.ids) + len(new_ids)
                    new_ids.append(pid)
                    new_vecs.append(vec)
            if new_ids:
                block = np.vstack(new_vecs)
                self.mat = block if self.mat is None or not len(self.mat) else np.vstack([self.mat, block])
                self.ids = np.concatenate([self.ids, np.array(new_ids, dtype=np.int64)])
            self.last_rowid = top
        self.count = count
        if self.mat is None:
            self.mat = np.zeros((0, 1), dtype=np.float32)
        return self


_MATRICES: dict[str, _Matrix] = {}


class Retriever:
    def __init__(self, db: sqlite3.Connection, encoder=None):
        self.db, self.encoder = db, encoder
        path = db.execute("PRAGMA database_list").fetchone()[2] or f"memory:{id(db)}"
        self._matrix = _MATRICES.setdefault(path, _Matrix())
        self._eligible: dict[tuple, np.ndarray] = {}
        self._qvec: dict[str, np.ndarray] = {}

    def _step(self, terms, tier, state, statuses, editions, mode, qvec, only=None) -> dict[int, dict]:
        found: dict[int, dict] = {}
        if mode in ("lexical", "hybrid") and terms:
            for rank, r in enumerate(lexical._run(self.db, tier, state, textnorm.fts_match(terms), statuses,
                                                  CANDIDATES, editions, only), 1):
                found[r["passage_id"]] = {"row": r, "lexical_rank": rank, "dense_rank": None}
        if mode in ("dense", "hybrid") and qvec is not None:
            m = self._matrix.get(self.db, self.encoder.name)
            where, params = lexical.gate(tier, state, statuses, editions, only)
            key = (where, tuple(params), m.count)
            if key not in self._eligible:
                eligible = [x[0] for x in self.db.execute(
                    f"SELECT p.id FROM passages p JOIN documents d ON d.id=p.document_id WHERE {where}", params)]
                if len(self._eligible) > 64:
                    self._eligible.clear()
                self._eligible[key] = np.array([m.pos[pid] for pid in eligible if pid in m.pos], dtype=np.int64)
            rows_idx = self._eligible[key]
            if len(rows_idx):
                sims = m.mat[rows_idx] @ qvec
                top = [(int(m.ids[rows_idx[i]]), float(sims[i])) for i in np.argsort(-sims)[:CANDIDATES]]
                missing = [pid for pid, _ in top if pid not in found]
                rows = {}
                if missing:
                    rows = {r["passage_id"]: r for r in self.db.execute(
                        f"""SELECT {lexical.COLUMNS}, 0.0 AS score FROM passages p JOIN documents d
                            ON d.id=p.document_id WHERE p.id IN ({','.join('?' * len(missing))})""", missing)}
                for rank, (pid, sim) in enumerate(top, 1):
                    entry = found.setdefault(pid, {"row": rows.get(pid), "lexical_rank": None})
                    entry["dense_rank"], entry["cosine"] = rank, round(sim, 4)
        for e in found.values():
            e["fused"] = sum(1 / (RRF_K + r) for r in (e["lexical_rank"], e["dense_rank"]) if r)
        return found

    def _rank(self, found, base, terms, crop, limit, label, per_document) -> list[dict]:
        places = lexical.load_placements(self.db, {e["row"]["document_id"] for e in found.values()})
        for e in found.values():
            e["factor"], e["why"] = lexical._boosts(e["row"], base, crop, places[e["row"]["document_id"]])
        out, per_doc = [], {}
        for e in sorted(found.values(), key=lambda e: -e["fused"] * e["factor"]):
            doc = e["row"]["document_id"]
            if per_doc.get(doc, 0) >= per_document:
                continue
            per_doc[doc] = per_doc.get(doc, 0) + 1
            h = lexical.hit(e["row"], e["fused"] * e["factor"], e["why"], terms, crop, places[doc])
            h.update({"neighbours": lexical.neighbours(self.db, h["passage_id"]), "found_by": label,
                      "lexical_rank": e["lexical_rank"], "dense_rank": e["dense_rank"],
                      "cosine": e.get("cosine"), "fused": round(e["fused"], 5)})
            out.append(h)
            if len(out) >= limit:
                break
        return out

    @staticmethod
    def _strong(hits: list[dict]) -> bool:
        return any(h["lexical_rank"] or (h["cosine"] or 0) >= DENSE_FOUND for h in hits)

    def search(self, query: str, state: str, crop: str = "", *, include_central: bool = False,
               statuses: tuple[str, ...] = ("approved",), limit: int = 10, mode: str = "hybrid",
               ladder: bool = True, per_document: int = lexical.PER_DOCUMENT, only: list[str] | None = None,
               tiers: tuple[str, ...] | None = None) -> dict:
        if not state.strip():
            raise ValueError("The question's state is required")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode != "lexical" and self.encoder is None:
            raise ValueError("meaning-based search needs the encoder; use mode='lexical' or load models")
        terms = textnorm.tokens(query)
        if mode != "lexical" and query not in self._qvec:
            self._qvec[query] = self.encoder.encode([query])[0]
        qvec = self._qvec.get(query) if mode != "lexical" else None
        out: dict = {"terms": terms, "mode": mode, "state": [], "central": [], "older_editions": [], "ladder": []}

        def step(tier, editions, label):
            found = self._step(terms, tier, state, statuses, editions, mode, qvec, only)
            hits = self._rank(found, terms, terms, crop, limit, label, per_document)
            out["ladder"].append({"step": label, "candidates": len(found), "returned": len(hits),
                                  "found_relevant": self._strong(hits)})
            return hits

        if tiers is not None:
            for tier in tiers:
                out[tier] = step(tier, "current", f"{tier}, current edition")
            return out
        out["state"] = step("state", "current", "state, current edition")
        if ladder and not self._strong(out["state"]):
            out["older_editions"] += step("state", "older", "state, older edition")
        if include_central or (ladder and not self._strong(out["state"] + out["older_editions"])):
            out["central"] = step("central", "current", "central, current edition")
            if ladder and not self._strong(out["central"]):
                out["older_editions"] += step("central", "older", "central, older edition")
        if not any(s["returned"] for s in out["ladder"]):
            out["note"] = "No passage found. Steps tried: " + "; ".join(s["step"] for s in out["ladder"])
        return out


def best_available(db: sqlite3.Connection, mode: str = "hybrid") -> tuple[Retriever, str, str]:
    from .models import ENCODER, Encoder, Unavailable
    if mode == "lexical":
        return Retriever(db), "lexical", ""
    if not db.execute("SELECT 1 FROM passage_vectors WHERE model=? LIMIT 1", (ENCODER,)).fetchone():
        return Retriever(db), "lexical", "keyword search only: no passage vectors yet (run index-vectors)"
    try:
        return Retriever(db, Encoder()), mode, ""
    except Unavailable as err:
        return Retriever(db), "lexical", f"keyword search only: {err}"
