from __future__ import annotations

import base64
import os
import re
import secrets
from pathlib import Path
from urllib.parse import quote as urlquote

import pymupdf
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel

from . import answer_sop, catalog, citations, config, retrieve, store


class AskRequest(BaseModel):
    question: str
    state: str
    crop: str = ""
    topic: str = ""


class SourceSearch(BaseModel):
    query: str
    state: str


class SourceRef(BaseModel):
    document_id: str
    page: int


class DraftRequest(BaseModel):
    question: str
    crop: str = ""
    state: str = ""
    sources: list[SourceRef]
    structure_id: int | None = None


class EvidenceRequest(BaseModel):
    passage_id: int
    quote: str | None = None


def create_app(db_path: Path | None = None, files_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="Anvaya", docs_url=None, redoc_url=None, openapi_url=None)
    files = Path(files_dir or config.FILES)
    password = os.getenv("AUTHORTOOL_PASSWORD", "")

    @app.middleware("http")
    async def require_password(request: Request, call_next):
        if password:
            given = ""
            header = request.headers.get("authorization", "")
            if header.lower().startswith("basic "):
                try:
                    given = base64.b64decode(header[6:]).decode("utf-8").partition(":")[2]
                except ValueError:
                    given = ""
            if not secrets.compare_digest(given.encode(), password.encode()):
                return Response("Password required", status_code=401,
                                headers={"WWW-Authenticate": 'Basic realm="Anvaya"'})
        return await call_next(request)

    def db():
        return store.connect(db_path)

    warm = {"ready": False}

    @app.on_event("startup")
    def warm_up():
        import threading

        def load():
            try:
                agent_client()
            except RuntimeError:
                pass
            conn = db()
            try:
                retriever, mode, _ = retrieve.best_available(conn)
                if retriever.encoder is not None:
                    retriever.encoder.encode(["warm up"])
                    retriever._matrix.get(conn, retriever.encoder.name)
            finally:
                conn.close()
                warm["ready"] = True
        threading.Thread(target=load, daemon=True).start()

    @app.get("/api/ready")
    def ready():
        return warm

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8")

    @app.get("/api/states")
    def states():
        conn = db()
        try:
            rows = conn.execute("""SELECT p.state, count(DISTINCT d.id) AS books FROM documents d
                                   JOIN placements p ON p.document_id=d.id
                                   WHERE d.superseded_by IS NULL AND d.tier='state' AND p.state<>''
                                   GROUP BY p.state ORDER BY p.state""").fetchall()
            central = conn.execute("SELECT count(*) FROM documents WHERE superseded_by IS NULL AND tier='central'").fetchone()[0]
        finally:
            conn.close()
        return {"states": [dict(r) for r in rows], "central_books": central}

    @app.get("/api/eligibility")
    def eligibility():
        if not config.SNAPSHOT.is_file():
            raise HTTPException(404, "No catalog snapshot configured")
        return catalog.report(catalog.load_snapshot(config.SNAPSHOT))

    @app.post("/api/ask")
    def ask(request: AskRequest):
        from . import agent
        if not request.question.strip() or not request.state.strip():
            raise HTTPException(422, "question and state are required")
        conn = db()
        try:
            retriever, _, _ = retrieve.best_available(conn)
            try:
                out = agent.research(conn, retriever, request.question, request.state, request.crop, request.topic,
                                     client=agent_client())
            except RuntimeError as error:
                raise HTTPException(503, str(error)) from None
        finally:
            conn.close()
        for c in out["citations"]:
            if c["document_id"]:
                c["page_image"] = (f"/api/documents/{c['document_id']}/pages/{c['page']}.png"
                                   f"?quote={urlquote(c['quote'][:2000])}")
        return out

    @app.get("/api/books")
    def books(state: str = Query(min_length=1)):
        conn = db()
        try:
            rows = conn.execute("""SELECT d.id, d.title, d.tier, d.page_count,
                                     (SELECT group_concat(DISTINCT p.crop) FROM placements p
                                       WHERE p.document_id=d.id AND p.crop<>'') AS crops
                                   FROM documents d WHERE d.superseded_by IS NULL AND (d.tier='central' OR
                                     EXISTS (SELECT 1 FROM placements p WHERE p.document_id=d.id AND lower(p.state)=lower(?)))
                                   ORDER BY d.tier='central', d.title""", (state,)).fetchall()
        finally:
            conn.close()
        return [dict(r) for r in rows]

    @app.post("/api/sources/search")
    def source_search(request: SourceSearch):
        from . import agent
        conn = db()
        try:
            retriever, _, _ = retrieve.best_available(conn)
            lib = agent.Library(conn, request.state, retriever, names=[])
            rows = lib.search_rows(request.query, scope="state", limit=10) + lib.search_rows(request.query, scope="central", limit=6)
        finally:
            conn.close()
        for r in rows:
            book = lib.books.get(r["book"], {})
            r["page_image"] = f"/api/documents/{r['document_id']}/pages/{r['page']}.png"
            r["page_count"] = book.get("page_count", r["page"])
            r["title"] = book.get("title", r["title"])
        return rows

    @app.post("/api/draft")
    def make_draft(request: DraftRequest):
        from . import agent, facts
        if not request.sources:
            raise HTTPException(422, "Approve at least one source first")
        conn = db()
        try:
            pages = []
            for i, s in enumerate(request.sources, 1):
                row = conn.execute("""SELECT d.title, d.tier FROM pages p JOIN documents d ON d.id=p.document_id
                                      WHERE p.document_id=? AND p.page_number=?""", (s.document_id, s.page)).fetchone()
                if row is None:
                    continue
                text = agent.page_text(conn, s.document_id, s.page, files)
                pages.append({"n": i, "title": row["title"], "page": s.page, "tier": row["tier"], "text": text,
                              "document_id": s.document_id})
        finally:
            conn.close()
        if not pages:
            raise HTTPException(422, "None of these pages could be read. Add another source.")
        structures = answer_sop.load()
        try:
            client = agent_client()
            chosen = next((s for s in structures if s["id"] == request.structure_id), None)
            if chosen is None:
                chosen = agent.pick_structure(client, request.question, request.crop, structures)
            from_facts = os.getenv("AUTHORTOOL_WRITER", "facts") == "facts"
            added = []
            if from_facts:
                cited = [{k: p[k] for k in ("document_id", "page", "title", "tier")} for p in pages]
                conn = db()
                try:
                    answer, used, _ = facts.draft(client, request.question, request.crop, cited, chosen, conn)
                finally:
                    conn.close()
                answer, added = facts.onto(answer, used, [(s.document_id, s.page) for s in request.sources])
            else:
                answer = agent.draft(client, request.question, request.crop, pages, state=request.state,
                                     structure=chosen)
        except RuntimeError as error:
            raise HTTPException(503, str(error)) from None
        return {"answer": answer, "structure": {k: chosen[k] for k in ("id", "domain", "sub_category")},
                "added_sources": added, "from_facts": from_facts}

    drafts: dict[str, dict] = {}

    @app.post("/api/draft/start")
    def start_draft(request: DraftRequest):
        import threading
        job = secrets.token_hex(8)
        drafts[job] = {}

        def run():
            try:
                drafts[job] = {"status": 200, "body": make_draft(request)}
            except HTTPException as error:
                drafts[job] = {"status": error.status_code, "body": {"detail": error.detail}}
            except Exception as error:
                drafts[job] = {"status": 500, "body": {"detail": f"Drafting failed: {error}"}}
        threading.Thread(target=run, daemon=True).start()
        return {"job": job}

    @app.get("/api/draft/{job}")
    def draft_result(job: str):
        got = drafts.get(job)
        if got is None:
            raise HTTPException(404, "This draft is no longer available. Press Redraft.")
        if not got:
            return {"done": False}
        drafts.pop(job, None)
        if got["status"] != 200:
            raise HTTPException(got["status"], got["body"]["detail"])
        return {"done": True, **got["body"]}

    @app.get("/api/structures")
    def structures():
        return [{k: s[k] for k in ("id", "domain", "sub_category", "detailed")} for s in answer_sop.load()]

    @app.post("/api/ask/stream")
    def ask_stream(request: AskRequest):
        import json as _json
        import queue
        import threading
        from . import agent
        if not request.question.strip() or not request.state.strip():
            raise HTTPException(422, "question and state are required")
        events: queue.Queue = queue.Queue()

        def work():
            conn = store.connect(db_path)
            try:
                retriever, _, _ = retrieve.best_available(conn)
                out = agent.research(conn, retriever, request.question, request.state, request.crop, request.topic,
                                     client=agent_client(), on_step=lambda e: events.put({"type": "step", **e}))
                for c in out["citations"]:
                    if c["document_id"]:
                        c["page_image"] = (f"/api/documents/{c['document_id']}/pages/{c['page']}.png"
                                           f"?quote={urlquote(c['quote'][:2000])}")
                        c["page_count"] = conn.execute("SELECT page_count FROM documents WHERE id=?",
                                                       (c["document_id"],)).fetchone()[0]
                events.put({"type": "result", **out})
            except Exception as err:
                events.put({"type": "error", "detail": str(err)[:300]})
            finally:
                conn.close()
                events.put(None)

        threading.Thread(target=work, daemon=True).start()

        def stream():
            while (event := events.get()) is not None:
                yield f"data: {_json.dumps(event, ensure_ascii=False)}\n\n"
        return StreamingResponse(stream(), media_type="text/event-stream")

    client_cache: dict = {}

    def agent_client():
        from . import agent
        if "c" not in client_cache:
            client_cache["c"] = agent._client()
        return client_cache["c"]

    @app.get("/api/search")
    def search(q: str = Query(min_length=1), state: str = Query(min_length=1), crop: str = "",
               central: bool = False, provisional: bool = False, limit: int = Query(10, ge=1, le=50),
               mode: str = Query("hybrid", pattern="^(lexical|dense|hybrid)$"), ladder: bool = True):
        statuses = ("approved", "provisional") if provisional else ("approved",)
        conn = db()
        try:
            retriever, effective, note = retrieve.best_available(conn, mode)
            out = retriever.search(q, state, crop, include_central=central, statuses=statuses, limit=limit,
                                   mode=effective, ladder=ladder)
            if note:
                out["fallback_note"] = note
            return out
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        finally:
            conn.close()

    @app.get("/api/documents/{doc_id}/pdf")
    def pdf(doc_id: str):
        conn = db()
        try:
            row = conn.execute("SELECT id FROM documents WHERE id=?", (doc_id,)).fetchone()
        finally:
            conn.close()
        path = files / f"{doc_id}.pdf"
        if row is None or path.resolve().parent != files.resolve() or not path.is_file():
            raise HTTPException(404, "Unknown edition")
        return FileResponse(path, media_type="application/pdf", headers={"Content-Disposition": "inline"})

    @app.get("/api/documents/{doc_id}/pages/{number}.png")
    def page_image(doc_id: str, number: int, dpi: int = Query(110, ge=50, le=200), bbox: str = "", quote: str = ""):
        conn = db()
        try:
            row = conn.execute("SELECT id FROM documents WHERE id=?", (doc_id,)).fetchone()
        finally:
            conn.close()
        path = files / f"{doc_id}.pdf"
        if row is None or path.resolve().parent != files.resolve() or not path.is_file():
            raise HTTPException(404, "Unknown edition")
        with pymupdf.open(path) as pdf_:
            if not 1 <= number <= pdf_.page_count:
                raise HTTPException(404, "Page out of range")
            page = pdf_[number - 1]
            if bbox:
                try:
                    x0, y0, x1, y1 = (float(v) for v in bbox.split(","))
                except ValueError:
                    raise HTTPException(400, "bbox must be x0,y0,x1,y1") from None
                page.draw_rect(pymupdf.Rect(x0, y0, x1, y1), color=(1, 0.55, 0), width=2, fill=(1, 0.85, 0),
                               fill_opacity=0.25)
            for rect in quote_rects(page, quote):
                page.draw_rect(rect, color=None, fill=(1, 0.85, 0), fill_opacity=0.35)
            return Response(page.get_pixmap(dpi=dpi).tobytes("png"), media_type="image/png")

    @app.post("/api/evidence")
    def evidence(request: EvidenceRequest):
        conn = db()
        try:
            record = citations.make_evidence(conn, request.passage_id, request.quote)
            return {"evidence": record, "issues": citations.check_pointer(conn, record, files)}
        except ValueError as error:
            raise HTTPException(404, str(error)) from None
        finally:
            conn.close()

    @app.post("/api/evidence/check")
    def check(record: dict):
        conn = db()
        try:
            return {"issues": citations.check_pointer(conn, record, files),
                    "note": "Pointer validity only; claim support is not machine-verified."}
        finally:
            conn.close()

    return app


LIGATURES = str.maketrans({"ϐ": "f", "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"})
SPLIT = re.compile(r"[/–—-]")
TABLE_ROW = re.compile(r"Table row(?: \((.*?)\))?: (.*)")


def _tokens(text: str) -> list[str]:
    out = []
    for part in SPLIT.split((text or "").translate(LIGATURES).lower()):
        out += [t for t in (re.sub(r"[^0-9a-z]", "", w) for w in part.split()) if t]
    return out


def _page_tokens(page) -> list[tuple[str, list]]:
    words = page.get_text("words", sort=True)
    out = []
    i = 0
    while i < len(words):
        w = words[i]
        text, rects = w[4], [pymupdf.Rect(w[:4])]
        while text.endswith(("-", "­")) and i + 1 < len(words) and words[i + 1][6] != w[6]:
            i += 1
            text = text.rstrip("-­") + words[i][4]
            rects.append(pymupdf.Rect(words[i][:4]))
        out += [(t, rects) for t in _tokens(text)]
        i += 1
    return out


def _run_rects(page, quote: str, min_run: int = 3) -> list:
    page_toks = _page_tokens(page)
    words = [t for t, _ in page_toks]
    starts: dict = {}
    for j, t in enumerate(words):
        starts.setdefault(t, []).append(j)
    q = _tokens(quote)
    runs = []
    last = None
    i = 0
    while i < len(q):
        best, at = 0, -1
        for j in starts.get(q[i], ()):
            n = 0
            while i + n < len(q) and j + n < len(words) and q[i + n] == words[j + n]:
                n += 1
            if n > best or (n == best and last is not None and abs(j - last) < abs(at - last)):
                best, at = n, j
        if best >= min_run:
            runs.append((at, best))
            last = at + best
            i += best
        else:
            i += 1
    anchors = [(a, n) for a, n in runs if n >= 6]
    if anchors:
        runs = [(a, n) for a, n in runs
                if n >= 6 or any(b - 60 <= a <= b + m + 60 for b, m in anchors)]
    return [r for a, n in runs for j in range(a, a + n) for r in page_toks[j][1]]


def _table_rects(page, rows: list[str]) -> list:
    wanted = [set(_tokens(" ".join(filter(None, m.groups())))) for m in rows]
    rects = []
    for table in page.find_tables().tables:
        for row, cells in zip(table.rows, table.extract()):
            have = set(_tokens(" ".join(c or "" for c in cells)))
            if have and any(len(have & w) >= max(2, 0.7 * len(have)) for w in wanted):
                rects.append(pymupdf.Rect(row.bbox))
    return rects


def _merge_lines(rects: list) -> list:
    lines: dict = {}
    for r in rects:
        lines.setdefault((round(r.y0), round(r.y1)), []).append(r)
    out = []
    for group in lines.values():
        group.sort(key=lambda r: r.x0)
        cur = pymupdf.Rect(group[0])
        for r in group[1:]:
            if r.x0 - cur.x1 < 12:
                cur |= r
            else:
                out.append(cur)
                cur = pymupdf.Rect(r)
        out.append(cur)
    return out


def quote_rects(page, quote: str) -> list:
    rows = [m for m in (TABLE_ROW.match(line.strip()) for line in (quote or "").splitlines()) if m]
    rects = _merge_lines(_run_rects(page, quote))
    if rows or "Table" in (quote or ""):
        rows = rows or [m for m in TABLE_ROW.finditer(quote)]
        if rows:
            rects += _table_rects(page, rows)
    return rects


app = create_app()
