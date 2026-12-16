from __future__ import annotations

import base64
import os
import re
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal
from urllib.parse import quote as urlquote

import pymupdf
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import answer_sop, catalog, citations, config, highlight, parse, retrieve, store, votes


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
    method: Literal["current", "simple", "both"] = "current"


class AnswerRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    crop: str = Field("", max_length=200)
    state: str = Field("Punjab", max_length=100)
    model: Literal["", "minimax", "claude", "openai"] = ""


class Vote(BaseModel):
    choice: Literal["current", "simple", "same", "neither"]
    question: str = Field(max_length=4000)
    state: str = Field("", max_length=100)
    crop: str = Field("", max_length=200)
    structure: str = Field("", max_length=400)
    name: str = Field("", max_length=100)
    note: str = Field("", max_length=4000)
    current: str = Field("", max_length=60000)
    simple: str = Field("", max_length=60000)
    sources: list[str] = Field(default_factory=list, max_length=200)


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

    @app.get("/old", response_class=HTMLResponse)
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
        from . import agent, facts, simple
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
        except RuntimeError as error:
            raise HTTPException(503, str(error)) from None
        given = [(s.document_id, s.page) for s in request.sources]
        cited = [{k: p[k] for k in ("document_id", "page", "title", "tier")} for p in pages]

        def placed(answer, used, found):
            answer, added = facts.onto(answer, used, given)
            places = dict(enumerate(given + [(a["document_id"], a["page"]) for a in added], 1))
            return {"answer": answer, "added_sources": added, "marks": facts.marks(answer, places, found)}

        def current():
            if os.getenv("AUTHORTOOL_WRITER", "facts") != "facts":
                answer = agent.draft(client, request.question, request.crop, pages, state=request.state,
                                     structure=chosen)
                return {"answer": answer, "added_sources": [], "marks": []}
            conn = db()
            try:
                answer, used, report = facts.draft(client, request.question, request.crop, list(cited), chosen, conn)
            finally:
                conn.close()
            return placed(answer, used, report["marks"])

        def one_step():
            conn = db()
            try:
                return placed(*simple.draft(client, request.question, request.crop, request.state, list(cited), chosen,
                                            structures, conn, files))
            finally:
                conn.close()

        writers = {"current": current, "simple": one_step}
        structure = {k: chosen[k] for k in ("id", "domain", "sub_category")}
        if request.method != "both":
            try:
                return {"structure": structure, "method": request.method, **writers[request.method]()}
            except RuntimeError as error:
                raise HTTPException(503, str(error)) from None

        def attempt(method):
            try:
                return {"method": method, **writers[method]()}
            except Exception as error:
                return {"method": method, "error": str(error) or type(error).__name__}
        conn = db()
        try:
            facts.load(client, conn, cited)
        except RuntimeError as error:
            raise HTTPException(503, str(error)) from None
        finally:
            conn.close()
        with ThreadPoolExecutor(2) as pool:
            return {"structure": structure, "method": "both", "drafts": list(pool.map(attempt, writers))}

    @app.post("/api/votes")
    def add_vote(request: Vote):
        votes.save(request.model_dump())
        return votes.counts(votes.load())

    @app.get("/api/votes")
    def vote_counts():
        return votes.counts(votes.load())

    @app.get("/api/votes.csv")
    def vote_sheet():
        return Response(votes.to_csv(votes.load()), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="answer-votes.csv"'})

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

    answers: dict[str, dict] = {}

    @app.get("/", response_class=HTMLResponse)
    @app.get("/new", response_class=HTMLResponse)
    def new_page():
        return (Path(__file__).parent / "web" / "new.html").read_text(encoding="utf-8")

    @app.get("/api/models")
    def models():
        from .answerer import llm
        return llm.available()

    @app.post("/api/answer/start")
    def start_answer(request: AnswerRequest):
        import threading
        from .answerer import pipeline
        job = secrets.token_hex(8)
        answers[job] = {}

        def run():
            conn = db()
            try:
                answers[job] = {"status": 200, "body": pipeline.answer(conn, request.question, request.crop,
                                                                       request.state, request.model or None)}
            except Exception as error:
                answers[job] = {"status": 503, "body": {"detail": str(error) or type(error).__name__}}
            finally:
                conn.close()
        threading.Thread(target=run, daemon=True).start()
        return {"job": job}

    @app.get("/api/answer/{job}")
    def answer_result(job: str):
        got = answers.get(job)
        if got is None:
            raise HTTPException(404, "This answer is no longer available. Ask again.")
        if not got:
            return {"done": False}
        answers.pop(job, None)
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
        with parse.PDF_LOCK, pymupdf.open(path) as pdf_:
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
            for rect in highlight.rects(page, quote):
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


app = create_app()
