from __future__ import annotations

import contextvars
import logging
import uuid
import json
import re
import time
from datetime import datetime

from .. import config
from . import pagemap

FOLDER = config.DATA / "traces"
CURRENT: contextvars.ContextVar[dict | None] = contextvars.ContextVar("answer_trace", default=None)


def start(**info) -> tuple[dict, contextvars.Token]:
    record = {"started": datetime.now().isoformat(timespec="seconds"), **info, "stages": {}, "_clock": time.perf_counter(),
              "_docs": {}}
    return record, CURRENT.set(record)


def active() -> dict | None:
    return CURRENT.get()


def add(key: str, value) -> None:
    record = CURRENT.get()
    if record is not None:
        record.setdefault(key, []).append(value)


def put(key: str, value) -> None:
    record = CURRENT.get()
    if record is not None:
        record[key] = value


PROGRESS = contextvars.ContextVar("progress", default=None)


def progress(message):
    callback = PROGRESS.get()
    if callback:
        callback(message)


def stage(name: str) -> None:
    record = CURRENT.get()
    if record is not None:
        record["stages"][name] = round(time.perf_counter() - record["_clock"], 1)


def page(db, doc: str, number: int) -> dict:
    record = CURRENT.get()
    cache = record["_docs"] if record is not None else {}
    if doc not in cache:
        row = db.execute("SELECT title, year, edition, sha256 FROM documents WHERE id=?", (doc,)).fetchone()
        cache[doc] = dict(row) if row else {}
    info = cache[doc]
    lab = pagemap.label(doc, number)
    return {"document_id": doc, "title": (info.get("title") or "")[:90], "year": info.get("year"), "edition": info.get("edition"),
            "sha256": info.get("sha256"), "pdf_page": number, "printed_page": lab.get("printed"),
            "chapter": lab.get("chapter", ""), "sections": lab.get("sections", [])}


def save(record: dict, end: contextvars.Token) -> str:
    CURRENT.reset(end)
    record["seconds"] = round(time.perf_counter() - record.pop("_clock"), 1)
    record.pop("_docs", None)
    slug = re.sub(r"[^a-z0-9]+", "-", str(record.get("question", "")).lower()).strip("-")[:50] or "answer"
    path = FOLDER / f"{datetime.now():%Y%m%d-%H%M%S}-{slug}-{uuid.uuid4().hex[:8]}.json"
    if atomic_save(path, record):
        return path.name
    return ""


def atomic_save(path, data):
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf8")
        tmp.replace(path)
        return True
    except OSError:
        logging.getLogger(__name__).exception("Local storage unavailable for %s", path.parent.name)
        return False
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def check_storage():
    result = {}
    for folder in (FOLDER, config.DATA / "evidence_cache"):
        path = folder / (uuid.uuid4().hex + ".probe")
        try:
            result[folder.name] = atomic_save(path, {"ok": True}) and json.loads(path.read_text()) == {"ok": True}
        except (OSError, ValueError):
            result[folder.name] = False
        finally:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                result[folder.name] = False
    return result
