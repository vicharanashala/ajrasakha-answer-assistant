from __future__ import annotations

import json
import re
import time

from .. import answer_sop, config
from . import llm
from .find import find, read_json
from .library import Library
from .write import write

KIND = """Classify a farmer's question into the one answer structure that fits it best. Translate local names first \
(peeli kungi = yellow rust, gobh di sundi = stem borer). If the farmer names a disease or pest and asks how to control it, \
use the control structure. Reply only JSON: {"id": number}"""


def structure(question: str, crop: str, log=None) -> dict:
    options = answer_sop.load()
    menu = "\n".join(f"{s['id']}: {s['domain']} > {s.get('category', '')} > {s['sub_category']}" for s in options)
    got = read_json(llm.ask(KIND, f"Question: {question}\nCrop: {crop}\n\nStructures:\n{menu}", 6000, "low", log=log))
    return next((s for s in options if str(s["id"]) == str(got.get("id"))), {})


def example(s: dict) -> str:
    models = json.loads(config.MODEL_ANSWERS.read_text(encoding="utf-8")) if config.MODEL_ANSWERS.is_file() else {}
    near = [x for x in answer_sop.load() if str(x["id"]) in models and x.get("domain") == s.get("domain")]
    near.sort(key=lambda x: (x["id"] != s.get("id"), x.get("category") != s.get("category"), x["id"]))
    return models[str(near[0]["id"])][:6000] if near else ""


def answer(db, question: str, crop: str, state: str = "Punjab", provider: str | None = None) -> dict:
    token = llm.CHOSEN.set(provider)
    try:
        log, started = [], time.perf_counter()
        lib = Library(db, state or "Punjab")
        kind = structure(question, crop, log)
        found = find(lib, question, crop, kind.get("sections", []), log=log)
        texts = [lib.text(p["document_id"], p["page"]) for p in found["pages"]]
        out = write(question, crop, lib.state, found["needs"], found["pages"], texts, log=log, example=example(kind),
                    subject=found.get("subject", []), sop=kind)
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", out["answer"])})
        sources = [{"n": k + 1, "document_id": p["document_id"], "page": p["page"], "title": p["title"], "tier": p["tier"],
                    "cited": k + 1 in cited, "lines": out.get("page_lines", {}).get(k + 1, [])} for k, p in enumerate(found["pages"])]
        return {"answer": out["answer"], "sources": sources, "needs": [n["need"] for n in found["needs"]],
                "sections": [n.get("section") for n in found["needs"]], "off_topic": out.get("off_topic", []),
                "removed": out["dropped"], "structure": {k: kind.get(k) for k in ("id", "domain", "sub_category")},
                "model": llm.settings().get("model"), "provider": llm.settings()["name"], "calls": len(log),
                "seconds": round(time.perf_counter() - started)}
    finally:
        llm.CHOSEN.reset(token)
