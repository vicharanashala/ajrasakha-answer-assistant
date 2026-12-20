from __future__ import annotations

import json
import re
import time

from .. import answer_sop, config
from . import llm, phi, trace
from .topic import Subject, crop_words
from .find import find, read_json, resolve_crop, supplements
from .library import Library
from .write import write

KIND = """Classify a farmer's question into the one answer structure that fits it best. Translate local names first \
(peeli kungi = yellow rust, gobh di sundi = stem borer). If the farmer names a disease or pest and asks how to control it, \
use the control structure. Identify the crop explicitly named in the question and the precise target pest, disease or topic.
Include its exact English name first, then unambiguous synonyms. Never broaden to a pest group.
Use [] for a general question. Return only JSON: {"id": number, "crop":"", "subject":["common name"]}"""


def structure(question: str, crop: str, log=None) -> dict:
    options = answer_sop.load()
    menu = "\n".join(f"{s['id']}: {s['domain']} > {s.get('category', '')} > {s['sub_category']}" for s in options)
    got = read_json(llm.ask(KIND, f"Question: {question}\nCrop: {crop}\n\nStructures:\n{menu}", 6000, "low", log=log))
    chosen = next((s for s in options if str(s["id"]) == str(got.get("id"))), None)
    if not chosen:
        raise ValueError("Cannot identify an SOP structure. Check the question and crop.")
    subject = got.get("subject")
    return dict(chosen, subject=[s for s in subject if isinstance(s, str) and s.strip()][:4]
                if isinstance(subject, list) else [], named_crop=str(got.get("crop") or ""))


def example(s: dict) -> str:
    models = json.loads(config.MODEL_ANSWERS.read_text(encoding="utf-8")) if config.MODEL_ANSWERS.is_file() else {}
    near = [x for x in answer_sop.load() if str(x["id"]) in models and x.get("domain") == s.get("domain")]
    near.sort(key=lambda x: (x["id"] != s.get("id"), x.get("category") != s.get("category"), x["id"]))
    return models[str(near[0]["id"])] if near else ""


def answer(db, question: str, crop: str, state: str = "Punjab", provider: str | None = None) -> dict:
    token = llm.CHOSEN.set(provider)
    record, end = trace.start(question=question, crop=crop, state=state or "Punjab")
    try:
        chosen = llm.settings()
        trace.put("provider", chosen["name"])
        trace.put("model", chosen["model"])
        log, started = [], time.perf_counter()
        lib = Library(db, state or "Punjab")
        trace.progress("Selecting the SOP and identifying the crop")
        kind = structure(question, crop, log)
        crop = resolve_crop(lib, crop, question, kind["named_crop"])
        trace.put("resolved_crop", crop)
        trace.put("subject", kind["subject"])
        trace.put("catalog_titles", len(lib.books))
        trace.put("sop_sha256", json.loads(config.ANSWER_SOP.read_text(encoding="utf8")).get("sha256"))
        trace.put("structure", {k: kind.get(k) for k in ("id", "domain", "category", "sub_category")})
        trace.put("sop_sections", [x.get("section") for x in kind.get("sections", [])])
        trace.stage("structure chosen")
        trace.progress("Reading the crop chapter")
        found = find(lib, question, crop, kind.get("sections", []), log=log, subject=kind["subject"])
        trace.put("pages_sent", [dict(trace.page(db, p["document_id"], p["page"]), n=k + 1, why=p.get("why"), tier=p["tier"])
                                 for k, p in enumerate(found["pages"])])
        trace.stage("pages found")
        texts = [lib.text(p["document_id"], p["page"]) for p in found["pages"]]
        path = db.execute("PRAGMA database_list").fetchone()[2]
        about = Subject(found.get("subject", []), crop)
        pest = {w for c in about.cores for w in c if len(w) > 3}

        domain = kind["domain"].lower()
        group = ("Insecticides" if "insect" in domain or "pest" in domain else
                 "Fungicides" if "disease" in domain else "Herbicides" if "weed" in domain else "")
        pattern = "Major Uses of Pesticides - " + group + " %"
        refs = [(d, b) for d, b in lib.books.items() if group and b["title"].lower().startswith(pattern[:-1].lower())]
        revision = "|".join(sorted(d + str(b["sha256"]) for d, b in refs))

        def waiting(names, formulation):
            if not refs or not pest or not path:
                return []
            hits = phi.lookup(path, names, crop_words(crop), pest, formulation, pattern, revision)
            return [h for h in hits if h["same_formulation"] and
                    any(all(re.search(r"\b" + re.escape(w) + r"s?\b", h["pests"]) for w in core)
                        for core in about.cores)]

        def expand(gaps):
            if not found["pages"] or found["pages"][0]["why"] != "crop chapter":
                return []
            return [(p, lib.text(p["document_id"], p["page"])) for p in
                    supplements(lib, question, crop, kind["subject"], gaps, set(found["chapters"]))]

        def registry():
            if not (refs and path and pest):
                return phi.CROP_NAMES
            for doc, b in refs:
                trace.add("searches", {"only_document": doc, "title": b["title"], "purpose": "regulatory index",
                                       "tier": b["tier"], "pages_read": b["page_count"]})
            return set(phi.active_words(path, pattern, revision)) | phi.CROP_NAMES

        trace.progress("Selecting cited lines for the SOP")
        out = write(question, crop, lib.state, found["needs"], found["pages"], texts, log=log, example=example(kind),
                    subject=found.get("subject", []), sop=kind, waiting=waiting,
                    names=registry, expand=expand)
        found["pages"] = out.get("pages", found["pages"])
        trace.put("pages_sent", [dict(trace.page(db, p["document_id"], p["page"]), n=k + 1, why=p.get("why"), tier=p["tier"])
                                 for k, p in enumerate(found["pages"])])
        docs = {r["only_document"]: r["title"] for r in record.get("searches", [])}
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", out["answer"])})
        sources = [{"n": k + 1, "document_id": p["document_id"], "page": p["page"], "title": p["title"], "tier": p["tier"], "printed": p.get("printed"),
                    "cited": k + 1 in cited, "anchors": out.get("anchors", {}).get(k + 1, []), "lines": out.get("page_lines", {}).get(k + 1, [])} for k, p in enumerate(found["pages"])]
        trace.put("final_answer", out["answer"])
        trace.put("cited_pages", cited)
        trace.put("ai_calls", log)
        trace.stage("checked")
        result = {"documents": docs, "gaps": out.get("gaps", []), "evidence": out.get("coverage", []),
                  "crop": crop, "stages": record["stages"], "answer": out["answer"], "sources": sources, "needs": [n["need"] for n in found["needs"]],
                  "sections": [n.get("section") for n in found["needs"]], "off_topic": out.get("off_topic", []),
                  "removed": out["dropped"], "structure": {k: kind.get(k) for k in ("id", "domain", "sub_category")},
                  "model": llm.settings().get("model"), "provider": llm.settings()["name"], "calls": len(log),
                  "seconds": round(time.perf_counter() - started)}
    except Exception as err:
        trace.put("ai_calls", locals().get("log", []))
        trace.put("error", f"{type(err).__name__}: {err}")
        trace.save(record, end)
        raise
    else:
        result["trace"] = trace.save(record, end)
        result["gaps"].extend(record.get("storage_warnings", []))
        if not result["trace"]:
            result["gaps"].append("Run log unavailable. Save a copy of the answer before leaving this page.")
        return result
    finally:
        llm.CHOSEN.reset(token)
