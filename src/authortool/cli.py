from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import catalog, config, retrieve, store
from .parse import parse_pdf


def _ask(args) -> None:
    from . import agent
    with store.session() as db:
        retriever, mode, note = retrieve.best_available(db)
        if note:
            print(note, file=sys.stderr)
        result = agent.research(db, retriever, args.question, args.state, args.crop, args.topic)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return
    label = {"found": "ANSWERED IN THE BOOKS", "related_only": "NOT ANSWERED DIRECTLY - related pages only",
             "not_in_books": "NOT IN THE BOOKS"}.get(result["status"], result["status"])
    print(f"{label}\n{result['reason']}\n")
    for c in result["citations"]:
        flags = [] if c["quote_on_page"] else ["quote not found word-for-word on the page"]
        print(f"- [{c['match']}] {c['title']}, PDF page {c['page']}" + (f"  ({'; '.join(flags)})" if flags else ""))
        print(f"    \"{c['quote']}\"")
    print(f"\n{result['steps']} tool calls, {result['seconds']} s, model {result['model']}")


def _eligibility(args) -> None:
    print(json.dumps(catalog.report(catalog.load_snapshot(args.snapshot)), indent=2))


def _parse_report(args) -> None:
    parsed = parse_pdf(Path(args.pdf))
    kinds: dict[str, int] = {}
    for p in parsed.passages:
        kinds[p.kind] = kinds.get(p.kind, 0) + 1
    quality: dict[str, int] = {}
    for p in parsed.pages:
        quality[p.quality] = quality.get(p.quality, 0) + 1
    print(json.dumps({"pages": len(parsed.pages), "page_quality": quality, "passages": kinds,
                      "boilerplate_blocks_removed": parsed.boilerplate_blocks, "notes": parsed.notes}, indent=2))


def _ingest(args) -> None:
    pdf = Path(args.pdf)
    entry = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    record, placements = entry["document"], entry["placements"]
    failed = catalog.failures(record, catalog.STRICT)
    minimal = catalog.failures(record, catalog.PROVISIONAL)
    status = "staged" if minimal else "provisional"
    parsed = parse_pdf(pdf)
    with store.session() as db:
        doc_id = store.ingest(db, pdf=pdf, parsed=parsed, record=record, placements=placements,
                              status=status, gate_failures=failed)
    print(json.dumps({"edition": doc_id, "status": status, "fails_strict_gates": failed,
                      "passages": len(parsed.passages)}, indent=2))


def _approve(args) -> None:
    with store.session() as db:
        store.approve(db, args.doc, args.curator, args.work or "")
    print("approved", args.doc)


def _search(args) -> None:
    statuses = ("approved", "provisional") if args.include_provisional else ("approved",)
    with store.session() as db:
        retriever, mode, note = retrieve.best_available(db, args.mode)
        result = retriever.search(args.query, args.state, args.crop or "", include_central=args.central,
                                  statuses=statuses, limit=args.limit, mode=mode)
        if note:
            result["fallback_note"] = note
    print(json.dumps(result, indent=2, ensure_ascii=False))


def _index_vectors(args) -> None:
    from .models import Encoder
    with store.session() as db:
        added = retrieve.index_vectors(db, Encoder(), progress=lambda done, total: print(
            f"\r{done}/{total} passages embedded", end="", file=sys.stderr))
    print(json.dumps({"embedded": added}))


def _build_library(args) -> None:
    from . import library
    with store.session() as db:
        print(json.dumps(library.build(db, Path(args.registry), Path(args.snapshot), workers=args.workers,
                                       limit=args.limit, log=lambda m: print(m, flush=True), unscoped="labels" if args.labels else args.all)))


def _build_translated(args) -> None:
    from . import library
    with store.session() as db:
        print(json.dumps(library.build_translated(db, Path(args.snapshot), workers=args.workers,
                                                  log=lambda m: print(m, flush=True))))


def _build_reviewed(args) -> None:
    from . import library
    with store.session() as db:
        print(json.dumps(library.build_reviewed(db, Path(args.snapshot), workers=args.workers,
                                                log=lambda m: print(m, flush=True))))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="authortool")
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("ask", help="Research agent: find the page of the books that answers a question")
    q.add_argument("question")
    q.add_argument("--state", required=True)
    q.add_argument("--crop", default="")
    q.add_argument("--topic", default="", help="the question's topic area, e.g. Insect-Pest Mgmt")
    q.add_argument("--json", action="store_true", help="full result including the tool trace")
    q.set_defaults(fn=_ask)
    s = sub.add_parser("search", help="Plain passage search (keyword + meaning), with the fallback ladder")
    s.add_argument("query")
    s.add_argument("--state", required=True)
    s.add_argument("--crop", default="")
    s.add_argument("--central", action="store_true")
    s.add_argument("--include-provisional", action="store_true")
    s.add_argument("--limit", type=int, default=10)
    s.add_argument("--mode", choices=retrieve.MODES, default="hybrid")
    s.set_defaults(fn=_search)
    e = sub.add_parser("eligibility", help="Gate funnel over the saved PoP catalog snapshot")
    e.add_argument("--snapshot", type=Path, default=config.SNAPSHOT)
    e.set_defaults(fn=_eligibility)
    r = sub.add_parser("parse-report", help="Parse a real PDF and summarise extraction quality")
    r.add_argument("--pdf", required=True)
    r.set_defaults(fn=_parse_report)
    i = sub.add_parser("ingest", help="Parse and store one real PDF with its catalog.json (local only)")
    i.add_argument("--pdf", required=True)
    i.add_argument("--catalog", required=True, help="catalog.json with {document, placements}")
    i.set_defaults(fn=_ingest)
    a = sub.add_parser("approve", help="Record a curator's approval of an edition")
    a.add_argument("--doc", required=True)
    a.add_argument("--curator", required=True)
    a.add_argument("--work", default="")
    a.set_defaults(fn=_approve)
    bl = sub.add_parser("build-library", help="Fetch every English PoP PDF in the registry + central ones, store them")
    bl.add_argument("--registry", required=True, help="POP Registery.xlsx")
    bl.add_argument("--snapshot", default=str(config.SNAPSHOT))
    bl.add_argument("--workers", type=int, default=4)
    bl.add_argument("--limit", type=int)
    bl.add_argument("--all", action="store_true", help="Also fetch English documents with no state or central scope")
    bl.add_argument("--labels", action="store_true", help="Also fetch documents labelled non-English and keep those whose text is English")
    bl.set_defaults(fn=_build_library)
    bt = sub.add_parser("build-translated", help="Fetch PoP documents with an English translation and store the translation")
    bt.add_argument("--snapshot", default=str(config.SNAPSHOT))
    bt.add_argument("--workers", type=int, default=4)
    bt.set_defaults(fn=_build_translated)
    br = sub.add_parser("build-reviewed", help="Fetch the expert-reviewed English translations and store them")
    br.add_argument("--snapshot", default=str(config.SNAPSHOT))
    br.add_argument("--workers", type=int, default=4)
    br.set_defaults(fn=_build_reviewed)
    iv = sub.add_parser("index-vectors", help="Embed passages that have no vector yet (local model)")
    iv.set_defaults(fn=_index_vectors)
    args = ap.parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
