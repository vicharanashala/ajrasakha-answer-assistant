from __future__ import annotations

import json
import re
from pathlib import Path

from . import config


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", re.sub(r"^[A-Z]?\d+\.\s*", "", str(s)).lower()).strip()


def _cell(v) -> str:
    return "" if v is None else str(v).strip()


def build(xlsx: Path) -> dict:
    from openpyxl import load_workbook
    wb = load_workbook(xlsx, read_only=True)

    structures, dom, cat = [], "", ""
    domains = list(wb["Domains"].iter_rows(values_only=True))
    model_at = next((i for i, c in enumerate(domains[0]) if "model answer" in _cell(c).lower()), None)
    frame_at = next((i for i, c in enumerate(domains[0]) if "framework" in _cell(c).lower()), 5)
    for r in domains[1:]:
        dom, cat = _cell(r[1]) or dom, _cell(r[2]) or cat
        sub = _cell(r[4])
        if not sub:
            continue
        outline = _cell(r[frame_at]) if model_at is not None else _cell(r[6]) or _cell(r[5])
        structures.append({"domain": dom, "category": cat, "sub_category": sub,
                           "sections": [{"section": re.sub(r"^\d+\.?\s*", "", line).strip()}
                                        for line in outline.splitlines() if line.strip()],
                           "rules": [], "detailed": False,
                           "model": _cell(r[model_at]) if model_at is not None else ""})

    for name in wb.sheetnames:
        if not name.startswith("AS"):
            continue
        rows = list(wb[name].iter_rows(values_only=True))
        head = next(i for i, r in enumerate(rows) if r and len(r) > 1 and _cell(r[1]) == "Sub-Category")
        rules = [_cell(r[1]) for r in rows[:head] if r and len(r) > 1 and _cell(r[0])[:1].isdigit() and _cell(r[1])]
        rules = [x for x in rules if not x.startswith("General writing rules")]
        current = None
        for r in rows[head + 1:]:
            r = list(r) + [None] * 8
            if _cell(r[1]):
                current = {"sub_category": _cell(r[1]), "sections": []}
                match = _match(structures, current["sub_category"], name)
                if match is None:
                    continue
                match.update(sections=current["sections"], rules=rules, detailed=True)
            if current is None or not _cell(r[4]):
                continue
            current["sections"].append({"section": _cell(r[4]), "subheading": _cell(r[5]),
                                        "write": _cell(r[6]), "rule": _cell(r[7])})
    for i, s in enumerate(structures, 1):
        s["id"] = i
    return {"source": Path(xlsx).name, "structures": structures}


def _match(structures, sub: str, sheet: str):
    key = _norm(sub)
    words = set(_norm(sheet.replace("AS", "")).split()) - {"mgmt", "management", "and", "var"}
    in_domain = lambda s: any(d.startswith(w) for w in words if len(w) >= 3 for d in _norm(s["domain"]).split())
    cands = [s for s in structures if _norm(s["sub_category"]) == key and in_domain(s)]
    return cands[0] if cands else None


def save(data: dict, path: Path | None = None) -> Path:
    path = Path(path or config.ANSWER_SOP)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load(path: Path | None = None) -> list[dict]:
    path = Path(path or config.ANSWER_SOP)
    return json.loads(path.read_text(encoding="utf-8"))["structures"] if path.is_file() else []


def save_models(data: dict, path: Path | None = None) -> Path:
    path = Path(path or config.MODEL_ANSWERS)
    models = {str(s["id"]): s.pop("model") for s in data["structures"] if "model" in s}
    path.write_text(json.dumps({k: v for k, v in models.items() if len(v.split()) > 100}, ensure_ascii=False,
                               indent=1), encoding="utf-8")
    return path


def model_answer(structure_id: int, path: Path | None = None) -> str:
    path = Path(path or config.MODEL_ANSWERS)
    return json.loads(path.read_text(encoding="utf-8")).get(str(structure_id), "") if path.is_file() else ""


def menu(structures: list[dict]) -> str:
    lines = []
    for s in structures:
        use = (s["sections"][0].get("rule") or "") if s.get("sections") else ""
        lines.append(f"ID {s['id']}: {s['domain']} > {s['sub_category']}" + (f"  (use when: {use})" if use else ""))
    return "\n".join(lines)


def render(s: dict) -> str:
    out = [f"Question type: {s['domain']} > {s['category']} > {s['sub_category']}"]
    if s["rules"]:
        out.append("Rules for this domain:")
        out += [f"- {r}" for r in s["rules"]]
    out.append("Sections, in this order:")
    for i, sec in enumerate(s["sections"], 1):
        line = f"{i}. {sec['section']}"
        if sec.get("subheading"):
            line += f" | heading: {sec['subheading']}"
        if sec.get("write"):
            line += f" | write: {sec['write']}"
        if sec.get("rule"):
            line += f" | rule: {sec['rule']}"
        out.append(line)
    return "\n".join(out)
