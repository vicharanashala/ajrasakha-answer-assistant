from __future__ import annotations

import json
import re
from pathlib import Path

from . import config


def _norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", str(text or "").casefold()))


def build(paths: list[Path]) -> list[dict]:
    from openpyxl import load_workbook
    out, seen = [], set()
    for path in paths:
        wb = load_workbook(path, read_only=True)
        types = {r[1]: r[2] for r in list(wb["Crop Master"].iter_rows(values_only=True))[1:] if r and r[1]}
        for row in list(wb["Crop Aliases"].iter_rows(values_only=True))[1:]:
            if not row or not row[1] or not row[2]:
                continue
            a = json.loads(row[2])
            entry = {"standard_name": row[1], "type": types.get(row[1], ""),
                     "local_name": a.get("english_representation") or "",
                     "native_script": a.get("native_representation") or "",
                     "language": a.get("language") or "", "region": a.get("region") or "",
                     "source": a.get("source_link") or ""}
            key = (entry["standard_name"], entry["local_name"], entry["native_script"], entry["region"])
            if key not in seen and (entry["local_name"] or entry["native_script"]):
                seen.add(key)
                out.append(entry)
    return out


def load(path: Path | None = None) -> list[dict]:
    path = Path(path or config.LOCAL_NAMES)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def lookup(term: str, entries: list[dict], limit: int = 12) -> list[dict]:
    q = _norm(term)
    if not q:
        return []
    scored = []
    for e in entries:
        forms = [_norm(x) for x in re.split(r"[,/;]", e["local_name"]) + [e["native_script"], e["standard_name"]] if x]
        best = 0
        for f in forms:
            if f == q:
                best = max(best, 3)
            elif re.search(rf"\b{re.escape(q)}\b", f) or (len(f) > 3 and re.search(rf"\b{re.escape(f)}\b", q)):
                best = max(best, 2 if len(q.split()) > 1 or len(f.split()) == 1 else 1)
            elif len(q) >= 4 and re.search(rf"\b{re.escape(q)}", f):
                best = max(best, 1)
        if best:
            scored.append((best, e))
    scored.sort(key=lambda x: -x[0])
    return [e for _, e in scored[:limit]]


def local_for(standard: str, entries: list[dict], state: str = "Punjab") -> str:
    want = _norm(standard).rstrip("s")
    for e in entries:
        if want and _norm(e["standard_name"]).rstrip("s") == want and state.lower() in e["region"].lower() \
                and e["local_name"]:
            return re.split(r"[,/;]", e["local_name"])[0].strip()
    return ""


_JOINING = re.compile(r"\b(?:di|da|de|ki|ka|ke|wali|wala|wale)\b")


def _bare(text: str) -> str:
    return " ".join(_JOINING.sub(" ", text).split())


def matches(question: str, entries: list[dict]) -> dict[str, list[tuple[str, str]]]:
    said, bare = f" {_norm(question)} ", f" {_bare(_norm(question))} "
    found: dict[str, list[tuple[str, str]]] = {}
    for e in entries:
        if e["type"] in ("", "crop"):
            continue
        for form in re.split(r"[,/;()]", e["local_name"]) + [e["native_script"]]:
            name = _bare(_norm(form))
            if len(name) < 4 or f" {name} " not in bare:
                continue
            if " " not in name and re.search(rf" (?:d[iae]|k[iae]|wal[iae]) {re.escape(name)} ", said):
                continue
            meaning = (e["standard_name"], e["type"])
            if meaning not in found.setdefault(name, []):
                found[name].append(meaning)
    return {n: m for n, m in found.items() if not any(n != o and f" {n} " in f" {o} " for o in found)}


def mentioned(question: str, entries: list[dict]) -> list[str]:
    return [f"{n} = " + " or ".join(f"{name} ({kind})" for name, kind in m[:4])
            for n, m in matches(question, entries).items()]
