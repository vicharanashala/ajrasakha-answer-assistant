from __future__ import annotations

import csv
import io
import json
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

from . import config

CHOICES = ("current", "simple", "same", "neither")
COLUMNS = ("time", "name", "choice", "note", "question", "state", "crop", "structure", "current", "simple", "sources")
_LOCK = threading.Lock()


def _path(path: Path | None) -> Path:
    return Path(path or config.DATA / "votes.jsonl")


def save(vote: dict, path: Path | None = None) -> None:
    line = json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **vote}, ensure_ascii=False)
    with _LOCK, _path(path).open("a", encoding="utf-8") as out:
        out.write(line + "\n")


def load(path: Path | None = None) -> list[dict]:
    path = _path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def counts(rows: list[dict]) -> dict:
    found = Counter(r["choice"] for r in rows)
    return {"total": len(rows), **{c: found[c] for c in CHOICES}}


def _cell(value) -> str:
    text = "\n".join(value) if isinstance(value, list) else str(value or "")
    return "'" + text if text[:1] in ("=", "+", "-", "@") else text


def to_csv(rows: list[dict]) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(COLUMNS)
    for r in rows:
        writer.writerow([_cell(r.get(c)) for c in COLUMNS])
    return "﻿" + out.getvalue()
