"""Paths and settings. Everything is local; nothing here points at an upstream database."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.getenv("AUTHORTOOL_DATA", ROOT / "data"))
FILES = DATA / "files"
DB_PATH = Path(os.getenv("AUTHORTOOL_DB", DATA / "authortool.sqlite3"))

LOCAL_NAMES = Path(os.getenv("AUTHORTOOL_LOCAL_NAMES", DATA / "local_names.json"))   # crop-master local names
ANSWER_SOP = Path(os.getenv("AUTHORTOOL_ANSWER_SOP", DATA / "answer_sop.json"))   # answer structures (SOP workbook)

# Saved read-only snapshot of the PoP catalog (written by the prototype's pop_source.py inventory).
SNAPSHOT = Path(os.getenv("AUTHORTOOL_CATALOG_SNAPSHOT",
                          ROOT.parent / "poc" / "local_data" / "pop_inventory.json"))

POP_BASE_URL = os.getenv("AUTHORTOOL_POP_BASE_URL", "")  # HTTPS origin of the PoP dashboard API
POP_SERVICE_KEY = os.getenv("AUTHORTOOL_POP_SERVICE_KEY", "")  # never logged or stored
