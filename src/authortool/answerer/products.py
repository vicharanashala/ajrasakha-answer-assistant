from __future__ import annotations

import re

FORM = r"(?:SC|EC|WG|WP|SE|EW|SL|GR|CS|OD|ZC|DS|FS|WDG|WS|SG|DF|ME|SP|G|D)"
DOSE = r"(\d+(?:\.\d+)?\s?(?:mL|ml|ML|g|gm|kg|Kg|litres?|liters?|l|L)\b)"
CODE = re.compile(rf"\b(\d+(?:\.\d+)?\s?%?\s?{FORM})\b")
SPLIT = re.compile(r"\bor\b|;|\band then\b")
NOT_ACTIVE = {"acre", "hectare", "water", "litres", "plus", "with"}


def actives(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]{5,}", text.lower()) if w not in NOT_ACTIVE]


def records(line: str, ref: int) -> list[dict]:
    out = []
    for chunk in SPLIT.split(line):
        code = CODE.search(chunk)
        inner = " ".join(re.findall(r"\(([^()]{3,120})\)", chunk))
        names = actives(inner)
        if not code and not names:
            continue
        dose = re.search(DOSE, chunk)
        start = dose.end() if dose else 0
        stop = min([x for x in (code.start() if code else None, chunk.find("(", start) if "(" in chunk[start:] else None) if x is not None] or [len(chunk)])
        brand = re.sub(r"(?i)^.*\b(?:spray|apply|use|with|of|give)\b", "", chunk[start:stop]).strip(" /-,.:")
        out.append({"ref": ref, "dose": dose.group(1).replace(" ", "") if dose else "", "brand": brand,
                    "formulation": code.group(1).replace(" ", "") if code else "", "actives": names, "text": chunk.strip()})
    return out


def covered(record: dict, answer: str) -> bool:
    low = answer.lower()
    if record["actives"]:
        return all(a in low for a in record["actives"])
    return record["brand"].lower() in low
