from __future__ import annotations

import json
import re

from .. import config

KINDS = ("pest", "disease", "weed")
PROBLEM = re.compile(r"(?i)\b((?:[a-z]+[ -]){0,2}(?:borer|bug|rot|wilt|rust|blight|smut|fly|flies|hopper|aphids?|mites?|termites?|"
                     r"scale|caterpillar|worm|mildew|spot|mosaic|scald|stripe|weevil|thrips|jassid|beetle|virus|nematode|"
                     r"blast|dwarfing|hispa|cutter|grasshoppers?|folder|whitefly|armyworm|bunt|blotch|canker|scab|gall|midge|moth|cutworm|"
                     r"mould|mold|streak|curl|dieback|anthracnose|leafhopper|mealybug|semilooper|looper)s?)\b")
BINOMIAL = re.compile(r"\(\s*([A-Z][a-z]{3,})\s+([a-z]{3,})")
FILLER = {"of", "in", "on", "the", "and", "a", "an", "its", "disease", "diseases", "pest", "pests", "crop", "crops",
          "management", "control", "attack", "infestation", "insect", "insects", "fungal", "problem"}
ALIASES = {"paddy": ["rice"], "rice": ["paddy"], "maize": ["corn"], "corn": ["maize"], "mustard": ["raya", "rapeseed"],
           "gram": ["chickpea"], "bajra": ["pearl", "millet"], "moong": ["green"], "mash": ["black"]}


def known() -> list[str]:
    entries = json.loads(config.LOCAL_NAMES.read_text(encoding="utf-8")) if config.LOCAL_NAMES.is_file() else []
    names = {re.sub(r"\s*\(.*?\)", "", e["standard_name"]).strip().lower() for e in entries if e.get("type") in KINDS}
    return sorted((n for n in names if len(n) > 3), key=len, reverse=True)


KNOWN = known()


def crop_words(crop: str) -> set[str]:
    words = set(re.findall(r"[a-z]+", crop.lower()))
    return words | {a for w in words for a in ALIASES.get(w, [])}


def tokens(name: str, crop: set[str]) -> tuple[str, ...]:
    plain = re.sub(r"\(.*?\)|\(.*$", " ", name.lower())
    return tuple(w for w in re.findall(r"[a-z]+", plain) if w not in FILLER and w not in crop)


def binomial(name: str) -> tuple[str, ...]:
    m = BINOMIAL.search(name)
    return (m.group(1).lower(), m.group(2).lower()) if m else ()


def inside(small: tuple[str, ...], big: tuple[str, ...]) -> bool:
    n = len(small)
    return n > 0 and any(big[i:i + n] == small for i in range(len(big) - n + 1))


class Subject:

    def __init__(self, names, crop: str = ""):
        self.crop = crop_words(crop)
        parts = [p.strip() for s in names or [] for p in re.split(r"[;,/]", s) if p.strip()]
        self.cores = {tokens(p, self.crop) for p in parts} - {()}

    def empty(self) -> bool:
        return not self.cores

    def same(self, name: str) -> bool:
        core = tokens(name, self.crop)
        if binomial(name) and binomial(name) in self.cores:
            return True
        return any(inside(c, core) or inside(core, c) for c in self.cores if core)

    def mentioned(self, line: str) -> bool:
        words = tuple(re.findall(r"[a-z]+", line.lower()))
        return any(inside(c, words) for c in self.cores)


def problems(text: str) -> list[str]:
    low = text.lower()
    return [n for n in KNOWN if re.search(rf"\b{re.escape(n)}\b", low)] + [m.group(1) for m in PROBLEM.finditer(text)]


def names_problem(heading: str) -> bool:
    return bool(heading) and (bool(BINOMIAL.search(heading)) or bool(problems(heading)))


def off_topic(line: str, heading: str, subject: Subject) -> bool:
    if subject.empty():
        return False
    if names_problem(heading) and not subject.same(heading):
        return True
    named = problems(line)
    return bool(named) and not subject.mentioned(line) and not any(subject.same(n) for n in named)

