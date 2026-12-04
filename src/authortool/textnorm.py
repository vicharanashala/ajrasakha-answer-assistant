from __future__ import annotations

import re

STOPWORDS = frozenset("""
a an the and or but if then than so of to in on at by for from with without into onto over under
is are was were be been being am do does did done doing have has had having can could should would
will shall may might must it its this that these those they them their there here i me my mine we us
our you your he she his her what which who whom whose when where why how whether also very just
please kindly tell give need want like get got any some such more most much many other another
about as up out off per via
""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*", re.IGNORECASE)


def tokens(text: str) -> list[str]:
    seen, out = set(), []
    for raw in _TOKEN.findall(text.casefold()):
        token = raw.strip("-/.")
        if not token or token in STOPWORDS:
            continue
        if len(token) < 2 and not token.isdigit():
            continue
        if token not in seen:
            seen.add(token)
            out.append(token)
    return out


def fts_match(terms: list[str]) -> str:
    quoted = ['"' + t.replace('"', "") + '"' for t in terms if t.strip()]
    return " OR ".join(quoted)
