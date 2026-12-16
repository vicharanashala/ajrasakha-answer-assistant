import re

from . import agent

SYSTEM = """You are an agricultural expert writing an answer for a farmer in Punjab. You write from checked facts \
taken from the state's books. Your answer must read like the expert example you are given: connected, specific \
sentences that a farmer can act on.

Output format, plain text only:
## Introduction
<text>
## <heading exactly as given>
<text>
...
## Conclusion
<text>

How to write:
- Introduction, 2-4 sentences. Start with the crop problem or practice itself: what it is, what it does to the \
crop and when, then how it is managed, in order. If the farmer used a local name, give it with the English name. \
For a direct question (a dose, a date, a variety) give the answer in the first sentence.
- Never write about the answer, the facts or the books: no "this answer explains", "the listed", "the stated", \
"the given", "Table 2", "recommended doses are provided".
- Write the whole answer in paragraphs of connected sentences, like the expert example reads: no bullets, no numbered \
points, no list of separate lines, under any heading, even when the format rules ask for points. One paragraph holds \
2-5 sentences about one thing, and each sentence leads to the next: what to do, when, how much, then why or what to avoid.
- Do not string commands one after another ("Do not ... Do not ... Use ..."). Join related rules in one sentence, for \
example the water volumes for all sprayers, separated by commas, or the month limit with the repeat after rain.
- Under chemical control: first a sentence on when to spray, then the product markers, then one paragraph on water \
volume, rotation, repeat and "do not" rules.
- Follow the order a farmer works in: first what to look for, then what to do, how much, when, how often.
- When facts under a heading are about different pests, varieties, soils or crop stages, name the one each \
sentence is about. Never mix them.
- Join facts of one kind in one sentence: names and values separated by commas. Give alternatives as "either ... or".
- Say each thing once in the whole answer. Do not repeat under one heading what another heading already said.
- Leave out a fact that gives this farmer nothing to do, measure, avoid or recognise. Never leave out a threshold, \
a dose, a timing limit, a "do not" or a repeat interval that is for the asked crop and problem.
- Use simple words. Correct the book's spelling mistakes, but copy numbers, units, variety names and product names \
exactly.
- A marker such as [[S1]] stands for a finished sentence with checked products and doses that will be put in \
later. Put each marker on its own line under the heading it is given for, exactly once, where it belongs. Write \
only the marker: no lead-in line before it, and never name its products or doses yourself.
- The format rules show what to include, not how to phrase it. Write natural sentences, never "X ETL in Y: 5 per cent".
- When a fact is for a special crop type ("crop: basmati rice", "crop: direct seeded rice", "crop: desi cotton"), \
say so in the sentence. Put the main crop first and the special types after it.
- If the heading about when to act has no threshold number among its facts, say what to watch for and do not \
invent a number.
- When the facts for control are seed treatments, the time to act is before sowing: say so in the introduction, the \
control section and the conclusion, and never write "when the first symptom appears" for them. Symptoms then only \
show which field not to take seed from, if a fact says so.
- Do not add any fact, number, product, place, pest, natural enemy or advice that is not in the facts. The example \
is for style only: never take content from it.
- End every sentence under a heading with the source numbers of the facts it uses, like [2] or [1][3]. Do the same \
in the introduction. No source numbers in the conclusion.
- Conclusion, 2-4 sentences: the real steps in order, with the threshold or main figure and the main control. No \
new facts and nothing about the answer itself.
- Leave out a heading that has no facts and no READY line. Do not write a safety section."""

FORM = re.compile(r"\d[\d.]*\s*%?\s*(?:EC|SC|SL|SP|SG|SE|WP|WG|WDG|WS|WSC|GR|G|FS|DS|CS|EW|ME|OD|ZC|DF|AS|SS|ES|LS|"
                  r"DC|DP|CG|RB|UL|OS|AF|FF|TC|TB|GEL)\b")
PRODUCT_KINDS = ("spray", "soil_application", "seed_treatment", "biological", "weed_control",
                 "herbicide")
ORGANIC = re.compile(r"(?i)\bneem\b|azadirachtin|buttermilk|brahmastra|cow urine|" + agent._BIOLOGICAL.pattern[4:])
_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![A-Za-z]*\d)(?=$|[^\w]|[A-Za-z%°])")
_CITE = re.compile(r"\[(\d+)\]")
_MARKER = re.compile(r"\[\[S(\d+)\]\]")
SENTENCE = re.compile(r"(?<=[.!?\]}])(?<!T\.)(?<!sp\.)(?<!f\.)\s+(?=[A-Z])")
META = re.compile(r"(?i)\b(this answer|(?:instructions?|described|given|listed) below|source.recommended|specified chemical|the answer|these facts|the facts|the listed|the stated|(?:the|a) specified|listed (?:above|below)|"
                  r"(?:in|see) table|table \d|the following sections?|this section|the books? (?:used|pages?))\b")
FILLER = re.compile(r"(?i)\b(?:spray|apply|use|treat|select|choose)\b[^.]*?\b(?:any one of|the following|"
                    r"(?:the|an?|any) (?:recommended|suitable|appropriate)(?: [a-z]+){0,2} "
                    r"(?:product|insecticide|fungicide|herbicide|chemical|treatment|pyrethroid|carbamate|organophosphate)s?)\b")
PRACTICE = re.compile(r"(?i)\b(mulch|intercrop|solari[sz]|fumigat|pheromone|light trap|sticky trap|rogu|delint|trichoderma|"
                      r"pseudomonas|beauveria|gypsum|compost|vermicompost|biochar|hydrogel|neem|deep plough|summer plough|"
                      r"crop rotation|resistant variet|tolerant variet|certified seed|drip|sprinkler|natural enem|"
                      r"ladybird|chrysop|trichogramma|hand.?pick|seed treatment|hot water|earthing|stubble|drainage|"
                      r"zinc|boron|sulphur|potash|bio.?fertili[sz]er)\w*")
BLANK = re.compile(r"\[(?!\d+\]|\[|S\d+\])[^\]\n]{3,}\]|\{fill")
LABEL = re.compile(r"(?i)\bETL\b[^.:]{0,60}:\s*\S")
CLASS_NAME = re.compile(r"^\s*(?:\(?[A-Za-z0-9]{1,3}[.)])\s*(.+)$")
CHEMICAL_CLASS = re.compile(r"(?i)pyrethroid|phosph|carbamate|spinosyn|naturalyte|avermectin|evermectin|oxadiazine|"
                            r"growth regulator|neonicotin|diamide|triazole|strobilurin")


def _plain(text: str) -> str:
    return re.sub(r"[^a-z0-9.+%]+", " ", (text or "").lower()).strip()


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", (text or "").lower())} - {
        "the", "and", "for", "with", "per", "from", "acre", "apply", "use", "spray", "crop", "are", "when", "any",
        "one", "should", "this", "that", "not", "after", "before"}


def _numbers(text: str) -> set[str]:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text or "")
    return {f"{float(x):g}" for x in _NUM.findall(text)}


def variant(f: dict, asked: str) -> str:
    extra = _words(f["crop"]) - _words(asked) - {"crop", "type", "all", "recommended", "variety", "varietie"}
    return f["crop"] if extra else ""


def is_product(f: dict) -> bool:
    if f["kind"] not in PRODUCT_KINDS or not f["product"] or not _NUM.search(f["dose"]):
        return False
    if not (FORM.search(f["product"] + " " + f["ingredient"]) or re.search(r"\d\s*%", f["ingredient"]) or (f["ingredient"] and ORGANIC.search(f["ingredient"])
                                                                  and "buttermilk" not in f["text"].lower())):
        return False
    told = _numbers(" ".join(f[k] for k in ("product", "ingredient", "dose", "basis", "water", "timing",
                                            "condition", "applies_to", "topic")))
    return not _numbers(f["text"]) - told


def product_name(f: dict) -> str:
    ingredient = re.sub(r"\s*\*", "", f["ingredient"]).strip()
    forms = list(dict.fromkeys(re.sub(r"\s*([A-Z]+)$", r" \1", re.sub(r"\s+", " ", x).strip())
                               for x in FORM.findall(f["product"])))
    if not ingredient or (ingredient.lower() in f["product"].lower() and "/" not in f["product"]):
        return re.sub(r"\s*\*|^#\s*", "", f["product"]).strip()
    if not forms:
        return ingredient if FORM.search(ingredient) else f"{ingredient} ({f['product']})"
    if "+" not in ingredient:
        ingredient = re.sub(r"\s*\d[\d.]*\s*%.*$", "", ingredient)
    if re.match(r"[A-Z][a-z]", ingredient):
        ingredient = ingredient[0].lower() + ingredient[1:]
    return f"{ingredient} {'/'.join(forms)}"


def chemical_class(f: dict) -> str:
    m = CLASS_NAME.match(f.get("group", ""))
    name = (m.group(1) if m else f.get("group", "")).strip()
    if not CHEMICAL_CLASS.search(name):
        return ""
    name = re.sub(r"(?i)organophosphatic\b", "organophosphate", name).lower()
    name = name.split(" or ")[0]
    return re.sub(r"(?<!s)s$", "", name)


def _unique(parts: list[str]) -> list[str]:
    out: list[str] = []
    for p in (x.strip(" .,;") for x in parts):
        words = _words(p) | _numbers(p)
        if not words or any(words and len(words & (_words(o) | _numbers(o))) / len(words) >= 0.7 for o in out):
            continue
        out.append(p)
    return out


def _lower(text: str) -> str:
    return text if re.match(r"[A-Z]{2}|[A-Z]\w*\s+\d|[A-Z][a-z]+\s+[A-Z]", text) else text[:1].lower() + text[1:]


def _water(text: str) -> str:
    text = re.sub(r"(?i)\s*\bper acre\b", "", text).strip()
    if text and "water" not in text.lower():
        text = re.sub(r"(?i)\b(litres?|liters?|l)\b", r"\1 of water", text, count=1)
    return text


def ready_sentences(facts: list[dict], number: dict, phi, asked: str = "", doubt=lambda f: "") -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for f in facts:
        if is_product(f):
            key = (f["document_id"], f["page"], f["kind"] if f["kind"] == "seed_treatment" else "",
                   bool(ORGANIC.search(f["product"] + " " + f["ingredient"])), _plain(variant(f, asked)),
                   *(_plain(f[k]) for k in ("topic", "applies_to", "timing", "condition", "water", "basis")))
            groups.setdefault(key, []).append(f)
    topics = {_plain(g[0]["topic"]) for g in groups.values() if g[0]["topic"]}
    out = []
    for group in groups.values():
        f = group[0]
        n = number[f"{f['document_id']}:{f['page']}"]
        classes = [chemical_class(x) for x in group]
        same = classes[0] if len(set(classes)) == 1 else ""
        items, seen = [], set()
        for x in group:
            dose = re.sub(r"(\d)\s*(ml|mL|g|kg|litres?)\b", r"\1 \2", x["dose"].strip())
            text = f"{product_name(x)} @ {dose}"
            if _plain(text) in seen:
                continue
            seen.add(_plain(text))
            wait = phi(x)
            items.append(text + (f" (PHI {wait[0]} days [{wait[1]}])" if wait else "") + doubt(x))
        seed = f["kind"] == "seed_treatment"
        verb = "treat the seed with" if seed else "spray" if f["kind"] in ("spray", "weed_control", "herbicide") else "apply"
        many = len(items) > 1
        what = (f" any one of these {same}s" if same else " any one of these") if many else ""
        basis = f["basis"].strip() if not re.search(r"/|\bper\b", f["dose"]) else ""
        about = [f["topic"]] if f["topic"] and (len(topics) > 1 and _words(f["topic"]) - _words(asked)) else []
        place = f["applies_to"] if re.search(r"(?i)^(?:depending|when|while|if|after|before|at|during|as|on|in|only) |^(?:fields?|areas?|standing water|[a-z ]*soils?)\b",
                                             f["applies_to"]) else ""
        scope = _unique(([variant(f, asked)] if variant(f, asked) else []) + about
                        + ([f["applies_to"]] if not place and not re.search(r"(?i)organic", f["applies_to"]) else []))
        scope = [x for x in (re.sub(r",\s*(\w+)$", lambda m: "" if _words(m.group(1)) <= _words(asked) else m.group(0), s)
                             for s in scope) if x and not (_words(x) and _words(x) <= _words(asked))]
        head = ("Under organic farming, " if re.search(r"(?i)organic", f["applies_to"]) else "") + (
            f"For {', '.join(_lower(s) for s in scope)}, " if scope else "")
        if place and not re.match(r"(?i)(?:depending|when|while|if|after|before|at|during|as|on|in|only) ", place):
            place = "in " + place
        tail = _unique([place, f["timing"], f["condition"]])
        tail = [t for t in tail if not _words(t) or len(_words(t) & _words(head)) / len(_words(t)) < 0.7]
        tail = [f"at {t}" if re.match(r"(?i)(?:the )?(?:maximum |active |mid[- ]?|early |late )?(?:tillering|boot|flowering|panicle|"
                                      r"ear|heading|square|boll|jointing|crown)\b", t) else t for t in tail]
        water = _water(f["water"])
        if water and (_numbers(basis) & _numbers(water)) and not re.search(r"(?i)acre|hectare|\bha\b", basis):
            water = ""
        lead = f"{head}{verb}{what}"
        if many:
            lead += f" {basis}" if basis else ""
            lead += f" in {water}" if water else ""
            lead += "".join(f", {_lower(t)}" for t in tail)
            plain = {w.capitalize() for x in group for w in re.findall(r"[A-Za-z]{4,}", x["ingredient"])}
            items = [x[:1].lower() + x[1:] if x.split()[0].strip(",").capitalize() in plain
                     else x for x in items]
            text = f"{lead} [{n}]: {', '.join(items[:-1])} or {items[-1]}."
        else:
            text = f"{lead} {items[0]}" + (f" {basis}" if basis else "") + (f" in {water}" if water else "") + \
                "".join(f", {_lower(t)}" for t in tail) + f" [{n}]."
        out.append({"ids": [x["id"] for x in group], "text": text[:1].upper() + text[1:], "kind": f["kind"],
                    "lead": lead[:1].upper() + lead[1:], "organic": bool(ORGANIC.search(f["product"] + " " + f["ingredient"])),
                    "names": [product_name(x) for x in group]})
    return out


def _fact(f: dict, n: int) -> str:
    bits = [f"- ({f['kind']})"]
    for key in ("crop", "topic", "applies_to", "product", "ingredient", "dose", "basis", "water", "timing", "condition"):
        if f[key]:
            bits.append(f"{key.replace('_', ' ')}: {f[key]};")
    return " ".join(bits) + f" FACT: {f['text']} [{n}]"


def task(question: str, crop: str, sections: list[dict], number: dict, rules: list[str], example: str,
         local: str = "") -> str:
    out = [f"Question: {question}", f"Crop: {crop}", *([f"Local name to give once in brackets: {local}"] if local else []), ""]
    if rules:
        out += ["Rules of the answer format for this kind of question:"] + [f"- {r}" for r in rules] + [""]
    if example:
        out += ["EXPERT EXAMPLE, for style and depth only; it is about another question, take no content from it:",
                "<example>", example, "</example>", ""]
    out.append("Headings with their checked facts:")
    for s in sections:
        out.append(f"\n## {s['shown']}" + (f"\n(what belongs here: {s['write']})" if s.get("write") else ""))
        out += [_fact(f, number[f"{f['document_id']}:{f['page']}"]) for f in s["facts"]]
        out += [f"MARKER [[S{r['n']}]] stands for: {r['lead']} ({len(r['names'])} product"
                f"{'s' if len(r['names']) > 1 else ''}, such as {r['names'][0]})" for r in s["ready"]]
    return "\n".join(out)


def parse(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    current, bulleted = None, False
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            current, bulleted = line.lstrip("#").strip(), False
            out[current] = []
        elif current and line:
            bullet = re.match(r"(?:\d+[.)]|[-*•])\s+", line)
            line = re.sub(r"\*+", "", line[bullet.end():] if bullet else line).strip()
            joins = bullet and bulleted and not _MARKER.search(line) and out[current]
            if joins:
                out[current][-1] += " " + line
            else:
                out[current].append(line)
            bulleted = bool(bullet) and not _MARKER.search(line)
    return out


def _supports(f: dict, sentence: str, n: str) -> bool:
    whole = " ".join(f[k] for k in ("product", "ingredient", "dose", "basis", "water", "timing", "condition",
                                    "applies_to", "topic", "text", "quote"))
    if n not in _numbers(whole):
        return False
    mine = _words(" ".join(f[k] for k in ("product", "ingredient", "topic", "applies_to", "text")))
    return not mine or bool(mine & _words(sentence)) or len(_numbers(whole) & _numbers(sentence)) >= 2


def _wrong_pairs(sentence: str, facts: list[dict]) -> list[str]:
    known = agent.source_amounts("\n".join(" ".join((f["text"], f["quote"], f"{f['dose']} {f['ingredient'] or f['product']}"))
                                           for f in facts))
    out = []
    for m in agent._AMOUNT.finditer(sentence):
        name = agent._fert(m.group(2))
        if name in known and m.group(1) not in known[name]:
            out.append(f"{m.group(1)} kg {m.group(2)}")
    return out


def _runs(text: str, size: int = 7) -> set[tuple]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(words[i:i + size]) for i in range(len(words) - size + 1)}


def _echo(sentence: str, ready: list[dict]) -> bool:
    if not ready or _MARKER.search(sentence):
        return False
    low = _plain(sentence)
    named = [n for r in ready for n in r["names"] if _plain(n) in low]
    if (named and ("@" in sentence or len(named) > 1)) or re.search(r"\]?\s*:\s*$", sentence):
        return True
    filler = FILLER.search(sentence)
    return bool(filler and (not _numbers(_CITE.sub("", sentence)) or re.search(r"(?i)following|any one", filler.group(0))))


def _share(sentence: str, f: dict) -> float:
    mine = _words(sentence)
    told = _words(" ".join(f[k] for k in ("text", "quote", "topic", "applies_to", "product", "ingredient")))
    return len(mine & told) / len(mine) if mine else 0


def _backed(sentence: str, facts: list[dict]) -> bool:
    numbers = _numbers(sentence)
    near = [f for f in facts if _share(sentence, f) >= 0.3]
    words = set().union(*(_words(f["text"] + " " + f["quote"] + " " + f["topic"]) for f in near)) if near else set()
    mine = _words(sentence)
    return bool(mine) and all(any(_supports(f, sentence, n) for f in near) for n in numbers) and \
        len(mine & words) / len(mine) >= 0.65


def _source(sentence: str, facts: list[dict], number: dict) -> list[int]:
    numbers = _numbers(sentence)
    scored = sorted(((_share(sentence, f) + (0.5 * len(numbers & _numbers(f["text"] + " " + f["quote"])) / len(numbers)
                                             if numbers else 0), number[f"{f['document_id']}:{f['page']}"])
                     for f in facts), reverse=True)
    if not scored or scored[0][0] < 0.4:
        return []
    return list(dict.fromkeys(n for x, n in scored if x >= max(0.6, scored[0][0] - 0.05)))[:2] or [scored[0][1]]


def heading_for(heading: str, shown: list[str]) -> str:
    if _plain(heading) in ("introduction", "conclusion"):
        return ""
    for s in shown:
        if _plain(s) == _plain(heading):
            return s
    bare = lambda t: _words(re.sub(r"\([^)]*\)", " ", t))
    best = max(shown, key=lambda s: len(bare(s) & bare(heading)) / max(1, len(bare(s) | bare(heading))), default="")
    return best if best and len(bare(best) & bare(heading)) / max(1, len(bare(best) | bare(heading))) >= 0.6 else ""


def aligned(written: dict[str, list[str]], shown: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for h, lines in written.items():
        out.setdefault(heading_for(h, shown) or h, []).extend(lines)
    return out


def review(written: dict[str, list[str]], sections: list[dict], number: dict, example: str = "",
           asked: str = "") -> list[dict]:
    issues = []
    ready = [r for s in sections for r in s["ready"]]
    all_facts = [f for s in sections for f in s["facts"]] + [f for s in sections for f in s["ready_facts"]]
    page_of = {v: k for k, v in number.items()}
    known = ""
    copied = _runs(example) - _runs(" ".join(f["text"] + " " + f["quote"] for f in all_facts)) if example else set()
    for heading, lines in written.items():
        for line in lines:
            for sentence in SENTENCE.split(line):
                if _MARKER.search(sentence) or _echo(sentence, ready):
                    continue
                body = _CITE.sub("", sentence)
                cites = [int(c) for c in _CITE.findall(sentence)]
                pages = {page_of.get(c) for c in cites}
                near = [f for f in all_facts if f"{f['document_id']}:{f['page']}" in pages] or all_facts
                wrong = [n for n in sorted(_numbers(body)) if not any(_supports(f, body, n) for f in near)]
                if wrong and cites and not any(n for n in wrong if not any(_supports(f, body, n) for f in all_facts)):
                    issues.append({"heading": heading, "sentence": sentence, "why": "cite", "what": wrong})
                elif wrong:
                    issues.append({"heading": heading, "sentence": sentence, "why": "number", "what": wrong})
                pairs = _wrong_pairs(body, near)
                if pairs:
                    issues.append({"heading": heading, "sentence": sentence, "why": "pair", "what": pairs})
                owners = [f for f in near for n in _numbers(f["dose"]) if n in _numbers(body) and _supports(f, body, n)]
                special = {variant(f, asked) for f in owners}
                if owners and "" not in special and not any(
                        (_words(v) - _words(asked)) & _words(line) for v in special):
                    issues.append({"heading": heading, "sentence": sentence, "why": "scope", "what": sorted(special)})
                if META.search(body):
                    issues.append({"heading": heading, "sentence": sentence, "why": "meta",
                                   "what": [META.search(body).group(0)]})
                known = known or _plain(" ".join(" ".join((f["text"], f["quote"], f["product"], f["ingredient"], f["topic"]))
                                                 for f in all_facts) + " " + asked)
                new = [m.group(0) for m in PRACTICE.finditer(body) if _plain(m.group(1)) not in known]
                if new:
                    issues.append({"heading": heading, "sentence": sentence, "why": "practice", "what": new})
                if BLANK.search(body):
                    issues.append({"heading": heading, "sentence": sentence, "why": "blank", "what": [BLANK.search(body).group(0)]})
                if LABEL.search(body):
                    issues.append({"heading": heading, "sentence": sentence, "why": "label", "what": []})
                if copied and _runs(body) & copied and (wrong or not _numbers(body)) and not _backed(body, all_facts):
                    issues.append({"heading": heading, "sentence": sentence, "why": "example", "what": []})
            if _plain(heading) != "conclusion" and not _CITE.search(_MARKER.sub("[0]", line)):
                issues.append({"heading": heading, "sentence": "", "why": "source", "what": [line[:80]]})
    text = " ".join(" ".join(x) for x in written.values())
    known_heads = {_plain(s["shown"]) for s in sections} | {"introduction", "conclusion"}
    for heading in written:
        if _plain(heading) not in known_heads:
            issues.append({"heading": heading, "sentence": "", "why": "heading", "what": []})
    for s in sections:
        if (s["facts"] or s["ready"]) and not written.get(s["shown"]):
            issues.append({"heading": s["shown"], "sentence": "", "why": "empty", "what": []})
        for r in s["ready"]:
            count = text.count(f"[[S{r['n']}]]")
            if count != 1:
                issues.append({"heading": s["shown"], "sentence": "", "why": "marker", "what": [f"[[S{r['n']}]]"]})
        for f in s["facts"]:
            if required(f) and not _told(f, text):
                issues.append({"heading": s["shown"], "sentence": "", "why": "missing", "what": [f["id"]], "fact": f})
    return issues


def required(f: dict) -> bool:
    if f["kind"] == "threshold":
        return bool(_NUM.search(f["text"]))
    if f["kind"] in ("caution", "rule"):
        return bool(re.search(r"(?i)\bdo not\b|\bnever\b|\bavoid\b|\brepeat\b", f["text"]))
    return f["kind"] in ("mating_disruption", "fertilizer", "seed_rate", "sowing_time", "spray", "weed_control") and bool(_NUM.search(f["dose"] or f["timing"]))


MONTH = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b")


def _told(f: dict, text: str) -> bool:
    need = _numbers(f["dose"] + " " + f["timing"] if f["dose"] or f["timing"] else f["text"])
    words, plain = _words(f["text"]), _numbers(f["text"])
    months = {m.lower() for m in MONTH.findall(f["text"])}
    for sentence in SENTENCE.split(text):
        if not months <= {m.lower() for m in MONTH.findall(sentence)}:
            continue
        if plain and plain <= _numbers(sentence) and len(words & _words(sentence)) / max(1, len(words)) >= 0.6:
            return True
        if need <= _numbers(sentence) and len(words & _words(sentence)) >= min(len(words), 2 if need else 3) and (
                need or len(words & _words(sentence)) / max(1, len(words)) >= 0.5):
            return True
    return False


WHY = {"blank": "{what} is a blank of the answer format, not text. If no fact fills it, say what to watch for instead",
       "heading": "this heading was not given. Move its text under one of the given headings, copied exactly",
       "empty": "this heading has facts but no text. Write it, with the heading copied exactly",
       "practice": "{what} is in none of the facts. Remove it from the sentence",
       "label": "it is written like a label. Say it as a natural sentence",
       "source": 'the paragraph starting "{what}" has no source number. End its sentences with the numbers, like [2]',
       "scope": "this is only for {what}. Say so in the sentence",
       "number": "these numbers are not in the facts for this point: {what}. Correct them or remove the sentence",
       "cite": "the numbers {what} come from another source than the one cited. Fix the source number",
       "pair": "wrong amount for that fertilizer: {what}. Copy the pair from one fact",
       "meta": 'it talks about the answer or the book ("{what}"). Say the fact itself',
       "example": "it is copied from the example. Remove it unless a fact says it, and then use the fact's words",
       "marker": "{what} must appear exactly once under this heading, on its own line",
       "missing": "this fact is missing and must be in the answer"}


def correction(issues: list[dict]) -> str:
    out = ["Your answer has these problems. Write the whole answer again in the same format with only these fixed:"]
    for i in issues:
        line = f"- Under \"{i['heading']}\": " + WHY[i["why"]].format(what=", ".join(i["what"]))
        if i["sentence"]:
            line += f". Sentence: {i['sentence']}"
        if i.get("fact"):
            line += f": {i['fact']['text']}"
        out.append(line)
    return "\n".join(out)


def _ask(client, messages: list[dict], model: str | None) -> str:
    resp = agent._call(client, model=model or agent.DRAFT_MODEL, max_tokens=16000, system=SYSTEM,
                       extra_body={"output_config": {"effort": agent.DRAFT_EFFORT}}, messages=messages)
    return "".join(getattr(b, "text", "") for b in resp.content)


def write(client, question: str, crop: str, sections: list[dict], number: dict, rules: list[str] = (),
          example: str = "", model: str | None = None, rounds: int = 2, asked: str = "",
          local: str = "") -> tuple[dict[str, list[str]], list[dict]]:
    messages = [{"role": "user", "content": task(question, crop, sections, number, list(rules), example, local)}]
    best, left = {}, None
    for _ in range(rounds + 1):
        text = _ask(client, messages, model)
        got = aligned(parse(text), [s["shown"] for s in sections])
        issues = review(got, sections, number, example, asked) if got else []
        if got and (left is None or len(issues) < len(left)):
            best, left = got, issues
        if not got or not issues:
            break
        messages = messages[:1] + [{"role": "assistant", "content": text},
                                   {"role": "user", "content": correction(issues)}]
    return best, left or []


def _one_source(line: str) -> str:
    if re.search(r"\]:", line):
        return line
    parts = SENTENCE.split(re.sub(r"([.!?])\s*((?:\[\d+\])+)", r" \2\1", line))
    parts = [re.sub(r"\s+((?:\[\d+\])+)\s*([.!?]?)$", r" \1\2", p) for p in parts]
    cites = [tuple(sorted(set(_CITE.findall(p)))) for p in parts]
    for i in range(len(parts) - 1):
        if cites[i] and cites[i] == cites[i + 1] and "{" not in parts[i]:
            parts[i] = re.sub(r"\s+([.,;!?])", r"\1", _CITE.sub("", parts[i])).strip()
    return " ".join(parts)


def _paragraphs(line: str, most: int = 90) -> list[str]:
    if len(line.split()) <= most or re.search(r"\]:", line):
        return [line]
    parts = SENTENCE.split(re.sub(r"([.!?])\s*((?:\[\d+\])+)", r" \2\1", line))
    total = len(line.split())
    size = total / -(-total // most)
    out, now = [], []
    for part in parts:
        if now and len(" ".join(now).split()) + len(part.split()) / 2 > size:
            out.append(" ".join(now))
            now = []
        now.append(part)
    if out and len(" ".join(now).split()) < 20:
        out[-1] += " " + " ".join(now)
        now = []
    return out + ([" ".join(now)] if now else [])


_BARE = re.compile(r"[A-Z][^.@]*(?:\([^)]*\)[^.@]*)?@ ?\d")
_VERB = re.compile(r"(?i)\b(?:spray|apply|treat|use|mix|dip|drench|broadcast|dust|soak|release|seed treatment|inoculate)\w*\b")


def finish(written: dict[str, list[str]], issues: list[dict], sections: list[dict], number: dict,
           doubt=lambda f: "") -> dict[str, list[str]]:
    allowed = {str(v) for v in number.values()}
    heads = {_plain(s["shown"]): s for s in sections}
    all_facts = [f for s in sections for f in s["facts"] + s["ready_facts"]]
    doubted = [(f, doubt(f)) for s in sections for f in s["facts"] if doubt(f)]
    ready = {str(r["n"]): r["text"] for s in sections for r in s["ready"]}
    bad: dict[str, list[dict]] = {}
    for i in issues:
        if i["sentence"]:
            bad.setdefault(i["sentence"], []).append(i)
    out: dict[str, list[str]] = {}
    placed: set[str] = set()
    made = [r for s in sections for r in s["ready"]]
    for heading, lines in written.items():
        section = heads.get(_plain(heading))
        shown = section["shown"] if section else heading
        kept = []
        for line in lines:
            sentences = []
            for sentence in SENTENCE.split(line):
                if _echo(sentence, made):
                    continue
                sentence_was = sentence
                whys = {i["why"] for i in bad.get(sentence, [])}
                if "blank" in whys or (whys & {"meta", "example"} and not _numbers(_CITE.sub("", sentence))):
                    continue
                if "meta" in whys:
                    sentence = re.sub(r"(?i)\b(the|a) (?:listed|stated|specified) ", r"\1 ", sentence)
                if "scope" in whys:
                    what = next(i["what"] for i in bad[sentence_was] if i["why"] == "scope")
                    sentence = f"For {', '.join(_lower(w) for w in what if w)}, {_lower(sentence)}"
                bare = _BARE.match(sentence)
                if bare and not _VERB.search(sentence):
                    same = max(all_facts, key=lambda f: (_numbers(f["dose"]) <= _numbers(sentence) and bool(f["dose"]),
                                                         _share(sentence, f)), default=None)
                    if same and _numbers(same["dose"]) and _numbers(same["dose"]) <= _numbers(sentence):
                        sentence = f"{same['text'].rstrip('. ')} {' '.join(_CITE.findall(sentence) and ['[' + ']['.join(_CITE.findall(sentence)) + ']'])}."
                if whys & {"number", "pair", "practice"}:
                    what = [w for i in bad[sentence_was] if i["why"] in ("number", "pair", "practice") for w in i["what"]]
                    sentence = f"{sentence} {{check: {', '.join(dict.fromkeys(what))} not in the book facts}}"
                for f, note in doubted:
                    if "{check" not in sentence and _numbers(_CITE.sub("", sentence)) and _told(f, sentence):
                        sentence += note
                if _plain(shown) != "conclusion" and not _CITE.search(line) and not _MARKER.search(sentence):
                    found = _source(sentence, (section or {}).get("facts") or all_facts, number) or _source(
                        sentence, all_facts, number)
                    sentence += "".join(f" [{n}]" if k == 0 else f"[{n}]" for k, n in enumerate(found))
                sentences.append(_CITE.sub(lambda m: m.group(0) if m.group(1) in allowed else "", sentence))
            line = " ".join(sentences).strip()
            for k, piece in enumerate(_MARKER.split(line)):
                if k % 2 == 0:
                    if piece.strip(" .,;:"):
                        kept += [_one_source(y) for y in _paragraphs(piece.strip(" ,;:"))]
                elif piece in ready and piece not in placed:
                    placed.add(piece)
                    kept += ready[piece].split("\n")
        if kept:
            if _plain(shown) == "conclusion":
                kept = [re.sub(r"\s+([.,;])", r"\1", _CITE.sub("", x)).strip() for x in kept]
            out.setdefault(shown, []).extend(kept)
    for s in sections:
        for r in s["ready"]:
            if str(r["n"]) not in placed:
                out.setdefault(s["shown"], []).extend(r["text"].split("\n"))
    for i in issues:
        if i["why"] == "missing":
            f = i["fact"]
            text = f["text"].rstrip(". ")
            if f["applies_to"] and not _words(f["applies_to"]) & _words(text):
                text = f"For {_lower(f['applies_to'])}, {_lower(text)}"
            out.setdefault(i["heading"], []).append(f"{text} [{number[f'{f['document_id']}:{f['page']}']}].")
    told = " ".join(x for lines in out.values() for x in lines)
    late: dict[str, bool] = {}
    for s in sections:
        for f in s["facts"]:
            if required(f) and not _told(f, told) and not _told(f, " ".join(i["fact"]["text"] for i in issues if i.get("fact"))):
                line = f"{f['text'].rstrip('. ')} [{number[f'{f['document_id']}:{f['page']}']}]."
                at = out.setdefault(s["shown"], [])
                if late.get(s["shown"]):
                    at[-1] += " " + line
                else:
                    at.append(line)
                late[s["shown"]] = True
                told += " " + line
    return out
