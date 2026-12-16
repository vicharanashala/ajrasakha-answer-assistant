from __future__ import annotations

import json
import re

from . import agent, answer_sop, config, facts

SYSTEM = """You are an agricultural expert preparing the final answer for a farmer. You are given the farmer's question, \
the full text of the source pages, the answer template for this kind of question, and one expert answer to a different \
question that shows the expected style and depth.

Write the complete answer in one go.
- Follow the template: its headings in its order, filled with what the pages say. Leave out a heading only when no page \
has anything for it.
- Be as complete as the expert example. Use everything in the pages that helps with this question: every variety, dose, \
time, threshold, method, sign, product and warning for this crop and problem. Read tables row by row and keep each value \
with its own row and column.
- Doses, dates and thresholds come only from the pages, copied exactly. The state book comes first. A central page adds \
what the state book does not give: in the pesticide register, list the products registered for this crop and this pest or \
disease with formulation, dose per acre or hectare as printed, water and waiting period, under a line saying they are \
registered nationally.
- End each sentence that uses a page with its number, like [2]. Never cite a page that does not say it.
- You may explain a sign, a cause or a reason in general terms every agronomist knows, without a number and without a \
citation, when the pages are silent. Mark such a sentence with (general knowledge).
- Leave out other crops, pests and diseases.
- Write the whole answer in paragraphs of connected sentences: no bullets, no numbered points, no list of separate \
lines, under any heading, even when the template asks for points or the example uses them. Simple words for a farmer. \
One paragraph holds 2-5 sentences about one thing, and each sentence leads to the next: what to do, when, how much, then \
why or what to avoid. Do not string short commands one after another.
- Give products that share the same timing in one flowing sentence: "Recommended insecticides include fenpropathrin 10 EC \
at 300 mL per acre, alphamethrin 10 EC at 100 mL per acre or ...". Say the water volume, the timing and the number of \
sprays once for all of them, never again for each product. Give waiting periods together in one following sentence. \
Name a product by its active ingredient and formulation; leave out brand names.
- Nationally registered products go in one or two sentences: only those the state book does not already list, with the \
formulation dose, water and waiting period. Leave out active-ingredient amounts. Where a column is headed g/mL, use g for \
solids (WP, WG, SG, SP, DP, GR) and mL for liquids (EC, SC, SL, SE).
- Never write about the sources or the answer: no "the source does not specify", "not stated", "the listed", "the supplied \
recommendations", "centrally registered uses". When the pages are silent on something, leave it out; for a missing \
waiting period say once to follow the product label.
- Plain text, headings on their own line, no bold, no tables.
- Say each thing once. End with a 2-4 sentence conclusion and the template's fixed closing line."""


def example(structure: dict, structures: list[dict]) -> str:
    if not config.MODEL_ANSWERS.is_file():
        return ""
    models = json.loads(config.MODEL_ANSWERS.read_text(encoding="utf-8"))
    others = [s for s in structures if str(s["id"]) in models and s["id"] != structure.get("id")
              and s["domain"] == structure.get("domain")]
    others.sort(key=lambda s: (s["category"] != structure.get("category"), s["id"]))
    return models[str(others[0]["id"])] if others else ""


def pages_for(client, db, question: str, crop: str, cited: list[dict], structure: dict) -> tuple[list[dict], list[dict]]:
    found = facts.load(client, db, cited)
    out = list(cited)
    have = {(c["document_id"], c["page"]) for c in out}
    for c in (facts.linked_tables(db, crop, question, cited, structure, found) + facts.spray_note_pages(db, found)
              + facts.practice_pages(db, found, structure)):
        if (c["document_id"], c["page"]) not in have:
            have.add((c["document_id"], c["page"]))
            out.append(c)
    return out, facts.load(client, db, out) if len(out) > len(cited) else found


def tidy(answer: str, count: int) -> str:
    answer = re.sub(r"\[(\d+(?:\s*,\s*\d+)+)\]",
                    lambda m: "".join(f"[{n}]" for n in re.findall(r"\d+", m.group(1))), answer)
    answer = re.sub(r"\s*\[(\d+)\]", lambda m: m.group(0) if 1 <= int(m.group(1)) <= count else "", answer)
    return re.sub(r"(?m)^#+\s*|\*\*", "", answer).strip()


def draft(client, question: str, crop: str, state: str, cited: list[dict], structure: dict, structures: list[dict],
          db, files) -> tuple[str, list[dict], list[dict]]:
    pages, found = pages_for(client, db, question, crop, cited, structure)
    body = "\n\n".join(
        f"[{n}] {p['title']}, PDF page {p['page']} ({'central document' if p['tier'] == 'central' else 'state book'})\n"
        f"{agent.page_text(db, p['document_id'], p['page'], files)}" for n, p in enumerate(pages, 1))
    shown = example(structure, structures)
    parts = [f"QUESTION: {question}\nCROP: {crop}\nSTATE: {state}", f"ANSWER TEMPLATE\n{answer_sop.render(structure)}",
             f"EXPERT EXAMPLE (style and depth only, another question)\n{shown}" if shown else "",
             f"SOURCE PAGES\n{body}", f"QUESTION AGAIN: {question}"]
    reply = agent._call(client, model=agent.DRAFT_MODEL, max_tokens=24000, system=SYSTEM,
                        extra_body={"output_config": {"effort": "medium"}},
                        messages=[{"role": "user", "content": "\n\n".join(p for p in parts if p)}])
    answer = tidy("".join(getattr(b, "text", "") for b in reply.content), len(pages))
    if not answer or reply.stop_reason == "max_tokens":
        raise RuntimeError("The AI service returned an incomplete answer. Try again.")
    used = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    return answer, [{**p, "n": n} for n, p in enumerate(pages, 1) if n in used], found
