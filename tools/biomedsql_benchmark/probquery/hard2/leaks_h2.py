"""PROTOCOL_HARD2.md, the leak check of the guidance of arms N and NL, before the freeze (no model call; after amend26_leaks.py).

    python hard2/leaks_h2.py      # reads results/hard2/prompts/, writes results/hard2/leaks.txt; exit 1 if a check fails

The two parts are N_reference.txt (the language reference shipped with the engine) and N_guidance.txt (the guidance of the
first set in the new syntax). For each part and each of the 120 scored questions (and, printed only, the 40 development
ones), three checks:

1. five consecutive words shared with the text of a question;
2. a reference answer of a question (a decimal number of the part within 1e-6 of it, or written to 3 or 4 decimals);
3. an entity that a question names: its genes, drugs, MeSH headings and QTL datasets (the parameters of
   questions_hard2.json), as a whole word, case ignored. The diseases (AD, PD, ALS, FTD, LBD, PSP) are listed apart: the
   table descriptions that every arm reads name them, and they are not counted as a leak.
The full system prompts of the four arms are checked the same way and printed, for information.
"""
import json
import re
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
P = PQ / "results" / "hard2" / "prompts"
qs = json.load(open(PQ / "questions_hard2.json"))
gold = json.load(open(PQ / "gold_hard2.json"))
ENTITY = ("g", "h", "x", "H", "A", "B", "ds")
DISEASE = ("D", "D1", "D2")


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def grams(s, n=5):
    w = words(s)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def named(entity, text):
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(entity.lower())}(?![A-Za-z0-9_])", text.lower()) is not None


def check(text, split):
    g, out = grams(text), {"grams": [], "answers": [], "entities": [], "diseases": set()}
    numbers = [float(x) for x in re.findall(r"\d*\.\d+", text)]
    for q in (q for q in qs if q["split"] == split):
        same = sorted(grams(q["question"]) & g)
        if same:
            out["grams"].append(f"{q['id']}: {'; '.join(same)}")
        ref = gold[q["id"]]["gold"]
        if any(abs(n - ref) < 1e-6 or n in (round(ref, 3), round(ref, 4)) for n in numbers):
            out["answers"].append(q["id"])
        p = q["params"]
        hit = sorted({str(p[k]) for k in ENTITY if k in p and named(str(p[k]), text)})
        if hit:
            out["entities"].append(f"{q['id']}: {', '.join(hit)}")
        out["diseases"] |= {str(p[k]) for k in DISEASE if k in p and named(str(p[k]), text)}
    return out


def main():
    lines, failed = ["# Written by hard2/leaks_h2.py"], False
    for f in ("N_reference", "N_guidance", "N_system_prompt", "S_system_prompt", "P_system_prompt"):
        text = (P / f"{f}.txt").read_text()
        gate = f in ("N_reference", "N_guidance")
        lines.append(f"\n## {f}.txt ({'checked: a hit stops the work' if gate else 'printed only'})")
        for split in ("scored", "dev"):
            r = check(text, split)
            lines.append(f"{split}: 1. five words in a row of a question: {' | '.join(r['grams']) or 'none'}")
            lines.append(f"{split}: 2. reference answers: {', '.join(r['answers']) or 'none'}")
            lines.append(f"{split}: 3. entities of a question: {' | '.join(r['entities']) or 'none'}"
                         f" (diseases named, not counted: {', '.join(sorted(r['diseases'])) or 'none'})")
            if gate and split == "scored" and (r["grams"] or r["answers"] or r["entities"]):
                failed = True
    lines.append(f"\nLEAK CHECK: {'FAILED' if failed else 'PASSED'} (both parts of the guidance of N and NL, "
                 "the 120 scored questions)")
    (PQ / "results" / "hard2" / "leaks.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
