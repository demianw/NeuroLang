"""Scan of the NeuroLang development records of V4 (engine 9939e25be; not frozen, no model call): every program the
agent sent (every tool call with a query: run_query, check_query, final_answer) and the final program for a rule whose body is only an equality between two variables
(`under(c, p) :- c == p.`), and whether the program also uses an ontology predicate (rdfs:..., owl:...).

    python hard2/scan_eq_rules_h4.py OUT.txt

A variable is an identifier that is not quoted and does not start with a capital (the engine's constants are quoted).
Per record: the tool queries and whether the final program hold such a rule, the ontology use, and the outcome
(analysis_h2.outcome). Records of this engine only (tags of hard2/cell.py and hard2/albert_h4.py).
"""
import json
import re
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PQ / "hard2"))
import albert_h4 as AL  # noqa: E402
import cell as C  # noqa: E402
from analysis_h2 import outcome  # noqa: E402

VAR = r"[a-z_][A-Za-z0-9_]*"
EQ_ONLY = re.compile(rf"^\s*[^%\n]*?\)\s*:-\s*({VAR})\s*==\s*({VAR})\s*\.\s*(%.*)?$", re.M)
ONTO = re.compile(r"\b(rdfs|owl|rdf):[A-Za-z]+")


def hits(text):
    return [m.group(0).strip() for m in EQ_ONLY.finditer(text or "")]


def main():
    out = sys.argv[1]
    L = ["# Written by hard2/scan_eq_rules_h4.py (development records of engine 9939e25be)",
         "tag | records | records with such a rule in a tool query | in the final program | of those: ontology used | "
         "of those (final): wrong or no answer"]
    detail = []
    for tag, prog in ((C.tag("n", 1), "S2"), (C.tag("nl", 1), "S2"), (f"{AL.TAG}-n", "S2")):
        path = PQ / "results" / tag / "dev" / f"{prog}.jsonl"
        recs = [json.loads(l) for l in open(path)] if path.exists() else []
        n_q = n_f = n_o = n_bad = 0
        for r in recs:
            qs = [s["arguments"].get("query") or "" for s in (r.get("log") or [])
                  if isinstance(s.get("arguments"), dict) and "query" in s["arguments"]]   # run_query, check_query, final_answer
            in_q = [h for q in qs for h in hits(q)]
            in_f = hits(r.get("final_query"))
            onto = any(ONTO.search(q or "") for q in qs + [r.get("final_query") or ""])
            if in_q or in_f:
                o = outcome(r)
                n_q += bool(in_q)
                n_f += bool(in_f)
                n_o += onto
                n_bad += bool(in_f) and o != "right"
                detail.append(f"  {tag} {r['id']}: outcome {o}; in tool queries {len(in_q)}, in the final program "
                              f"{len(in_f)}; ontology used {onto}; e.g. {(in_f or in_q)[0]}")
        L.append(f"{tag} | {len(recs)} | {n_q} | {n_f} | {n_o} | {n_bad}")
    L += ["", "records:"] + (detail or ["  none"])
    # the errors the engine returned to the agent, by kind, to spot an engine fault (a Python error that is not one
    # of the engine's messages to the user)
    from collections import Counter
    for tag, prog in ((C.tag("n", 1), "S2"), (C.tag("nl", 1), "S2"), (f"{AL.TAG}-n", "S2")):
        path = PQ / "results" / tag / "dev" / f"{prog}.jsonl"
        kinds, where = Counter(), {}
        for r in ([json.loads(l) for l in open(path)] if path.exists() else []):
            for s in r.get("log") or []:
                m = re.search(r"Error — (\w+)", str(s.get("result") or ""))
                if m:
                    kinds[m.group(1)] += 1
                    where.setdefault(m.group(1), r["id"])
        L.append(f"errors returned to the agent, {tag}: " + ("; ".join(f"{k} x{n} (first in {where[k]})"
                                                             for k, n in kinds.most_common()) or "none"))
    text = "\n".join(L) + "\n"
    print(text, end="")
    open(out, "w").write(text)


if __name__ == "__main__":
    main()
