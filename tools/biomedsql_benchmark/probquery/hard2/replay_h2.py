"""PROTOCOL_HARD2.md, step 2: the engine check with no model call, on the pinned engine, with both solver settings
(N: PQ_SOLVERS=default; NL: the lifted solvers alone).

    PQ_MESH=E python hard2/replay_h2.py OUT.jsonl STORED.jsonl ...     # then: python hard2/replay_h2.py report OUT.jsonl

No reference program exists for H21-H40. The programs run are therefore, as in gate 2 of amendment 22:
- ref: the reference program of each of H1-H20 (check_lifted_hard.py), on its 240 questions;
- stored: every final program that was right (|answer - gold| <= 1e-3) in the STORED files: the development runs of
  24 December on H21-H40 (results/qwen38-27b-ilaas-a22-e0/e1/e2/dev/S2.jsonl) and the three scored runs of arm QG on
  H1-H20 (results/qwen38-27b-ilaas-a18-qg[-rep2|-rep3]/S2.jsonl); a text is run once per question.
Every program is rewritten mechanically to the new syntax (``|`` written ``//``, amend23_replay.translate; then
n5/given_syntax.py), and run as the arms' final query is run (datalog_agent.DatalogArm.evaluate: 300 s, one row, its last
number). A number further than 1e-3 from the reference answer is a WRONG NUMBER and stops the work; a refusal or a time
limit is counted and listed.
"""
import json
import os
import sys
import time
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "n5")]
GOLD = {**json.load(open(PQ / "gold_hard.json")), **json.load(open(PQ / "gold_hard2.json"))}


def gold(i):
    g = GOLD[i]
    return g["gold"] if isinstance(g, dict) else g


def programs(stored):
    import check_lifted_hard as ref
    from h2_run import given_guidance as rewrite
    out = []
    for q in json.load(open(PQ / "questions_hard.json")):
        if q["template"] in ref.REFERENCE:
            text = (ref.CLOSURE_E if q["template"] in ref.MESH else "") + ref.REFERENCE[q["template"]](q["params"])
            out.append({"source": "ref", "id": q["id"], "as_written": text, "text": rewrite(text)})
    seen = set()
    for f in stored:
        for r in map(json.loads, open(f)):
            q = r.get("final_query")
            if r.get("answer") is None or abs(r["answer"] - gold(r["id"])) > 1e-3 or not q or (r["id"], q) in seen:
                continue
            seen.add((r["id"], q))
            out.append({"source": f"stored:{Path(f).parent.name}", "id": r["id"], "as_written": q, "text": rewrite(q)})
    return out


def run(out_path, stored):
    from datalog_agent import DatalogArm
    items = programs(stored)
    with open(out_path, "w") as out:
        for setting in ("default", "lifted"):
            if setting == "default":
                os.environ["PQ_SOLVERS"] = "default"
            else:
                os.environ.pop("PQ_SOLVERS", None)
            arm = DatalogArm()
            for it in items:
                t0 = time.time()
                r = arm.evaluate(it["text"])
                rec = {**it, "setting": setting, "gold": gold(it["id"]), "answer": r.get("answer"),
                       "error": r.get("error", ""), "seconds": round(time.time() - t0, 2)}
                out.write(json.dumps(rec) + "\n")
                out.flush()
            del arm


def report(path):
    from collections import Counter
    recs = [json.loads(l) for l in open(path)]
    lines = [f"# Written by hard2/replay_h2.py report {Path(path).name}",
             "Programs rewritten to the new syntax, run on the pinned engine; right: within 1e-3 of the reference answer.",
             "setting | source | programs | right | WRONG NUMBER | refused or time limit"]
    c = Counter()
    wrong, refused = [], Counter()
    for r in recs:
        kind = ("right" if abs(r["answer"] - r["gold"]) <= 1e-3 else "wrong") if r["answer"] is not None else "none"
        c[r["setting"], r["source"], kind] += 1
        c[r["setting"], r["source"], "n"] += 1
        if kind == "wrong":
            wrong.append(r)
        if kind == "none":
            refused[r["setting"], r["error"].split(":")[0][:60]] += 1
    for s, src in sorted({(k[0], k[1]) for k in c}):
        lines.append(f"{s} | {src} | {c[s, src, 'n']} | {c[s, src, 'right']} | {c[s, src, 'wrong']} | {c[s, src, 'none']}")
    lines.append("\nNo answer, by setting and the start of the error:")
    lines += [f"  {s}: {e}: {n}" for (s, e), n in sorted(refused.items())]
    lines.append(f"\nWRONG NUMBERS: {len(wrong)}")
    for r in wrong:
        lines.append(f"  {r['setting']} {r['source']} {r['id']}: {r['answer']:.6f}, reference {r['gold']:.6f}")
    lines.append(f"ENGINE CHECK: {'FAILED' if wrong else 'PASSED'}")
    Path(path).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run(sys.argv[1], sys.argv[2:])
