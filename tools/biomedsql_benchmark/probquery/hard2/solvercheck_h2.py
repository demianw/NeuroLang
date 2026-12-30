"""PROTOCOL_HARD2.md, stop rule: is a wrong number of a NeuroLang record the possible-worlds value of its program?

    PQ_MESH=E python hard2/solvercheck_h2.py OUT.jsonl RECORDS.jsonl ...    # then: python hard2/solvercheck_h2.py report OUT.jsonl

For every record of RECORDS (arms N, NL, NB) whose answer is a number further than 1e-3 from the reference, its final
program is run again, as the arms run their final query (datalog_agent.DatalogArm.evaluate), with three solver settings:
the engine's default list (lifted solvers, then model counting), the lifted solvers alone, and model counting alone. Two
settings that both answer and differ by more than 1e-6 point to a value that is not the possible-worlds value (class c);
settings that agree leave the wrong number to the program (class a, read to confirm). No model call.
"""
import json
import os
import sys
import time
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ)]
GOLD = {**json.load(open(PQ / "gold_hard.json")), **json.load(open(PQ / "gold_hard2.json"))}


def gold(i):
    g = GOLD[i]
    return g["gold"] if isinstance(g, dict) else g


def wrong_records(files):
    seen = set()
    for f in files:
        for r in map(json.loads, open(f)):
            q = r.get("final_query")
            if r.get("answer") is None or abs(r["answer"] - gold(r["id"])) <= 1e-3 or not q:
                continue
            key = (r["id"], q)
            if key not in seen:
                seen.add(key)
                yield {"file": f"{Path(f).parent.name}/{Path(f).name}", "id": r["id"], "recorded": r["answer"], "text": q}


def arm_for(setting):
    import neurolang.frontend as frontend
    from nl_core.probabilistic import weighted_model_counting as wmc
    from datalog_agent import DatalogArm

    original = getattr(frontend, "_PDL_ORIGINAL", frontend.NeurolangPDL)
    frontend._PDL_ORIGINAL = original
    frontend.NeurolangPDL = original
    os.environ.pop("PQ_SOLVERS", None)
    if setting == "default":
        os.environ["PQ_SOLVERS"] = "default"
    elif setting == "wmc":
        os.environ["PQ_SOLVERS"] = "default"
        frontend.NeurolangPDL = lambda **kw: original(
            probabilistic_solvers=(wmc.solve_succ_query_sdd_direct,), probabilistic_marg_solvers=(wmc.solve_marg_query,))
    return DatalogArm()


def run(out_path, files):
    items = list(wrong_records(files))
    with open(out_path, "w") as out:
        for setting in ("default", "lifted", "wmc"):
            arm = arm_for(setting)
            for it in items:
                t0 = time.time()
                r = arm.evaluate(it["text"])
                out.write(json.dumps({**it, "setting": setting, "gold": gold(it["id"]), "answer": r.get("answer"),
                                      "error": r.get("error", ""), "seconds": round(time.time() - t0, 2)}) + "\n")
                out.flush()
            del arm


def report(path):
    from collections import defaultdict
    by = defaultdict(dict)
    for r in map(json.loads, open(path)):
        by[r["file"], r["id"], r["text"]][r["setting"]] = r
    lines = [f"# Written by hard2/solvercheck_h2.py report {Path(path).name}",
             "Wrong-number programs run again with three solver settings (default, lifted alone, model counting alone)."]
    bad = 0
    for (f, i, _), s in sorted(by.items()):
        vals = {k: v["answer"] for k, v in s.items() if v["answer"] is not None}
        rec = next(iter(s.values()))
        disagree = len(vals) > 1 and max(vals.values()) - min(vals.values()) > 1e-6
        changed = "default" in vals and abs(vals["default"] - rec["recorded"]) > 1e-6
        bad += disagree or changed
        lines.append(f"{'DISAGREE ' if disagree else ''}{'NOT REPRODUCED ' if changed else ''}{f} {i}: recorded "
                     f"{rec['recorded']:.6f}, reference {rec['gold']:.6f}; " + "; ".join(
                         f"{k} {v['answer']:.6f}" if v["answer"] is not None else f"{k} none ({v['error'][:60]})"
                         for k, v in sorted(s.items())))
    lines.append(f"\nprograms: {len(by)}; settings that disagree or a recorded value not reproduced: {bad}")
    lines.append(f"SOLVER CHECK: {'READ THE FLAGGED PROGRAMS' if bad else 'all settings that answer agree'}")
    Path(path).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        run(sys.argv[1], sys.argv[2:])
