"""The frozen hard2/replay_master_h2.py (PROTOCOL_HARD2_V2.md), extended for the checks of later builds: a wait for free
memory (H2_MIN_FREE_GB), a line naming the imported packages, and PQ_QUERY_LIMIT_MB (hard2/query_limits.py). The
checks of 31 December to 1 January ran this file under the name hard2/replay_master_h2.py, which is restored as frozen.

PROTOCOL_HARD2_V2.md: the engine check with no model call, on the engine of the second freeze (hard2/ENGINE_V2).

    PQ_MESH=E python hard2/replay_check_h2.py OUT.jsonl      # then: python hard2/replay_check_h2.py report OUT.jsonl

Runs again, on the build of hard2/ENGINE_V2, every program of the engine check of the first freeze
(results/hard2/replay.jsonl: the reference programs of H1-H20 and the stored right programs, rewritten to the new syntax),
with the same two solver settings and in the same way (datalog_agent.DatalogArm.evaluate: 300 s, one row, its last
number). A number further than 1e-3 from the reference answer is a WRONG NUMBER and stops the work. A program that the
first engine answered right and this one does not answer is listed.

On Lucha (H2_CHILD_MB set), each program runs in a forked child (neurolang_apps' in_child) that is stopped when its own
memory passes H2_CHILD_MB MB, so that the check keeps under the memory limit of the shared Mac; a program so stopped is
recorded with the error "memory cap of the check" and listed as not answered. With H2_MIN_FREE_GB set, each child waits until free + inactive + speculative memory reaches it.
"""
import json
import os
import sys
import time
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "hard2")]
PIN = PQ / "results" / "hard2" / "replay.jsonl"


def free_gb():
    import subprocess
    pages = {l.split(":")[0]: int(l.split(":")[1].strip(" .")) for l in subprocess.run(
        ["vm_stat"], capture_output=True, text=True).stdout.splitlines()[1:] if ":" in l}
    return sum(pages[f"Pages {k}"] for k in ("free", "inactive", "speculative")) * 4096 / 2 ** 30


def imports_line():
    """The files of the imported NeuroLang packages, and the git commit of the checkout neurolang comes from."""
    import subprocess
    import neurolang
    import neurolang_apps
    import nl_core
    head = subprocess.run(["git", "-C", os.path.dirname(neurolang.__file__), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip() or (
        f"copy of {os.environ['H2_BUILD_COMMIT']}" if os.environ.get("H2_BUILD_COMMIT") else "not a git checkout")
    return (f"imports: neurolang {neurolang.__file__}, nl_core {nl_core.__file__}, "
            f"neurolang_apps {neurolang_apps.__file__}; commit {head}")


def evaluate(arm, text):
    cap = os.environ.get("H2_CHILD_MB")
    while free_gb() < float(os.environ.get("H2_MIN_FREE_GB", 0)):
        time.sleep(30)
    if not cap:
        return arm.evaluate(text)
    from neurolang_apps.utils.llm.validation import QueryTimeout, QueryTooLarge, in_child
    try:
        return in_child(lambda: arm.evaluate(text), 600, float(cap))
    except QueryTooLarge:
        return {"error": f"memory cap of the check ({cap} MB)"}
    except QueryTimeout:
        return {"error": "the final query timed out"}


def run(out_path):
    import query_limits
    if query_limits.apply():
        print(f"PQ_QUERY_LIMIT_MB={query_limits.limit_mb():.0f}: the final query runs in a child with that cap", flush=True)
    from datalog_agent import DatalogArm
    print(imports_line(), flush=True)
    items = [json.loads(l) for l in open(PIN)]
    done = set()
    if Path(out_path).exists():
        done = {(r["setting"], r["source"], r["id"], r["text"]) for r in map(json.loads, open(out_path))}
    with open(out_path, "a") as out:
        for setting in ("default", "lifted"):
            if setting == "default":
                os.environ["PQ_SOLVERS"] = "default"
            else:
                os.environ.pop("PQ_SOLVERS", None)
            arm = DatalogArm()
            for it in (i for i in items if i["setting"] == setting):
                if (setting, it["source"], it["id"], it["text"]) in done:
                    continue
                t0 = time.time()
                r = evaluate(arm, it["text"])
                out.write(json.dumps({"source": it["source"], "id": it["id"], "text": it["text"], "setting": setting,
                                      "gold": it["gold"], "pin_answer": it["answer"], "answer": r.get("answer"),
                                      "error": r.get("error", ""), "seconds": round(time.time() - t0, 2)}) + "\n")
                out.flush()
            del arm


def report(path):
    from collections import Counter
    recs = [json.loads(l) for l in open(path)]
    right = lambda a, g: a is not None and abs(a - g) <= 1e-3
    sha = Path(__file__).resolve().parents[4] / "SHA"   # code/SHA of a build made by lucha/h2l_setup.sh or h3l_setup.sh
    engine = sha.read_text().strip() if sha.exists() else "the engine of this Python"
    lines = [f"# Written by hard2/replay_check_h2.py report {Path(path).name}",
             f"The programs of results/hard2/replay.jsonl run again on {engine}; right: within 1e-3 of the reference.",
             "setting | source | programs | right | WRONG NUMBER | refused or time limit | right on the pin, not here"]
    c, wrong, lost, refused = Counter(), [], [], Counter()
    for r in recs:
        kind = ("right" if right(r["answer"], r["gold"]) else "wrong") if r["answer"] is not None else "none"
        k = (r["setting"], r["source"])
        c[k + (kind,)] += 1
        c[k + ("n",)] += 1
        if kind == "wrong":
            wrong.append(r)
        if kind == "none":
            refused[r["setting"], r["error"].split(":")[0][:60]] += 1
        if kind != "right" and right(r["pin_answer"], r["gold"]):
            c[k + ("lost",)] += 1
            lost.append(r)
    for s, src in sorted({(k[0], k[1]) for k in c}):
        lines.append(f"{s} | {src} | {c[s, src, 'n']} | {c[s, src, 'right']} | {c[s, src, 'wrong']} | "
                     f"{c[s, src, 'none']} | {c[s, src, 'lost']}")
    lines.append("\nNo answer, by setting and the start of the error:")
    lines += [f"  {s}: {e}: {n}" for (s, e), n in sorted(refused.items())]
    lines.append(f"\nRight on the first engine, not answered right here: {len(lost)}")
    lines += [f"  {r['setting']} {r['source']} {r['id']}: {r['error'][:200]}" for r in lost]
    lines.append(f"\nWRONG NUMBERS: {len(wrong)}")
    lines += [f"  {r['setting']} {r['source']} {r['id']}: {r['answer']:.6f}, reference {r['gold']:.6f}" for r in wrong]
    lines.append(f"ENGINE CHECK: {'FAILED' if wrong else 'PASSED'}")
    Path(path).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    report(sys.argv[2]) if sys.argv[1] == "report" else run(sys.argv[1])
