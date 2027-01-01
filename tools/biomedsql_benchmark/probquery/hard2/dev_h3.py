"""PROTOCOL_HARD2_V3.md: the development records of V3, per arm (not scored; no verdict is drawn from them).

    python hard2/dev_h3.py OUT.txt [ARM ...]      # default arms n nl s; reads results/<tag>/dev/<S1|S2>.jsonl

Per arm: records of the 40 development questions, right / wrong / no answer against the reference (1e-3), runner
watchdog stubs, and the per-query limit: questions with a stopped query, queries stopped by the memory limit and by the
time limit (the record's "limits"), and final queries stopped (the record's error). Also the model calls and the cost.
"""
import json
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PQ / "hard2"))
import cell as C  # noqa: E402
from analysis_h2 import outcome  # noqa: E402


def main():
    out, arms = sys.argv[1], sys.argv[2:] or ["n", "nl", "s"]
    qs = [q for q in json.load(open(PQ / "questions_hard2.json")) if q["split"] == "dev"]
    lines = ["# Written by hard2/dev_h3.py (development records, not scored)",
             "arm | records | right | wrong | no answer | watchdog | questions with a stopped query | memory stops | "
             "time stops | final query stopped (memory, time) | calls | cost USD"]
    for arm in arms:
        prog = C.ARMS[arm][0]
        path = PQ / "results" / C.tag(arm, 1) / "dev" / f"{prog}.jsonl"
        recs = {r["id"]: r for r in map(json.loads, open(path))} if path.exists() else {}
        o = [outcome(r) for r in recs.values()]
        lim = [r.get("limits") or {} for r in recs.values()]
        err = [r.get("error") or "" for r in recs.values()]
        lines.append(" | ".join(str(x) for x in (
            arm, f"{len(recs)} of {len(qs)}", o.count("right"), o.count("wrong"), o.count("none"),
            sum(bool(r.get("wall_clock_stub")) for r in recs.values()),
            sum(1 for d in lim if d.get("memory") or d.get("time")),
            sum(d.get("memory", 0) for d in lim), sum(d.get("time", 0) for d in lim),
            f"{sum('memory limit (' in e for e in err)}, {sum('time limit (' in e for e in err)}",
            sum((r.get("usage") or {}).get("calls", 0) for r in recs.values()),
            round(sum((r.get("usage") or {}).get("cost", 0) for r in recs.values()), 4))))
        lines.append(f"  {arm}: records without a 'limits' field: {sum('limits' not in r for r in recs.values())}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    open(out, "w").write(text)


if __name__ == "__main__":
    main()
