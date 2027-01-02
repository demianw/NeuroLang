"""The engine check of one build against earlier builds, program by program, no model call (PROTOCOL_HARD2_V4.md).

    python hard2/compare_v4_h2.py OUT.txt NEW=NEW.jsonl OLD1=OLD1.jsonl [OLD2=OLD2.jsonl ...]

Outcomes as hard2/compare_v3_h2.py (right, WRONG, declined, memory, time, other). Prints the outcome counts per
setting and build, the transitions from each earlier build to the new one, every program right on an earlier build
and not on the new one, and every wrong number or other error of the new build.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_v3_h2 import outcome  # noqa: E402


def main(out, *named):
    key = lambda r: (r["setting"], r["source"], r["id"], r["text"])  # noqa: E731
    runs = {n: {key(r): r for r in map(json.loads, open(p))} for n, p in (a.split("=", 1) for a in named)}
    new = next(iter(runs))
    v = runs[new]
    L = ["# Written by hard2/compare_v4_h2.py " + " ".join(named), "",
         "build | setting | programs | right | WRONG | declined | memory | time | other"]
    for name, recs in runs.items():
        for s in ("default", "lifted"):
            c = Counter(outcome(r) for k, r in recs.items() if k[0] == s)
            L.append(f"{name} | {s} | {sum(c.values())} | " + " | ".join(
                str(c[o]) for o in ("right", "WRONG", "declined", "memory", "time", "other")))
    for name, recs in list(runs.items())[1:]:
        assert recs.keys() == v.keys(), "different programs"
        L.append(f"\n## {name} -> {new}: transitions (same program, same setting)")
        t = Counter((outcome(recs[k]), outcome(v[k])) for k in v)
        L += [f"  {a} -> {b}: {n}" for (a, b), n in sorted(t.items())]
        lost = [k for k in v if outcome(recs[k]) == "right" and outcome(v[k]) != "right"]
        L.append(f"  right on {name}, not right on {new}: {len(lost)}")
        L += [f"    {k[0]} {k[1]} {k[2]}: {outcome(v[k])} {v[k].get('error', '')[:200]}" for k in lost]
    bad = [(k, r) for k, r in v.items() if outcome(r) in ("other", "WRONG")]
    L.append(f"\n{new} programs with a wrong number or another error: {len(bad)}")
    L += [f"  {k[0]} {k[1]} {k[2]}: answer {r.get('answer')} error {r.get('error', '')[:300]}" for k, r in bad]
    text = "\n".join(L) + "\n"
    print(text, end="")
    open(out, "w").write(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
