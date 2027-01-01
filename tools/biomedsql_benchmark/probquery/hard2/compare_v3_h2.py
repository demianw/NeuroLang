"""The engine check of the V3 engine against master 6c807edef (PROTOCOL_HARD2_V3.md), program by program, no model call.

    python hard2/compare_v3_h2.py OUT.txt V3.jsonl M6.jsonl [M6_LIMIT.jsonl]

Outcome of each program: right (within 1e-3 of the reference), WRONG (a number further away), declined (the lifted
solvers refuse it), memory (a memory limit or cap), time (the time limit), other (any other error, printed in full).
Prints the outcome counts per setting and build, the transitions from each master run to V3, and every program that
master answers right and V3 does not.
"""
import json
import sys
from collections import Counter


def outcome(r):
    e = r.get("error") or ""
    if r.get("answer") is not None:
        return "right" if abs(r["answer"] - r["gold"]) <= 1e-3 else "WRONG"
    if any(k in e for k in ("NotUnate", "NonLiftable", "UnsupportedSolver")):
        return "declined"
    if "memory" in e:
        return "memory"
    if "time" in e:
        return "time"
    return "other"


def main(out, v3, *masters):
    key = lambda r: (r["setting"], r["source"], r["id"], r["text"])  # noqa: E731
    runs = {"V3": {key(r): r for r in map(json.loads, open(v3))}}
    for i, m in enumerate(masters):
        runs[["6c807edef (9,000 MB check cap)", "6c807edef (limit 16,000 MB / 300 s)"][i]] = \
            {key(r): r for r in map(json.loads, open(m))}
    L = [f"# Written by hard2/compare_v3_h2.py {v3} " + " ".join(masters), "",
         "build | setting | programs | right | WRONG | declined | memory | time | other"]
    for name, recs in runs.items():
        for s in ("default", "lifted"):
            c = Counter(outcome(r) for k, r in recs.items() if k[0] == s)
            L.append(f"{name} | {s} | {sum(c.values())} | " + " | ".join(str(c[o]) for o in
                                                                       ("right", "WRONG", "declined", "memory", "time", "other")))
    v = runs["V3"]
    for name, recs in list(runs.items())[1:]:
        L.append(f"\n## {name} -> V3: transitions (same program, same setting)")
        assert recs.keys() == v.keys(), "different programs"
        t = Counter((outcome(recs[k]), outcome(v[k])) for k in v)
        L += [f"  {a} -> {b}: {n}" for (a, b), n in sorted(t.items())]
        lost = [k for k in v if outcome(recs[k]) == "right" and outcome(v[k]) != "right"]
        L.append(f"  right on master, not right on V3: {len(lost)}")
        L += [f"    {k[0]} {k[1]} {k[2]}: {outcome(v[k])} {v[k].get('error', '')[:200]}" for k in lost]
    other = [(k, r) for k, r in v.items() if outcome(r) in ("other", "WRONG")]
    L.append(f"\nV3 programs with a wrong number or another error: {len(other)}")
    L += [f"  {k[0]} {k[1]} {k[2]}: answer {r.get('answer')} error {r.get('error', '')[:300]}" for k, r in other]
    text = "\n".join(L) + "\n"
    print(text, end="")
    open(out, "w").write(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
