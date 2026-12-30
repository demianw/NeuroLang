"""PROTOCOL_HARD2.md, stop rule: the counts of the classes given by reading to the NeuroLang records not right.

    python hard2/classes_h2.py      # reads results/hard2/classes.tsv, writes results/hard2/classes.txt

classes.tsv, one line per NeuroLang record not right (arms N, NL, NB; development and scored), tab-separated:
FOLDER/FILE, question id, class (a, b or c), the number of an open NeuroLang issue it falls under or -, outcome (wrong,
none). Every record not right of every file named in it must have a line; the script checks that and stops otherwise.
"""
import json
import sys
from collections import Counter
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
RES = PQ / "results"
GOLD = {**json.load(open(PQ / "gold_hard.json")), **json.load(open(PQ / "gold_hard2.json"))}


def gold(i):
    g = GOLD[i]
    return g["gold"] if isinstance(g, dict) else g


def outcome(r):
    if r.get("answer") is None:
        return "none"
    return "right" if abs(r["answer"] - gold(r["id"])) <= 1e-3 else "wrong"


def main():
    rows = [l.rstrip("\n").split("\t") for l in open(RES / "hard2" / "classes.tsv") if l.strip() and not l.startswith("#")]
    given = {(f, i): (c, iss, o) for f, i, c, iss, o in rows}
    files = sorted({f for f, _ in given} | set(sys.argv[1:]))
    missing = []
    for f in files:
        for r in map(json.loads, open(RES / f)):
            o = outcome(r)
            if o != "right" and (f, r["id"]) not in given:
                missing.append(f"{f} {r['id']}")
            if o != "right" and (f, r["id"]) in given and given[f, r["id"]][2] != o:
                sys.exit(f"{f} {r['id']}: outcome {o} in the file, {given[f, r['id']][2]} in classes.tsv")
    if missing:
        sys.exit("records not right without a class:\n" + "\n".join(missing))
    lines = ["# Written by hard2/classes_h2.py from results/hard2/classes.tsv (classes given by reading)",
             "class (a): the program states another question; (b): a documented refusal, a time limit or a failure of "
             "the model service; (c): the language is at fault"]
    for f in files:
        c = Counter((v[0], v[2]) for (ff, _), v in given.items() if ff == f)
        iss = Counter(v[1] for (ff, _), v in given.items() if ff == f and v[1] != "-")
        lines.append(f"{f}: " + ", ".join(f"({k}) {o} {n}" for (k, o), n in sorted(c.items()))
                     + (f"; under open issues: " + ", ".join(f"#{k} {n}" for k, n in sorted(iss.items())) if iss else ""))
    tot = Counter(v[0] for v in given.values())
    iss = Counter(v[1] for v in given.values() if v[1] != "-")
    new_c = sum(v[0] == "c" and v[1] == "-" for v in given.values())
    lines.append(f"\nall files: (a) {tot['a']}, (b) {tot['b']}, (c) {tot['c']}, of which (c) under no open issue: {new_c}; "
                 "under open issues (any class): "
                 + (", ".join(f"#{k} {n}" for k, n in sorted(iss.items())) or "none"))
    (RES / "hard2" / "classes.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
