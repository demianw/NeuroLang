"""PROTOCOL_HARD2.md, stop rule: every NeuroLang record that is not right, for reading (no model call, no score).

    python hard2/triage_h2.py FILE.jsonl [FILE.jsonl ...] [--full]

For each record not right: its question, the answer and the reference, the error, the final program and the failed tool
calls (an observation that starts with Error or holds Traceback), and the error classes seen in its tool calls. A summary
counts the records by the class of their final error and lists the classes of the tool errors, with the records that hold
them, so that an internal error is seen at once. It reads the files only; the classification (a, b, c) is done by reading.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
GOLD = {**json.load(open(PQ / "gold_hard.json")), **json.load(open(PQ / "gold_hard2.json"))}
QS = {q["id"]: q for f in ("questions_hard.json", "questions_hard2.json") for q in json.load(open(PQ / f))}
CLASS = re.compile(r"\b([A-Z][A-Za-z]*(?:Error|Exception|Exceeded|Interrupt\w*))\b")


def gold(i):
    g = GOLD[i]
    return g["gold"] if isinstance(g, dict) else g


def failed_steps(r):
    return [s for s in r.get("log") or [] if str(s.get("result", "")).startswith("Error") or "Traceback" in str(s.get("result", ""))]


def main(files, full):
    for f in files:
        recs = [json.loads(l) for l in open(f)]
        bad = [r for r in recs if r.get("answer") is None or abs(r["answer"] - gold(r["id"])) > 1e-3]
        final, tools = Counter(), defaultdict(set)
        print(f"\n######## {f}: {len(recs)} records, {len(bad)} not right")
        for r in bad:
            kind = "no answer" if r.get("answer") is None else "WRONG NUMBER"
            err = r.get("error") or ""
            final[(CLASS.findall(err) or [err.split(":")[0][:50] or kind])[0]] += 1
            for s in failed_steps(r):
                for c in set(CLASS.findall(str(s["result"]))) or {"(no class)"}:
                    tools[c].add(r["id"])
            if full:
                print(f"\n=== {r['id']} {kind}: answer {r.get('answer')} reference {gold(r['id']):.6f}; steps {r.get('steps')}")
                print("Q:", QS[r["id"]]["question"])
                print("error:", err[:600])
                print("final program:\n" + str(r.get("final_query"))[:3000])
                for s in failed_steps(r)[-4:]:
                    print(f"  [{s.get('tool')}] {str(s.get('arguments'))[:600]}\n    -> {str(s.get('result'))[:800]}")
        print("\nfinal errors by class:", dict(final.most_common()))
        print("tool errors by class:", {c: sorted(ids) for c, ids in sorted(tools.items())})


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args, "--full" in sys.argv)
