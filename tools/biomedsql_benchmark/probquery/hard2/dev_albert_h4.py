"""Development records of the preliminary runs (not frozen, not scored; no verdict is drawn from them): Qwen on ILAAS
(arms n nl s, tags of hard2/cell.py) and DeepSeek V4 Flash on Albert (arms n s, tag of hard2/albert_h4.py; a harness
shake-down, never pooled with the OpenRouter model).

    python hard2/dev_albert_h4.py OUT.txt

The columns of hard2/dev_h4.py (right / wrong / no answer against the reference at 1e-3, watchdog stubs, the
per-query limit, calls, replies cut at max_tokens), plus: records that used all the steps, and the errors of the
records, by kind (the first words of the message), to show what is unstable in the harness.
"""
import json
import sys
from collections import Counter
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PQ / "hard2"))
import albert_h4 as AL  # noqa: E402
import cell as C  # noqa: E402
from analysis_h2 import outcome  # noqa: E402


def kind(e):
    return " ".join(e.replace(":", " ").split()[:5]) if e else ""


def main():
    out = sys.argv[1]
    qs = [q for q in json.load(open(PQ / "questions_hard2.json")) if q["split"] == "dev"]
    lines = ["# Written by hard2/dev_albert_h4.py (development records, not scored)",
             "model | arm | records | right | wrong | no answer | watchdog | questions with a stopped query | "
             "memory stops | time stops | final query stopped (memory, time) | out of steps | calls | "
             "replies cut at max_tokens"]
    for model, arm in (("qwen-ilaas", "n"), ("qwen-ilaas", "nl"), ("qwen-ilaas", "s"),
                       ("deepseek-v4-flash-albert", "n"), ("deepseek-v4-flash-albert", "s")):
        prog = C.ARMS[arm][0]
        tag = C.tag(arm, 1) if model.startswith("qwen") else f"{AL.TAG}-{arm}"
        path = PQ / "results" / tag / "dev" / f"{prog}.jsonl"
        recs = {r["id"]: r for r in map(json.loads, open(path))} if path.exists() else {}
        o = [outcome(r) for r in recs.values()]
        lim = [r.get("limits") or {} for r in recs.values()]
        err = [r.get("error") or "" for r in recs.values()]
        lines.append(" | ".join(str(x) for x in (
            model, arm, f"{len(recs)} of {len(qs)}", o.count("right"), o.count("wrong"), o.count("none"),
            sum(bool(r.get("wall_clock_stub")) for r in recs.values()),
            sum(1 for d in lim if d.get("memory") or d.get("time")),
            sum(d.get("memory", 0) for d in lim), sum(d.get("time", 0) for d in lim),
            f"{sum('memory limit (' in e for e in err)}, {sum('time limit (' in e for e in err)}",
            sum(bool(r.get("out_of_steps")) for r in recs.values()),
            sum((r.get("usage") or {}).get("calls", 0) for r in recs.values()),
            sum((r.get("usage") or {}).get("truncated", 0) for r in recs.values()))))
        kinds = Counter(kind(e) for e in err if e)
        lines.append(f"  {model} {arm}: {path.relative_to(PQ)}; errors by kind: "
                     + ("; ".join(f"{k} x{n}" for k, n in kinds.most_common()) or "none"))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    open(out, "w").write(text)


if __name__ == "__main__":
    main()
