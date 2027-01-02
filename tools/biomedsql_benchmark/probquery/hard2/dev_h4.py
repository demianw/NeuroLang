"""PROTOCOL_HARD2_V4.md: the development records of V4, per model and arm (not scored; no verdict is drawn from them).

    python hard2/dev_h4.py OUT.txt      # qwen: arms n nl s (tags of hard2/cell.py); deepseek: n s (hard2/deepseek_h4.py)

Per model and arm: records of the 40 development questions, right / wrong / no answer against the reference (1e-3),
runner watchdog stubs, the per-query limit (questions with a stopped query, queries stopped by the memory limit and by
the time limit, final queries stopped), the model calls, the replies cut at max_tokens, and the cost (as the API billed
it); for deepseek also the hosts that served and the total of the spending ledger.
"""
import json
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PQ / "hard2"))
import cell as C  # noqa: E402
import deepseek_h4 as DS  # noqa: E402
from analysis_h2 import outcome  # noqa: E402


def main():
    out = sys.argv[1]
    qs = [q for q in json.load(open(PQ / "questions_hard2.json")) if q["split"] == "dev"]
    lines = ["# Written by hard2/dev_h4.py (development records, not scored)",
             "model | arm | records | right | wrong | no answer | watchdog | questions with a stopped query | memory stops | "
             "time stops | final query stopped (memory, time) | calls | replies cut at max_tokens | cost USD"]
    for model, arm in (("qwen", "n"), ("qwen", "nl"), ("qwen", "s"), ("deepseek", "n"), ("deepseek", "s")):
        prog = C.ARMS[arm][0]
        tag = C.tag(arm, 1) if model == "qwen" else f"{DS.TAG}-{arm}"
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
            sum((r.get("usage") or {}).get("calls", 0) for r in recs.values()),
            sum((r.get("usage") or {}).get("truncated", 0) for r in recs.values()),
            round(sum((r.get("usage") or {}).get("cost", 0) for r in recs.values()), 4))))
        lines.append(f"  {model} {arm}: records without a 'limits' field: {sum('limits' not in r for r in recs.values())}"
                     + (f"; hosts {sorted({str(h) for r in recs.values() for h in (r.get('usage') or {}).get('hosts', [])})}"
                        if model == "deepseek" else ""))
    lines.append(f"DeepSeek spending ledger ({DS.LEDGER}): {DS.spent():.4f} USD of the {DS.CAP_USD} USD cap")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    open(out, "w").write(text)


if __name__ == "__main__":
    main()
