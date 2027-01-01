"""Time and memory of the agent-written programs on each build, under the two memory settings, to choose limits.

    python hard2/limits_h2.py OUT.txt NAME=FORMS.jsonl ...

FORMS.jsonl is a forms_h2.py run (9,000 MB footprint cap on the fork, 120 s; with its .fill.jsonl merged) and, when
present, its .rss30.jsonl (the programs over those caps again, 30 GB resident cap, 300 s, default solvers).
Footprint (ri_phys_footprint) excludes the pages of the loaded tables that the fork shares with its parent; resident
size (ri_resident_size, as ps rss) includes those it touches.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from forms_h2 import declined, load  # noqa: E402


def answered(r):
    """(setting, result) of the run that answered, or None."""
    if not r.get("text"):
        return None
    if r["lifted"]["answer"] is not None:
        return "lifted", r["lifted"]
    if "default" in r and r["default"]["answer"] is not None:
        return "default", r["default"]
    return None


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def main(out, specs):
    L = ["# Written by hard2/limits_h2.py: " + ", ".join(s.split("=")[0] for s in specs), ""]
    summary = []
    for spec in specs:
        name, path = spec.split("=", 1)
        recs = load(path)
        side = Path(path).with_suffix(".rss30.jsonl")
        rss = {(r["id"], r["text"]): r["rss"] for r in map(json.loads, open(side))} if side.exists() else {}
        by = defaultdict(Counter)
        ans = []
        for r in recs:
            t = r["template"]
            a = answered(r)
            if a:
                by[t]["lifted" if a[0] == "lifted" else "declined, answered"] += 1
                ans.append(a[1])
                continue
            if not r.get("text"):
                continue
            e = (r.get("default") or r["lifted"])["error"]
            if "memory cap" in e or "time limit" in e:
                by[t]["over 9 GB/120 s"] += 1
                x = rss.get((r["id"], r["text"]))
                if x is None:
                    by[t]["30 GB/300 s not run"] += 1
                elif x["answer"] is not None:
                    by[t]["30 GB/300 s answers"] += 1
                    summary.append((name, r["id"], "answers at 30 GB", x["seconds"], x["peak_rss_gb"], x["peak_gb"]))
                else:
                    by[t]["over 30 GB/300 s"] += 1
                    summary.append((name, r["id"], x["error"], x["seconds"], x["peak_rss_gb"], x["peak_gb"]))
        cols = ["lifted", "declined, answered", "over 9 GB/120 s", "30 GB/300 s answers", "over 30 GB/300 s",
                "30 GB/300 s not run"]
        L.append(f"## {name} ({path})")
        L.append("template | " + " | ".join(cols))
        for t in sorted(by, key=lambda s: int(s[1:])):
            L.append(f"{t} | " + " | ".join(str(by[t][c]) for c in cols))
        tot = Counter()
        for t in by:
            tot.update(by[t])
        L.append("all | " + " | ".join(str(tot[c]) for c in cols))
        L.append(f"pass under 9 GB footprint / 120 s: {tot['lifted'] + tot['declined, answered']}; under 30 GB resident"
                 f" / 300 s: {tot['lifted'] + tot['declined, answered'] + tot['30 GB/300 s answers']}"
                 + (" (30 GB pass not run)" if not rss else ""))
        L.append("programs that answer under 9 GB / 120 s: quantile | seconds | peak footprint GB (tables excluded) |"
                 " peak resident GB (tables included, where recorded)")
        for p in (0.5, 0.9, 0.99, 1.0):
            res = [a["peak_rss_gb"] for a in ans if "peak_rss_gb" in a]
            L.append(f"  {p} | {q([a['seconds'] for a in ans], p):.2f} | {q([a['peak_gb'] for a in ans], p):.2f} | "
                     + (f"{q(res, p):.2f}" if res else "not recorded"))
        x30 = [v for v in rss.values() if v["answer"] is not None]
        if x30:
            L.append("programs that answer only at 30 GB / 300 s: quantile | seconds | peak resident GB | peak footprint GB")
            for p in (0.5, 0.9, 1.0):
                L.append(f"  {p} | {q([v['seconds'] for v in x30], p):.2f} | {q([v['peak_rss_gb'] for v in x30], p):.2f}"
                         f" | {q([v['peak_gb'] for v in x30], p):.2f}")
        L.append("")
    L.append("## Each program over 9 GB / 120 s, at 30 GB resident / 300 s: build, question, outcome, seconds,"
             " peak resident GB, peak footprint GB")
    L += [f"  {n} {i}: {o}, {s} s, {a} GB, {b} GB" for n, i, o, s, a, b in summary]
    Path(out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
