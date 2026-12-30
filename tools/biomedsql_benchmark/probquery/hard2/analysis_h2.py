"""PROTOCOL_HARD2.md: the readings, from the result files only. No model call, and no number is typed here.

    python hard2/analysis_h2.py                 # results/hard2/analysis.txt and results/hard2/macros.tex (prefix \\hT)
    python hard2/analysis_h2.py --check-first-set   # the first set's run 1, QG minus S1E: should give power.txt, line 1

Records: results/qwen38-27b-ilaas-h2set-<arm>[-r2|-r3]/<S1|S2|S3>.jsonl for the arms n, nl, s, p, and
results/qwen38-27b-ilaas-h1set-n-notblind[-r2|-r3]/S2.jsonl (arm N on H1-H20, not blind). A record of a -rerun folder
(an infrastructure failure, rerun once) replaces the record of its question. Every file must hold its 120 questions.

A record is right if its answer is within 0.001 of the reference, a wrong number if it is further, and no answer
otherwise (not right). The outcome of a question is its mean over the three runs. Primary 1: share right, N minus S.
Primary 2: share of wrong numbers, N minus S. Interval at 95%, 10,000 draws of templates and then of questions inside each
(seed 5); the interval over questions alone (questions resampled inside each template) beside it; both drawn in one loop,
as amend18.py draws them. The verdict tables are applied in order, the first row that holds gives the reading.
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PQ = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("H2_RES", PQ / "results"))      # H2_RES: only for a test on stand-in files
OUT = RES / "hard2"
DRAWS, SEED, TOL, MARGIN = 10000, 5, 1e-3, 0.05
ARMS = {"n": "S2", "nl": "S2", "s": "S1", "p": "S3"}
RUNS = ("", "-r2", "-r3")
GOLD = {**json.load(open(PQ / "gold_hard.json")), **json.load(open(PQ / "gold_hard2.json"))}


def gold(i):
    g = GOLD[i]
    return g["gold"] if isinstance(g, dict) else g


def outcome(r):
    if r.get("answer") is None:
        return "none"
    return "right" if abs(r["answer"] - gold(r["id"])) <= TOL else "wrong"


def load(folder, prog, n=120):
    path = RES / folder / f"{prog}.jsonl"
    recs = {r["id"]: r for r in map(json.loads, open(path))}
    rerun = RES / f"{folder}-rerun" / f"{prog}.jsonl"
    if rerun.exists():
        recs.update({r["id"]: r for r in map(json.loads, open(rerun))})
    assert len(recs) == n, f"{path}: {len(recs)} records, not {n}"
    return recs


def means(runs, kind):
    """{question: mean over the runs of 1 if its outcome is *kind*}."""
    return {i: float(np.mean([outcome(r[i]) == kind for r in runs])) for i in runs[0]}


def boot(a, b):
    """a - b (dicts by question): the mean, the 95% interval over templates then questions, and the one over questions."""
    by = defaultdict(list)
    for i in sorted(a):
        by[i.split("-")[0]].append(a[i] - b[i])
    ts = sorted(by, key=lambda t: int(t[1:]))
    by = {t: np.array(by[t]) for t in ts}
    rng = np.random.default_rng(SEED)
    qb, tb = np.empty(DRAWS), np.empty(DRAWS)
    for k in range(DRAWS):
        qb[k] = np.mean(np.concatenate([rng.choice(by[t], len(by[t])) for t in ts]))
        picked = rng.choice(len(ts), len(ts))
        tb[k] = np.mean(np.concatenate([rng.choice(by[ts[j]], len(by[ts[j]])) for j in picked]))
    d = np.concatenate([by[t] for t in ts])
    return {"point": float(d.mean()), "t95": tuple(map(float, np.percentile(tb, [2.5, 97.5]))),
            "q95": tuple(map(float, np.percentile(qb, [2.5, 97.5])))}


def verdict_right(r):
    lo, hi = r["t95"]
    if lo > 0:
        return "gain", "NeuroLang is more accurate than SQL on these templates"
    if lo > -MARGIN:
        return "as accurate", "NeuroLang is as accurate, within 5 points"
    if hi < 0:
        return "loss", "A loss: NeuroLang is less accurate, as on the first set"
    return "not settled", "Not settled"


def verdict_wrong(r):
    lo, hi = r["t95"]
    if hi < 0:
        return "gain", "NeuroLang gives fewer wrong numbers than SQL on these templates"
    if hi < MARGIN:
        return "as few", "NeuroLang gives as few wrong numbers, within 5 points"
    if lo > 0:
        return "loss", "A loss: NeuroLang gives more wrong numbers"
    return "not settled", "Not settled"


def fmt(r):
    return (f"{r['point']:+.3f}, 95% interval over templates then questions [{r['t95'][0]:+.3f}, {r['t95'][1]:+.3f}], "
            f"over questions alone [{r['q95'][0]:+.3f}, {r['q95'][1]:+.3f}]")


def macro(name, value):
    letters = re.sub(r"[^A-Za-z]", "", name.title().replace("1", "One").replace("2", "Two").replace("3", "Three"))
    return f"\\newcommand{{\\hT{letters}}}{{{value}}}"


def check_first_set():
    """The first set's run 1, QG minus S1E, share right, all 20 templates (power.py reads this line of amend18)."""
    qg = load("qwen38-27b-ilaas-a18-qg", "S2")
    s1e = load("qwen38-27b-ilaas-a18-s1e", "S1")
    r = boot(means([qg], "right"), means([s1e], "right"))
    print("first set, run 1, QG minus S1E, share right:", fmt(r))


def causes(runs):
    c = Counter()
    for recs in runs:
        for r in recs.values():
            if outcome(r) != "none":
                continue
            e = r.get("error") or ""
            c["wall-clock (runner watchdog)" if r.get("wall_clock_stub") else
              "no final answer after 25 steps" if "no final answer" in e or r.get("out_of_steps") else
              "final query timed out" if "timed out" in e or "timeout" in e.lower() else
              "LLM / infrastructure error" if e.startswith("LLMError") else
              (re.findall(r"\b([A-Z]\w*(?:Error|Exception))\b", e) or [e.split(":")[0][:60] or "no number"])[0]] += 1
    return c


def main():
    L, M = ["# Written by hard2/analysis_h2.py (PROTOCOL_HARD2.md); right: within 0.001 of the reference"], []
    recs = {a: [load(f"qwen38-27b-ilaas-h2set-{a}{k}", p) for k in RUNS] for a, p in ARMS.items()}
    right = {a: means(rs, "right") for a, rs in recs.items()}
    wrong = {a: means(rs, "wrong") for a, rs in recs.items()}
    L.append("\n## Shares by arm (mean over the three runs; each run)")
    for a in ARMS:
        per = [np.mean([outcome(r) == "right" for r in rs.values()]) for rs in recs[a]]
        perw = [np.mean([outcome(r) == "wrong" for r in rs.values()]) for rs in recs[a]]
        secs = np.mean([r.get("seconds", 0) for rs in recs[a] for r in rs.values()])
        L.append(f"{a.upper()}: right {np.mean(list(right[a].values())):.3f} (runs {', '.join(f'{x:.3f}' for x in per)}); "
                 f"wrong numbers {np.mean(list(wrong[a].values())):.3f} (runs {', '.join(f'{x:.3f}' for x in perw)}); "
                 f"no answer {1 - np.mean(list(right[a].values())) - np.mean(list(wrong[a].values())):.3f}; "
                 f"mean seconds per question {secs:.0f}")
        M += [macro(f"{a} right", f"{np.mean(list(right[a].values())):.3f}"),
              macro(f"{a} wrong", f"{np.mean(list(wrong[a].values())):.3f}")]
    p1, p2 = boot(right["n"], right["s"]), boot(wrong["n"], wrong["s"])
    v1, v2 = verdict_right(p1), verdict_wrong(p2)
    loss = v1[0] == "loss" or (v1[0] != "gain" and v2[0] == "loss")
    L += ["\n## Primary readings, N minus S",
          f"Primary 1, share right: {fmt(p1)}. Reading: {v1[1]}.",
          f"Primary 2, share of wrong numbers: {fmt(p2)}. Reading: {v2[1]}.",
          f"H1 (a loss if Primary 1 is a loss, or if Primary 1 is not a gain and Primary 2 is a loss): "
          f"{'LOSS' if loss else 'not a loss'}."]
    for name, r, v in (("p one", p1, v1), ("p two", p2, v2)):
        M += [macro(f"{name} diff", f"{r['point']:+.3f}"), macro(f"{name} lo", f"{r['t95'][0]:+.3f}"),
              macro(f"{name} hi", f"{r['t95'][1]:+.3f}"), macro(f"{name} qlo", f"{r['q95'][0]:+.3f}"),
              macro(f"{name} qhi", f"{r['q95'][1]:+.3f}"), macro(f"{name} verdict", v[1])]
    M.append(macro("h one loss", "yes" if loss else "no"))
    L.append("\n## Secondary readings")
    for name, a, b in (("N minus P", "n", "p"),):
        r1, r2 = boot(right[a], right[b]), boot(wrong[a], wrong[b])
        L += [f"{name}, share right: {fmt(r1)}", f"{name}, share of wrong numbers: {fmt(r2)}"]
        M += [macro("np right diff", f"{r1['point']:+.3f}"), macro("np wrong diff", f"{r2['point']:+.3f}")]
    for k, tag in enumerate(RUNS):
        one = lambda a, kind: means([recs[a][k]], kind)
        r1, r2 = boot(one("n", "right"), one("s", "right")), boot(one("n", "wrong"), one("s", "wrong"))
        L += [f"Run {k + 1} alone, N minus S, share right: {fmt(r1)}",
              f"Run {k + 1} alone, N minus S, share of wrong numbers: {fmt(r2)}"]
        M += [macro(f"run {'one two three'.split()[k]} right diff", f"{r1['point']:+.3f}")]
    L.append("Templates grouped by whether the reference program is answered by the lifted solvers: "
             + GROUPS_NOTE)
    L.append("Where the missing answers come from (records of the three runs):")
    for a in ARMS:
        L.append(f"  {a.upper()}: {dict(causes(recs[a]).most_common())}")
    L.append("Right answers from programs that are wrong on altered copies of the tables: " + LUCK_NOTE)
    L.append("\n## Arm NL (descriptive, no reading is registered for it)")
    for name, a, b in (("NL minus S", "nl", "s"), ("N minus NL", "n", "nl")):
        L += [f"{name}, share right: {fmt(boot(right[a], right[b]))}",
              f"{name}, share of wrong numbers: {fmt(boot(wrong[a], wrong[b]))}"]
    L.append("\n## Arm N on H1-H20, NOT BLIND (the revisions were made after reading these failures); analysed apart")
    nb = [load(f"qwen38-27b-ilaas-h1set-n-notblind{k}", "S2") for k in RUNS]
    first = {a: [load(f"qwen38-27b-ilaas-a18-{a}{k}", p) for k in ("", "-rep2", "-rep3")]
             for a, p in (("qg", "S2"), ("s1e", "S1"))}
    for name, rs in (("N, new engine and syntax", nb), ("first set QG (published)", first["qg"]),
                     ("first set S1E (published)", first["s1e"])):
        L.append(f"{name}: right {np.mean(list(means(rs, 'right').values())):.3f}, "
                 f"wrong numbers {np.mean(list(means(rs, 'wrong').values())):.3f}")
    r1 = boot(means(nb, "right"), means(first["s1e"], "right"))
    r2 = boot(means(nb, "wrong"), means(first["s1e"], "wrong"))
    L += [f"N (not blind) minus first-set S1E, share right: {fmt(r1)}",
          f"N (not blind) minus first-set S1E, share of wrong numbers: {fmt(r2)}"]
    M += [macro("nb right", f"{np.mean(list(means(nb, 'right').values())):.3f}"),
          macro("nb right diff", f"{r1['point']:+.3f}"), macro("nb wrong diff", f"{r2['point']:+.3f}")]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.txt").write_text("\n".join(L) + "\n")
    (OUT / "macros.tex").write_text("% Written by hard2/analysis_h2.py\n" + "\n".join(M) + "\n")
    print("\n".join(L))


GROUPS_NOTE = "dropped (PROTOCOL_HARD2.md, decision 2 of 2026-12-30: no reference program exists for H21-H40)."
LUCK_NOTE = "not computed here; a reading done later, as PROTOCOL_HARD2.md says."

if __name__ == "__main__":
    check_first_set() if "--check-first-set" in sys.argv else main()
