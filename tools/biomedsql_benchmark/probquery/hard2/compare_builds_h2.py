"""Side by side, with no model call: the engine check (hard2/replay_master_h2.py) and the forms check (hard2/forms_h2.py)
of several builds, against the first one named (master).

    python hard2/compare_builds_h2.py OUT.txt NAME=REPLAY.jsonl,FORMS.jsonl ...
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from forms_h2 import declined, load  # noqa: E402


def right(a, g):
    return a is not None and abs(a - g) <= 1e-3


def forms_kind(r):
    if not r.get("text"):
        return "rewrite failed"
    L = r["lifted"]
    if L["answer"] is not None:
        return "lifted"
    if not declined(L["error"]):
        return "other error"
    D = r["default"]
    if D["answer"] is not None:
        return "declined, default answers"
    if "memory cap" in D["error"] or "time limit" in D["error"]:
        return "declined, over the caps"
    return "declined, default error"


def main(out, specs):
    builds = []
    for s in specs:
        name, files = s.split("=", 1)
        rp, fp = files.split(",")
        builds.append((name, [json.loads(l) for l in open(rp)], load(fp)))
    L = [f"# Written by hard2/compare_builds_h2.py: {', '.join(b[0] for b in builds)}", ""]
    base = builds[0][0]

    L.append("## Engine check (888 programs, both settings: 204 NeuroLang reference programs of H1-H20 and 240 stored agent programs (172 of H1-H20, 68 of H21-H40), each in two settings; H21-H40 has no NeuroLang reference program)")
    L.append("build | programs | right | WRONG NUMBER | no answer | right on " + base + ", not here")
    keyed = {n: {(r["setting"], r["source"], r["id"], r["text"]): r for r in rp} for n, rp, _ in builds}
    wrongs, losts = [], []
    for n, rp, _ in builds:
        c = Counter()
        for k, r in keyed[n].items():
            kind = ("right" if right(r["answer"], r["gold"]) else "wrong") if r["answer"] is not None else "none"
            c[kind] += 1
            if kind == "wrong":
                wrongs.append((n, r))
            m = keyed[base].get(k)
            if n != base and kind != "right" and m and right(m["answer"], m["gold"]):
                c["lost"] += 1
                losts.append((n, r, m))
        L.append(f"{n} | {len(rp)} | {c['right']} | {c['wrong']} | {c['none']} | {c['lost'] if n != base else '-'}")
    L.append(f"\nWRONG NUMBERS: {len(wrongs)}")
    for n, r in wrongs:
        L += [f"  {n} {r['setting']} {r['source']} {r['id']}: {r['answer']:.6f}, reference {r['gold']:.6f}",
              "    " + r["text"].replace("\n", "\n    ")]
    L.append(f"\nRight on {base}, not right here: {len(losts)}")
    for n, r, m in losts:
        L += [f"  {n} {r['setting']} {r['source']} {r['id']}: {r['error'][:150]} ({r['seconds']} s; {base} {m['seconds']} s)",
              "    " + r["text"].replace("\n", "\n    ")]
    L.append("\nPrograms not answered right, or slower than 30 s, on any build (engine check):")
    for k in sorted(keyed[base]):
        rows = [(n, keyed[n].get(k)) for n, _, _ in builds]
        if any(r and (not right(r["answer"], r["gold"]) or r["seconds"] > 30) for _, r in rows):
            L.append(f"  {k[0]} {k[1]} {k[2]}: " + "; ".join(
                f"{n} {'right' if right(r['answer'], r['gold']) else (r['error'][:60] or 'wrong')} {r['seconds']} s"
                for n, r in rows if r))

    L.append("\n## Forms check (885 agent programs on H21-H40)")
    kinds = ["lifted", "declined, default answers", "declined, over the caps", "declined, default error",
             "other error", "rewrite failed"]
    fk = {n: {(r["id"], r["text"]): r for r in fr} for n, _, fr in builds}
    by = {n: defaultdict(Counter) for n in fk}
    for n in fk:
        for r in fk[n].values():
            by[n][r["template"]][forms_kind(r)] += 1
    L.append("template | " + " | ".join(f"{n}: " + " / ".join(kinds[:3]) for n in fk))
    for t in sorted({t for n in by for t in by[n]}, key=lambda s: int(s[1:])):
        L.append(f"{t} | " + " | ".join(" / ".join(str(by[n][t][k]) for k in kinds[:3]) for n in fk))
    L.append("all | " + " | ".join(" / ".join(str(sum(by[n][t][k] for t in by[n])) for k in kinds[:3]) for n in fk))
    L.append("other outcomes (default error / other error / rewrite failed): " + "; ".join(
        f"{n} " + " / ".join(str(sum(by[n][t][k] for t in by[n])) for k in kinds[3:]) for n in fk))
    L.append("\nForms programs declined by the lifted solvers that are over the caps, fail, or take more than 30 s or"
             " 4 GB with the default solvers on any build (time s, peak GB, outcome per build):")
    for k in sorted(fk[base], key=lambda k: (int(k[0].split("-")[0][1:]), k)):
        rows = [(n, fk[n].get(k)) for n in fk]
        def bad(r):
            if r and r.get("text") and ("time limit" in r["lifted"]["error"] or "memory cap" in r["lifted"]["error"]):
                return True
            return r and "default" in r and (r["default"]["answer"] is None or r["default"]["seconds"] > 30
                                             or r["default"]["peak_gb"] > 4)
        if any(bad(r) for _, r in rows):
            L.append(f"  {k[0]} ({rows[0][1]['source']}): " + "; ".join(
                f"{n} " + (f"{r['default']['seconds']} s {r['default']['peak_gb']} GB "
                           + (f"{r['default']['answer']:.6f}" if r['default']['answer'] is not None
                              else r['default']['error'][:60])
                           if "default" in r else f"lifted setting: {r['lifted']['error'][:40]} {r['lifted']['seconds']} s "
                           f"{r['lifted']['peak_gb']} GB") for n, r in rows if r))
            L.append("    " + k[1].replace("\n", "\n    "))
    L.append("\nForms programs whose answers differ by more than 1e-6 between builds or between the two solver settings"
             " (no reference exists for these programs; a difference means one of the numbers is wrong):")
    nd = 0
    for k in fk[base]:
        vals = []
        for n in fk:
            r = fk[n].get(k)
            for s in ("lifted", "default"):
                if r and s in r and r[s]["answer"] is not None:
                    vals.append((f"{n} {s}", r[s]["answer"]))
        if vals and max(v for _, v in vals) - min(v for _, v in vals) > 1e-6:
            nd += 1
            L += [f"  {k[0]}: " + "; ".join(f"{a} {v:.8f}" for a, v in vals), "    " + k[1].replace("\n", "\n    ")]
    L.append(f"  differences: {nd}")
    Path(out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
