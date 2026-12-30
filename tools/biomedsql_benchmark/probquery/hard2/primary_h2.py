"""PROTOCOL_HARD2_V2.md: the two primary readings (N minus S) from the functions of hard2/analysis_h2.py, without arm P.

    python hard2/primary_h2.py      # results/hard2/primary.txt

Same records, draws, seed and verdict tables as hard2/analysis_h2.py, which prints the same two lines once arm P is in.
Also counts, per arm, the records whose final query hit the time limit and the watchdog stubs.
"""
import analysis_h2 as A


def timeouts(runs):
    t = w = 0
    for recs in runs:
        for r in recs.values():
            if r.get("wall_clock_stub"):
                w += 1
            elif r.get("answer") is None and "timed out" in (r.get("error") or ""):
                t += 1
    return t, w


def main():
    arms = {a: p for a, p in A.ARMS.items() if a != "p"}
    recs = {a: [A.load(f"qwen38-27b-ilaas-h2set-{a}{k}", p) for k in A.RUNS] for a, p in arms.items()}
    nb = [A.load(f"qwen38-27b-ilaas-h1set-n-notblind{k}", "S2") for k in A.RUNS]
    right = {a: A.means(rs, "right") for a, rs in recs.items()}
    wrong = {a: A.means(rs, "wrong") for a, rs in recs.items()}
    p1, p2 = A.boot(right["n"], right["s"]), A.boot(wrong["n"], wrong["s"])
    v1, v2 = A.verdict_right(p1), A.verdict_wrong(p2)
    loss = v1[0] == "loss" or (v1[0] != "gain" and v2[0] == "loss")
    L = ["# Written by hard2/primary_h2.py (PROTOCOL_HARD2_V2.md): primary readings, N minus S, without arm P",
         f"Primary 1, share right: {A.fmt(p1)}. Reading: {v1[1]}.",
         f"Primary 2, share of wrong numbers: {A.fmt(p2)}. Reading: {v2[1]}.",
         f"H1 (a loss if Primary 1 is a loss, or if Primary 1 is not a gain and Primary 2 is a loss): "
         f"{'LOSS' if loss else 'not a loss'}.", "", "Shares (mean over the three runs):"]
    for a in arms:
        L.append(f"{a.upper()}: right {sum(right[a].values()) / 120:.3f}, wrong numbers {sum(wrong[a].values()) / 120:.3f}")
    L.append("\nTime limits (records of the three runs): final query timed out / runner watchdog")
    for a, rs in list(recs.items()) + [("nb", nb)]:
        t, w = timeouts(rs)
        L.append(f"{a.upper()}: {t} / {w}")
    L.append("\nWhere the missing answers come from:")
    for a, rs in list(recs.items()) + [("nb", nb)]:
        L.append(f"  {a.upper()}: {dict(A.causes(rs).most_common())}")
    A.OUT.mkdir(parents=True, exist_ok=True)
    (A.OUT / "primary.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
