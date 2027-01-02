"""PROTOCOL_HARD2_V4.md: the DeepSeek secondary reading, N minus S, paired by question, one run.

    python hard2/secondary_ds_h4.py      # results/hard2/secondary_deepseek.txt

The functions of hard2/analysis_h2.py (the same outcome definitions, draws, seed, margin and verdict tables as the
primary readings) on DeepSeek's one run of arms N and S (results/<deepseek_h4.TAG>-n/S2.jsonl, -s/S1.jsonl).
Also per arm: the stops by the per-query limit, the replies cut at max_tokens, the hosts and the cost.
"""
import analysis_h2 as A
import deepseek_h4 as DS


def main():
    recs = {a: [A.load(f"{DS.TAG}-{a}", p)] for a, p in (("n", "S2"), ("s", "S1"))}
    right = {a: A.means(rs, "right") for a, rs in recs.items()}
    wrong = {a: A.means(rs, "wrong") for a, rs in recs.items()}
    p1, p2 = A.boot(right["n"], right["s"]), A.boot(wrong["n"], wrong["s"])
    v1, v2 = A.verdict_right(p1), A.verdict_wrong(p2)
    L = [f"# Written by hard2/secondary_ds_h4.py (PROTOCOL_HARD2_V4.md): DeepSeek ({DS.MODEL}), N minus S, one run",
         f"Share right: {A.fmt(p1)}. Reading: {v1[1]}.",
         f"Share of wrong numbers: {A.fmt(p2)}. Reading: {v2[1]}.", ""]
    for a, rs in recs.items():
        r = list(rs[0].values())
        lim = [x.get("limits") or {} for x in r]
        L.append(f"{a.upper()}: right {sum(right[a].values()) / 120:.3f}, wrong numbers {sum(wrong[a].values()) / 120:.3f}, "
                 f"memory stops {sum(d.get('memory', 0) for d in lim)}, time stops {sum(d.get('time', 0) for d in lim)}, "
                 f"replies cut {sum((x.get('usage') or {}).get('truncated', 0) for x in r)}, "
                 f"hosts {sorted({str(h) for x in r for h in (x.get('usage') or {}).get('hosts', [])})}, "
                 f"cost {sum((x.get('usage') or {}).get('cost') or 0 for x in r):.4f} USD")
    L.append(f"Where the missing answers come from: " + "; ".join(f"{a.upper()} {dict(A.causes(rs).most_common())}"
                                                                 for a, rs in recs.items()))
    A.OUT.mkdir(parents=True, exist_ok=True)
    (A.OUT / "secondary_deepseek.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
