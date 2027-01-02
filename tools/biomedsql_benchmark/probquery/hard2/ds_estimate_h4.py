"""PROTOCOL_HARD2_V4.md: the cost estimate of the DeepSeek runs from Qwen's token counts, with no model call.

    python hard2/ds_estimate_h4.py OUT.txt

Per arm, the mean input and output tokens per question of Qwen's records, from two sources: the first set (H1-H20,
amendment 18: N with the guidance, results/qwen38-27b-ilaas-a18-qg*/S2.jsonl; S, results/qwen38-27b-ilaas-a18-s1e*/
S1.jsonl; three runs each) and the templates of this experiment (H21-H40 development questions: N, the three runs of
amendment 22, results/hard2/v4/qwen_h2_dev/a22-e*-dev_S2.jsonl; S, the 9 records of V2's development lane,
results/hard2/v4/qwen_h2_dev/v2-h2set-s-dev_S1.jsonl). The estimate takes, per arm, the larger of the two means, times
160 questions (120 scored + 40 development) for arms N and S, at the price of the pinned host (deepinfra/fp8, the price
billed; OpenRouter's endpoint list of 2027-01-02) and at OpenRouter's list price for the model; cached input priced as
input (an upper bound).
"""
import glob
import json
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
PRICES = {"deepinfra/fp8, the pinned host ($0.098 / $0.294)": (0.098, 0.294), "OpenRouter list ($0.15 / $0.60)": (0.15, 0.60)}
ARMS = {"N": {"H1-H20": "results/qwen38-27b-ilaas-a18-qg*/S2.jsonl", "H21-H40": "results/hard2/v4/qwen_h2_dev/a22-e*-dev_S2.jsonl"},
        "S": {"H1-H20": "results/qwen38-27b-ilaas-a18-s1e*/S1.jsonl", "H21-H40": "results/hard2/v4/qwen_h2_dev/v2-h2set-s-dev_S1.jsonl"}}
QUESTIONS = 160


def main(out):
    L = ["# Written by hard2/ds_estimate_h4.py", "",
         "arm | templates | Qwen records | mean input tokens / question | mean output tokens / question | "
         "replies cut at max_tokens"]
    tot = [0.0, 0.0]
    for arm, sources in ARMS.items():
        best = [0.0, 0.0]
        for part, pat in sources.items():
            recs = [json.loads(l) for f in sorted(glob.glob(str(PQ / pat))) for l in open(f)]
            recs = [r for r in recs if (r.get("usage") or {}).get("calls")]
            i = sum(r["usage"]["input"] for r in recs) / len(recs)
            o = sum(r["usage"]["output"] for r in recs) / len(recs)
            L.append(f"{arm} | {part} | {len(recs)} | {i:.0f} | {o:.0f} | {sum(r['usage'].get('truncated', 0) for r in recs)}")
            best = [max(best[0], i), max(best[1], o)]
        tot[0] += best[0] * QUESTIONS
        tot[1] += best[1] * QUESTIONS
    L += ["", f"DeepSeek, arms N and S, {QUESTIONS} questions each, the larger mean per arm: {tot[0] / 1e6:.1f} M input, {tot[1] / 1e6:.2f} M output",
          "price | USD | of which the 40 development questions"]
    for name, (pi, po) in PRICES.items():
        usd = (tot[0] * pi + tot[1] * po) / 1e6
        L.append(f"{name} | {usd:.2f} | {usd * 40 / QUESTIONS:.2f}")
    text = "\n".join(L) + "\n"
    print(text, end="")
    open(out, "w").write(text)


if __name__ == "__main__":
    main(sys.argv[1])
