"""PROTOCOL_HARD2.md: tokens per minute that one client sends to ILAAS, from the records of the development runs of
24 December on these templates (no model call). With the token limit that ILAAS reports (hard2/ilaas_burst.py), it gives
the number of clients that can run at once.

    python hard2/tokens_h2.py FILE.jsonl ...      # writes results/hard2/tokens.txt
"""
import json
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
lines = ["# Written by hard2/tokens_h2.py: tokens (input + output) per minute of wall clock, one client"]
for f in sys.argv[1:]:
    rs = [json.loads(l) for l in open(f)]
    tok = sum(r["usage"]["input"] + r["usage"]["output"] for r in rs)
    sec = sum(r["seconds"] for r in rs)
    peak = max((r["usage"]["input"] + r["usage"]["output"]) / max(r["usage"].get("model_seconds") or r["seconds"], 1) * 60
               for r in rs)
    lines.append(f"{Path(f).parent.parent.name if Path(f).parent.name == 'dev' else Path(f).parent.name}: {len(rs)} records, "
                 f"{tok / sec * 60:,.0f} tokens per minute on average; at most {peak:,.0f} per minute of model time "
                 f"in one question")
(PQ / "results" / "hard2" / "tokens.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
