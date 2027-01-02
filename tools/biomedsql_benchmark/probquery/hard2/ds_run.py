"""PROTOCOL_HARD2_V4.md: hard2/h3_run.py (hard2/h2_run.py with the per-query limit) for the DeepSeek runs.

    PQ_MODEL=deepseek/... PQ_QUERY_LIMIT_MB=16000 ... python hard2/ds_run.py S1|S2 [run.py's options]

The client is changed by hard2/deepseek_h4.apply() (one host, fixed reasoning, a seed, a generic client name, the
spending cap and its ledger) before the arms' modules import it; then the per-query limit; then hard2/h2_run.py.
"""
import runpy
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "n5"), str(PQ / "hard2")]
import deepseek_h4  # noqa: E402

deepseek_h4.apply()
import query_limits  # noqa: E402

query_limits.apply()
sys.argv[0] = str(PQ / "hard2" / "h2_run.py")
runpy.run_path(sys.argv[0], run_name="__main__")
