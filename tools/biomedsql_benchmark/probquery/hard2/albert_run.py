"""Harness shake-down (hard2/albert_h4.py): hard2/h3_run.py with the Albert client (generic client name) set first.

    PQ_MODEL=deepseek-v4-flash-0731 PQ_QUERY_LIMIT_MB=16000 ... python hard2/albert_run.py S1|S2 [run.py options]
"""
import runpy
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "n5"), str(PQ / "hard2")]
import albert_h4  # noqa: E402

albert_h4.apply()
import query_limits  # noqa: E402

query_limits.apply()
sys.argv[0] = str(PQ / "hard2" / "h2_run.py")
runpy.run_path(sys.argv[0], run_name="__main__")
