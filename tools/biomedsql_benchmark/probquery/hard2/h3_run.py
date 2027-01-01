"""PROPOSAL (PROTOCOL_HARD2_V3_DRAFT.md, not frozen): hard2/h2_run.py with the memory limit of hard2/query_limits.py.

    PQ_QUERY_LIMIT_MB=16000 PQ_SET=hard2 PQ_MESH=E ... python hard2/h3_run.py S1|S2|S3 [run.py's options]

Without PQ_QUERY_LIMIT_MB it is hard2/h2_run.py, unchanged.
"""
import runpy
import sys
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "n5"), str(PQ / "hard2")]
import query_limits  # noqa: E402

query_limits.apply()
sys.argv[0] = str(PQ / "hard2" / "h2_run.py")
runpy.run_path(sys.argv[0], run_name="__main__")
