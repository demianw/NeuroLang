"""Runs one command holding the experiment's NeuroLang lock ($B/nl.lock, the lock of lucha/h4l_cell.py), so that it
never runs beside a NeuroLang question process of the lanes (not frozen).   python lucha/h4l_nl_locked.py CMD..."""
import fcntl
import subprocess
import sys
import time
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1].parents[3] / "nl.lock"   # as h4l_cell.py: PQ.parents[3]
with open(LOCK, "a") as lock:
    t0 = time.time()
    fcntl.flock(lock, fcntl.LOCK_EX)
    print(f"nl.lock taken after {time.time() - t0:.0f} s", flush=True)
    rc = subprocess.call(sys.argv[1:])
sys.exit(rc)
