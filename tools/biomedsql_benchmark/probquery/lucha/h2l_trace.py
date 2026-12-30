"""Diagnosis of a memory limit reached on a development question (no scored call).

    python lucha/h2l_trace.py QID LOG          # from probquery/, with the environment of arm n (as hard2/cell.py sets it)

Asks the development question QID once, as arm N does (hard2/h2_run.py S2 --dev --ids QID), with results under the tag
qwen38-27b-ilaas-h2set-n-trace (never the protocol's files). Every program the agent checks, runs or answers with, and the
final evaluation, is written to LOG with the time and the physical footprint before and after. A thread logs the
footprint of this process and of its children every 2 s and ends the whole process group when one passes 24 GB.
"""
import ctypes
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "hard2"), str(PQ / "n5")]
QID, LOG = sys.argv[1], open(sys.argv[2], "a", buffering=1)
CAP = 24 * 2 ** 30
libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


def footprint(pid):
    info = (ctypes.c_uint64 * 64)()
    return info[9] if libproc.proc_pid_rusage(pid, 2, info) == 0 else 0


def log(kind, **kw):
    LOG.write(json.dumps({"t": round(time.time(), 2), "kind": kind,
                          "footprint_gb": round(footprint(os.getpid()) / 2 ** 30, 2), **kw}) + "\n")


def watch():
    import psutil
    me = psutil.Process()
    while True:
        procs = [me] + me.children(recursive=True)
        feet = {p.pid: footprint(p.pid) for p in procs}
        top = max(feet, key=feet.get)
        LOG.write(json.dumps({"t": round(time.time(), 2), "kind": "mem", "pid": top, "main": top == me.pid,
                              "footprint_gb": round(feet[top] / 2 ** 30, 2)}) + "\n")
        if feet[top] > CAP:
            LOG.write(json.dumps({"t": round(time.time(), 2), "kind": "CAP", "pid": top, "main": top == me.pid}) + "\n")
            LOG.flush()
            for p in procs[1:]:
                try:
                    p.kill()
                except Exception:
                    pass
            os._exit(9)
        time.sleep(2)


import h2_run  # noqa: E402,F401  (the guidance rewriting of arms N and NL)
import datalog_agent  # noqa: E402
from neurolang_apps.utils.llm import agent as A  # noqa: E402

for name in ("check_query", "run_preview"):
    original = getattr(A, name)

    def wrapped(*args, _original=original, _name=name, **kwargs):
        log(f"{_name} start", program=args[1])
        t0 = time.time()
        out = _original(*args, **kwargs)
        log(f"{_name} end", seconds=round(time.time() - t0, 2),
            ok=getattr(out, "ok", None), text=str(getattr(out, "message", "") or getattr(out, "text", ""))[:500])
        return out
    setattr(A, name, wrapped)

evaluate = datalog_agent.DatalogArm.evaluate


def traced_evaluate(self, query):
    log("final evaluate start", program=query)
    t0 = time.time()
    out = evaluate(self, query)
    log("final evaluate end", seconds=round(time.time() - t0, 2), out=str(out)[:300])
    return out


datalog_agent.DatalogArm.evaluate = traced_evaluate
threading.Thread(target=watch, daemon=True).start()
log("start", qid=QID)
sys.argv = ["run.py", "S2", "--dev", "--ids", QID, "--no-lock", "--max-usd", "1e9"]
import run  # noqa: E402

run.main()
log("end")
