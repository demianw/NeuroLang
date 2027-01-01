"""PROPOSAL (PROTOCOL_HARD2_V3_DRAFT.md, not frozen): one memory limit per query for both languages, off unless set.

    PQ_QUERY_LIMIT_MB=16000 python hard2/h3_run.py ...     # h2_run.py with the limit; unset: exactly h2_run.py

PQ_QUERY_LIMIT_MB, read here only, is the limit in MB; unset or 0 leaves today's behaviour. The frozen files (run.py,
arms.py, datalog_agent.py, sql_agent.py, hard2/h2_run.py) are not changed: apply() wraps their functions.
- NeuroLang, tool queries: the agent's query cap (query_memory_mb, 30,000 MB today) becomes the limit, measured as
  today by neurolang_apps' in_child (ri_phys_footprint of the forked child: without the loaded tables it shares).
- NeuroLang, final query: datalog_agent.DatalogArm.evaluate (in-process today, 300 s alarm, no memory cap) runs in a
  child with the same cap; stopped, its record has the error "memory limit (N MB)" or "time limit (300 s)".
- SQL: DuckDB's memory_limit is the limit, and the process is watched during each query (ri_phys_footprint, each
  0.25 s); above the limit the query is interrupted and returns "Error: memory limit (N MB).". 300 s as today.
- Both languages: each record gets "limits": {"memory": n, "time": n}, the queries of the question (tool and final)
  stopped by the memory limit or the time limit.
"""
import ctypes
import os
import sys
import threading

STOPS = {"memory": 0, "time": 0}


def limit_mb():
    """The limit in MB, or 0 (off). The one place that reads it."""
    return float(os.environ.get("PQ_QUERY_LIMIT_MB") or 0)


def footprint_mb(pid):
    info = (ctypes.c_uint64 * 64)()
    if sys.platform == "darwin" and ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(pid, 2, info) == 0:
        return info[9] / 2 ** 20
    with open(f"/proc/{pid}/status") as f:
        return next(int(l.split()[1]) for l in f if l.startswith("VmRSS:")) / 1024


def counted(in_child, validation):
    def wrapper(function, timeout, memory_mb):
        try:
            return in_child(function, timeout, memory_mb)
        except validation.QueryTooLarge:
            STOPS["memory"] += 1
            raise
        except validation.QueryTimeout:
            STOPS["time"] += 1
            raise
    return wrapper


def with_limits(run):
    def wrapper(*args, **kwargs):
        STOPS.update(memory=0, time=0)
        rec = run(*args, **kwargs)
        return {**rec, "limits": dict(STOPS)}
    return wrapper


def apply_datalog(mb):
    import dataclasses

    import neurolang_apps
    from neurolang_apps.utils.llm import agent, validation

    import datalog_agent as D
    if not neurolang_apps.BLAS_FORK_SAFE:
        raise SystemExit("PQ_QUERY_LIMIT_MB needs forked children: set VECLIB_MAXIMUM_THREADS=1 before numpy loads")
    plain = validation.in_child
    validation.in_child = agent.in_child = counted(plain, validation)
    init, evaluate = D.DatalogArm.__init__, D.DatalogArm.evaluate

    def __init__(self):
        init(self)
        self.config = dataclasses.replace(self.config, query_memory_mb=mb)

    def evaluate_limited(self, query):
        try:
            r = plain(lambda: evaluate(self, query), D.QUERY_TIMEOUT + 30, mb)
        except validation.QueryTooLarge:
            r = {"error": f"memory limit ({mb:.0f} MB)"}
        except validation.QueryTimeout:
            r = {"error": "the final query timed out"}
        if r.get("error", "").startswith("memory limit"):
            STOPS["memory"] += 1
        elif r.get("error") == "the final query timed out":
            STOPS["time"] += 1
            r = {**r, "error": f"time limit ({D.QUERY_TIMEOUT} s)"}
        return r

    D.DatalogArm.__init__, D.DatalogArm.evaluate = __init__, evaluate_limited
    D.DatalogArm.run = with_limits(D.DatalogArm.run)


def apply_sql(mb):
    import sql_agent as S
    locks, run_query = S.lock_statements, S.Database.run
    S.lock_statements = lambda: [f"SET memory_limit = '{mb:.0f}MB'"] + locks()

    def run_limited(self, query):
        over, done = threading.Event(), threading.Event()

        def watch():
            while not done.wait(0.25):
                if footprint_mb(os.getpid()) > mb:
                    over.set()
                    self.con.interrupt()
                    return
        threading.Thread(target=watch, daemon=True).start()
        try:
            res = run_query(self, query)
        finally:
            done.set()
        if over.is_set() or res.startswith("Error: Out of Memory"):
            STOPS["memory"] += 1
            return f"Error: memory limit ({mb:.0f} MB)."
        if res.startswith(f"Error: the query took more than {S.QUERY_TIMEOUT} s"):
            STOPS["time"] += 1
        return res

    S.Database.run = run_limited
    S.run = with_limits(S.run)


def apply():
    """With PQ_QUERY_LIMIT_MB set, the limit in both arms' code; else nothing."""
    mb = limit_mb()
    if mb:
        apply_datalog(mb)
        apply_sql(mb)
    return mb
