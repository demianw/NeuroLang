"""Time and memory of the SQL queries that agents ran, with no model call, to choose one memory limit for both languages.

    python hard2/sql_mem_h2.py OUT.jsonl STORED.jsonl ...      # then: python hard2/sql_mem_h2.py report OUT.jsonl

Every distinct SQL text of the STORED records (run_sql calls and final queries) runs once on the arms' database
(sql_agent.Database: DuckDB in memory, 4 threads, views over the parquet tables), in a fresh Python process of its own
(a fork of a process with DuckDB's threads deadlocks), stopped at 30 GB resident or at the arms' 300 s. Recorded:
seconds (with the start of the process, about a second), peak resident size and peak footprint of the process
(libproc, each 0.1 s), and whether it ran or the error. With PQ_QUERY_LIMIT_MB set, each process runs with the SQL
limit of hard2/query_limits.py.
"""
import ctypes
import json
import os
import sys
import time
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ)]
CAP_GB, SECONDS = 30.0, 300.0


def texts(stored):
    seen, out = set(), []
    for f in stored:
        for r in map(json.loads, open(f)):
            qs = [(s.get("arguments") or {}).get("query") for s in r.get("log") or [] if s.get("tool") == "run_sql"]
            for q in qs + [r.get("final_query")]:
                if q and q not in seen:
                    seen.add(q)
                    out.append({"id": r["id"], "source": Path(f).parent.name, "text": q,
                                "final": q == r.get("final_query")})
    return out


CHILD = r"""
import json, sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/hard2"]
import query_limits
if query_limits.limit_mb():
    query_limits.apply_sql(query_limits.limit_mb())
from sql_agent import Database
res = Database().run(sys.stdin.read())
print(json.dumps({"ok": not res.startswith("Error"), "error": res[:200] if res.startswith("Error") else ""}))
"""


def run(out_path, stored):
    import subprocess
    lib, info = ctypes.CDLL("/usr/lib/libproc.dylib"), (ctypes.c_uint64 * 64)()
    done = {r["text"] for r in map(json.loads, open(out_path))} if Path(out_path).exists() else set()
    with open(out_path, "a") as out:
        for it in texts(stored):
            if it["text"] in done:
                continue
            t0 = time.time()
            p = subprocess.Popen([sys.executable, "-W", "ignore", "-c", CHILD, str(PQ)], stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            p.stdin.write(it["text"])
            p.stdin.close()
            rss = fp = 0.0
            why = None
            while p.poll() is None:
                if lib.proc_pid_rusage(p.pid, 2, info) == 0:
                    rss, fp = max(rss, info[8] / 2 ** 30), max(fp, info[9] / 2 ** 30)
                if rss > CAP_GB or time.time() - t0 > SECONDS + 10:
                    why = "memory cap (30 GB resident)" if rss > CAP_GB else "time limit (300 s)"
                    p.kill()
                    p.wait()
                    break
                time.sleep(0.1)
            data = p.stdout.read().strip().splitlines()
            try:
                # the last line may follow DuckDB's progress bar on the same line
                msg = {"ok": False, "error": why} if why else json.loads(data[-1][data[-1].rindex('{"ok"'):])
            except (IndexError, ValueError):  # no record written: the process died
                msg = {"ok": False, "error": "died"}
            out.write(json.dumps({**it, **msg, "seconds": round(time.time() - t0, 2), "peak_rss_gb": round(rss, 3),
                                  "peak_gb": round(fp, 3)}) + "\n")
            out.flush()


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def report(path):
    recs = [json.loads(l) for l in open(path)]
    ok = [r for r in recs if r["ok"]]
    lines = [f"# Written by hard2/sql_mem_h2.py report {Path(path).name}",
             f"SQL texts: {len(recs)}; ran: {len(ok)}; final queries: {sum(r['final'] for r in recs)}",
             "quantile | seconds | peak resident GB | peak footprint GB   (texts that ran)"]
    for p in (0.5, 0.9, 0.99, 1.0):
        lines.append(f"{p} | {q([r['seconds'] for r in ok], p):.2f} | {q([r['peak_rss_gb'] for r in ok], p):.3f} | "
                     f"{q([r['peak_gb'] for r in ok], p):.3f}")
    caps = [r for r in recs if r["error"] and ("cap" in r["error"] or "time limit" in r["error"])]
    lines.append(f"over the caps (30 GB resident, 300 s): {len(caps)}")
    lines += [f"  {r['id']}: {r['error']} {r['seconds']} s, peak resident {r['peak_rss_gb']} GB" for r in caps]
    Path(path).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    report(sys.argv[2]) if sys.argv[1] == "report" else run(sys.argv[1], sys.argv[2:])
