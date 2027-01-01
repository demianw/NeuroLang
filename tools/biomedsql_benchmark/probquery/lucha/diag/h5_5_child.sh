cd /private/tmp/nl_hard2_m6/code/tools/biomedsql_benchmark/probquery
/private/tmp/nl_hard2_m6/venv/bin/python -c '
import json, sys, ctypes, threading, os, time
sys.path[:0] = [".", "hard2"]
import query_limits
query_limits.apply_sql(query_limits.limit_mb())
from sql_agent import Database
lib = ctypes.CDLL("/usr/lib/libproc.dylib"); info = (ctypes.c_uint64 * 64)(); peak = [0, 0]
def w():
    while True:
        lib.proc_pid_rusage(os.getpid(), 2, info); peak[0] = max(peak[0], info[8] / 2**30); peak[1] = max(peak[1], info[9] / 2**30); time.sleep(0.5)
threading.Thread(target=w, daemon=True).start()
t0 = time.time()
res = Database().run(open("/private/tmp/nl-hard2-diag/h5_5.sql").read())
print(json.dumps({"res": res[:200], "s": round(time.time() - t0, 1), "peak_resident": round(peak[0], 2), "peak_footprint": round(peak[1], 2), "stops": query_limits.STOPS}))
'
echo "exit $?"
