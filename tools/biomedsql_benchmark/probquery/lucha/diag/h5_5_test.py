import sys, time, os
sys.path[:0] = [".", "hard2"]
import query_limits
query_limits.apply_sql(query_limits.limit_mb())
import sql_agent as S
db = S.Database()
print("memory_limit:", db.con.execute("SELECT current_setting('memory_limit')").fetchone(), flush=True)
t0 = time.time()
res = db.run(open("/private/tmp/nl-hard2-diag/h5_5.sql").read())
print("result:", res[:300], "| seconds", round(time.time() - t0, 1), "| stops", query_limits.STOPS, flush=True)
