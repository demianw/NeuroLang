"""Tests of hard2/query_limits.py on toy programs, with no model call; each case in its own process.

    python hard2/test_query_limits.py            # runs every case, one process each, and prints PASS or FAIL

NeuroLang cases use a toy engine in place of the tables: the answer cases the XOR of two events sharing facts (as
lucha/diag/toy2.py); the memory case a three-way cross product of 1,000 constants (10^9 rows), the time case the
transitive closure of a chain of 3,000 edges, neither of which depends on the probabilistic solvers; nl_tool_memory
calls the agent's in_child (used by its tool queries) on an allocation above the limit. SQL cases use the arms'
database (sql_agent.Database).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "hard2")]
EXACT_B10 = 0.5199199648  # lucha/diag/exact_toy.py "5 10 4"

CASES = {  # name: (PQ_QUERY_LIMIT_MB, QUERY_TIMEOUT or None, check)
    "nl_off": ("", None),
    "nl_answer": ("16000", None),
    "nl_memory": ("300", None),
    "nl_time": ("16000", 5),
    "nl_tool_memory": ("300", None),
    "sql_off": ("", None),
    "sql_answer": ("16000", None),
    "sql_memory": ("1000", None),
    "sql_time": ("16000", 3),
}


def toy_arm(nb):
    import datalog_agent as D
    from neurolang.frontend import NeurolangPDL
    arm = D.DatalogArm.__new__(D.DatalogArm)
    nl = NeurolangPDL()
    A = [f"d{i}" for i in range(5)]
    B = A[:4] + [f"e{i}" for i in range(nb - 4)]
    nl.add_probabilistic_facts_from_tuples([(0.09, d, "A") for d in A] + [(0.09, d, "B") for d in B], name="te")
    nl.add_probabilistic_facts_from_tuples([(0.9, d) for d in sorted(set(A) | set(B))], name="rel")
    nl.add_tuple_set([(f"c{i}",) for i in range(1000)], name="n")
    nl.add_tuple_set([(i, i + 1) for i in range(3000)], name="e")
    arm.nl = nl
    return arm, D


PROG_MEMORY = "ans(x, y, z) :- n(x), n(y), n(z)"
PROG_TIME = "r(x, y) :- e(x, y)\nr(x, z) :- r(x, y), e(y, z)\nans(x, y) :- r(x, y)"
PROG = "ev_a :- te(d, 'A'), rel(d)\nev_b :- te(d, 'B'), rel(d)\nans(p) :- PROB[((ev_a & ~ev_b) | (~ev_a & ev_b))] = p"


def case(name):
    import query_limits
    mb, timeout = CASES[name]
    if name == "nl_tool_memory":
        query_limits.apply()
        from neurolang_apps.utils.llm import agent, validation
        t0 = time.time()
        try:
            agent.in_child(lambda: len(b"\1" * (2 * 10 ** 9)), 60, float(mb))
            r = {"answer": None, "error": ""}
        except validation.QueryTooLarge as e:
            r = {"answer": None, "error": f"QueryTooLarge: {e}"[:80]}
    elif name.startswith("nl"):
        query_limits.apply()  # reads PQ_QUERY_LIMIT_MB
        arm, D = toy_arm(10)
        if timeout:
            D.QUERY_TIMEOUT = timeout
        t0 = time.time()
        r = arm.evaluate({"nl_memory": PROG_MEMORY, "nl_time": PROG_TIME}.get(name, PROG))
    else:
        query_limits.apply()
        import sql_agent as S
        if timeout:
            S.QUERY_TIMEOUT = timeout
        db = S.Database()
        q = {"sql_memory": "SELECT list(i) AS l FROM range(2000000000) t(i)",
             "sql_time": "SELECT count(*) FROM range(1000000000000) t(i)"}.get(name, "SELECT 42 AS x")
        t0 = time.time()
        res = db.run(q)
        r = {"answer": 42.0 if res.startswith("1 rows:\nx\n42") else None, "error": res if res.startswith("Error") else ""}
    return {"case": name, "answer": r.get("answer"), "error": r.get("error", ""), "stops": query_limits.STOPS,
            "seconds": round(time.time() - t0, 1)}


def expected(r):
    n, a, e, s = r["case"], r["answer"], r["error"], r["stops"]
    if n in ("nl_off", "nl_answer"):
        return a is not None and abs(a - EXACT_B10) < 1e-9 and s == {"memory": 0, "time": 0}
    if n in ("sql_off", "sql_answer"):
        return a == 42.0 and s == {"memory": 0, "time": 0}
    if n == "nl_memory":
        return e == "memory limit (300 MB)" and s["memory"] == 1
    if n == "nl_tool_memory":
        return e.startswith("QueryTooLarge") and s["memory"] == 1
    if n == "nl_time":
        return e == "time limit (5 s)" and s["time"] == 1
    if n == "sql_memory":
        return e == "Error: memory limit (1000 MB)." and s["memory"] == 1
    if n == "sql_time":
        return e.startswith("Error: the query took more than 3 s") and s["time"] == 1


def main():
    import query_limits
    print("imports:", subprocess.run([sys.executable, "-c", "import neurolang, nl_core; print(neurolang.__file__, "
                                      "nl_core.__file__)"], capture_output=True, text=True).stdout.strip(), flush=True)
    ok = True
    for name, (mb, _) in CASES.items():
        env = {k: v for k, v in os.environ.items() if k != "PQ_QUERY_LIMIT_MB"} | ({"PQ_QUERY_LIMIT_MB": mb} if mb else {})
        p = subprocess.run([sys.executable, "-W", "ignore", __file__, name], env=env, capture_output=True, text=True)
        try:
            r = json.loads(p.stdout.strip().splitlines()[-1])
            good = expected(r)
        except (IndexError, ValueError):
            r, good = {"case": name, "output": (p.stdout + p.stderr)[-500:]}, False
        ok &= bool(good)
        print("PASS" if good else "FAIL", json.dumps(r), flush=True)
    del query_limits
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    print(json.dumps(case(sys.argv[1]))) if len(sys.argv) > 1 else main()
