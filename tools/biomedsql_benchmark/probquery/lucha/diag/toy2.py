"""XOR of two events that share facts: te(d, g) and rel(d); g A in nA datasets, B in nB, nS shared."""
import ctypes, os, sys, threading, time
libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
def fp():
    info = (ctypes.c_uint64 * 64)(); libproc.proc_pid_rusage(os.getpid(), 2, info); return info[9] / 2**30
nA, nB, nS, CAP, TMAX = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
solvers = sys.argv[6] if len(sys.argv) > 6 else "default"
fill = int(sys.argv[7]) if len(sys.argv) > 7 else 0
peak = [0.0]
def watch():
    while True:
        f = fp(); peak[0] = max(peak[0], f)
        if f > CAP or time.time() - t0 > TMAX:
            print(f"nA={nA} nB={nB} shared={nS} {solvers}: STOPPED at footprint {f:.2f} GB after {time.time()-t0:.0f} s", flush=True); os._exit(9)
        time.sleep(0.5)
from neurolang.frontend import NeurolangPDL
import neurolang, nl_core
print("imports: neurolang", neurolang.__file__, "nl_core", nl_core.__file__, flush=True)
kw = {}
if solvers == "wmc":
    from nl_core.probabilistic import weighted_model_counting as w
    kw = dict(probabilistic_solvers=(w.solve_succ_query_sdd_direct,), probabilistic_marg_solvers=(w.solve_marg_query,))
elif solvers == "lifted":
    from nl_core.probabilistic import dalvi_suciu_lift as d, small_dichotomy_theorem_based_solver as s
    kw = dict(probabilistic_solvers=(s.solve_succ_query, d.solve_succ_query), probabilistic_marg_solvers=(s.solve_marg_query, d.solve_marg_query))
nl = NeurolangPDL(**kw)
A = [f"d{i}" for i in range(nA)]
B = A[:nS] + [f"e{i}" for i in range(nB - nS)]
nl.add_probabilistic_facts_from_tuples([(0.09, d, "A") for d in A] + [(0.09, d, "B") for d in B] + [(0.09, f"d{i % 30}", f"G{i}") for i in range(fill)], name="te")
nl.add_probabilistic_facts_from_tuples([(0.9, d) for d in sorted(set(A) | set(B))], name="rel")
prog = ("ev_a :- te(d, 'A'), rel(d)\nev_b :- te(d, 'B'), rel(d)\n"
        "ans(p) :- PROB[((ev_a & ~ev_b) | (~ev_a & ev_b))] = p")
t0 = time.time()
threading.Thread(target=watch, daemon=True).start()
r = nl.execute_datalog_program(prog)
print(f"nA={nA} nB={nB} shared={nS} fill={fill} {solvers}: answer {[tuple(x) for x in r]}, {time.time()-t0:.1f} s, peak footprint {peak[0]:.2f} GB", flush=True)
