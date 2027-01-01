"""Run one program on the tables of the harness (engine.build, default solvers), in a child; peak footprint and time."""
import ctypes, os, subprocess, sys, time
libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
def fp(pid):
    info = (ctypes.c_uint64 * 64)(); return info[9] / 2**30 if libproc.proc_pid_rusage(pid, 2, info) == 0 else 0
PROG = ("ev_amigo :- test_evidence(d, 'AMIGO1', 'PD'), dataset_reliable(d).\n"
        "ev_cenpv :- test_evidence(d, 'CENPV', 'PD'), dataset_reliable(d).\n"
        "ans(p) :- PROB[((ev_amigo & ~ev_cenpv) | (~ev_amigo & ev_cenpv))] = p.")
CHILD = r'''
import os, sys, time
sys.path.insert(0, ".")
from nl_expr.config import config
if os.environ.get("MINIMIZE"): config["PROBABILISTIC_SOLVER"]["sdd_minimization"] = "True"
from engine import build
import neurolang, nl_core, neurolang_apps
print("imports: neurolang", neurolang.__file__, "nl_core", nl_core.__file__, "neurolang_apps", neurolang_apps.__file__, flush=True)
nl = build(mesh="E")
print("built", flush=True)
t0 = time.time()
with nl.scope:
    r = nl.execute_datalog_program(sys.argv[1])
print("answer", [tuple(x) for x in r], "solve seconds", round(time.time() - t0, 1), flush=True)
'''
CAP, TMAX = float(sys.argv[1]), float(sys.argv[2])
env = dict(os.environ, PQ_SOLVERS="default", PQ_MESH="E", PQ_SET="hard2")
OUTF = f"/private/tmp/nl-hard2-diag/child_{os.getpid()}.out"
p = subprocess.Popen([sys.executable, "-W", "ignore", "-c", CHILD, PROG], env=env, stdout=open(OUTF, "w"), stderr=subprocess.STDOUT)
t0, peak, built_at, built_fp = time.time(), 0.0, None, None
out = ""
while p.poll() is None:
    time.sleep(1)
    f = fp(p.pid); peak = max(peak, f)
    out = open(OUTF).read()
    if built_at is None and "built" in out:
        built_at, built_fp = time.time(), f
    if f > CAP or time.time() - t0 > TMAX:
        p.kill(); p.wait()
        print(next((l for l in open(OUTF) if l.startswith("imports")), "imports: not recorded").strip())
        print(f"STOPPED: footprint {f:.2f} GB, peak {peak:.2f} GB, {time.time() - (built_at or t0):.0f} s after the build "
              f"(footprint after the build {built_fp} GB); minimize={bool(os.environ.get('MINIMIZE'))}")
        sys.exit(0)
out = open(OUTF).read()
print(next((l for l in out.splitlines() if l.startswith("imports")), "imports: not recorded"))
print(out.strip().splitlines()[-1], f"| peak footprint {peak:.2f} GB, after the build {built_fp:.2f} GB; "
      f"minimize={bool(os.environ.get('MINIMIZE'))}")
