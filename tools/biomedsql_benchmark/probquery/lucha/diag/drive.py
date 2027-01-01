"""Runs toy2.py cases one at a time, each in a child stopped at CAP GB of physical footprint or T seconds.
    python drive.py PYTHON T CAP "nA nB nS [solvers] [fill]" ..."""
import ctypes, subprocess, sys, time
libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
def fp(pid):
    info = (ctypes.c_uint64 * 64)(); return info[9] / 2**30 if libproc.proc_pid_rusage(pid, 2, info) == 0 else 0
PY, T, CAP = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
for spec in sys.argv[4:]:
    a = spec.split()
    args = a[:3] + [str(CAP + 100), str(T + 100)] + (a[3:] or ["default"])
    out = f"/private/tmp/nl-hard2-diag/drive_{a[0]}_{a[1]}_{a[2]}.out"
    p = subprocess.Popen([PY, "-W", "ignore", "-P", "-s", "/private/tmp/nl-hard2-diag/toy2.py", *args],
                         stdout=open(out, "w"), stderr=subprocess.STDOUT)
    t0, peak = time.time(), 0.0
    while p.poll() is None:
        time.sleep(0.5); f = fp(p.pid); peak = max(peak, f)
        if f > CAP or time.time() - t0 > T:
            p.kill(); p.wait()
            print(f"{spec}: STOPPED after {time.time() - t0:.0f} s, footprint {f:.2f} GB (peak {peak:.2f})", flush=True)
            break
    else:
        print((open(out).read().strip().splitlines() or ["(no output)"])[-1] + f" [external peak {peak:.2f} GB]", flush=True)
    print("  " + next((l for l in open(out) if l.startswith("imports")), "imports: not recorded").strip(), flush=True)
