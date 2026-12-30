import subprocess, sys
PY = sys.argv[1]; T = float(sys.argv[2])
for spec in sys.argv[3:]:
    a = spec.split()
    try:
        r = subprocess.run([PY, "-W", "ignore", "-I", "/private/tmp/nl-hard2-diag/toy2.py", *a[:3], "6", str(T), *a[3:]],
                           capture_output=True, text=True, timeout=T + 5)
        print((r.stdout.strip().splitlines() or [r.stderr.strip().splitlines()[-1]])[-1], flush=True)
    except subprocess.TimeoutExpired:
        print(f"{spec}: no answer within {T:.0f} s (killed)", flush=True)
