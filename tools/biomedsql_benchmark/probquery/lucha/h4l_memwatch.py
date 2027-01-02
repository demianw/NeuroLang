"""PROTOCOL_HARD2_V4.md: the memory watch of the V4 lanes on Lucha (lucha/h2l_memwatch.py with the V4 directory).

    nohup python3 lucha/h4l_memwatch.py > /private/tmp/nl-hard2-logs/memwatch_v4.out 2>&1 &

Every 30 s, for every process below the lanes of this experiment (the pids in $B/lanes/*.pid): its physical footprint
(proc_pid_rusage, ri_phys_footprint, as neurolang_apps.utils.llm.validation measures a query child) and its resident
size. The lanes are ended ($B/MEMSTOP, then $B/bin/scancel) when one footprint passes 18 GB, or when the machine's free
memory (free + speculative + inactive pages, vm_stat) falls under 12 GB, whichever comes first.
Log: /private/tmp/nl-hard2-logs/mem_v4.log (largest footprint, largest resident size, free memory).
"""
import ctypes
import re
import subprocess
import time
from pathlib import Path

B = Path("/private/tmp/nl_hard2_m9939")
LOG = Path("/private/tmp/nl-hard2-logs/mem_v4.log")
FOOT_LIMIT, FREE_MIN = 18 * 2 ** 30, 12 * 2 ** 30
libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


def footprint(pid):
    info = (ctypes.c_uint64 * 64)()
    return info[9] if libproc.proc_pid_rusage(pid, 2, info) == 0 else 0


def free_bytes():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    get = lambda k: int(re.search(rf"{k}:\s+(\d+)", out).group(1))
    return page * (get("Pages free") + get("Pages speculative") + get("Pages inactive"))


def tree():
    lanes = [int(p.read_text()) for p in (B / "lanes").glob("*.pid")]
    rows = [tuple(map(int, l.split())) for l in
            subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True).stdout.splitlines()
            if l.strip()]
    kids, rss = {}, {}
    for p, pp, r in rows:
        kids.setdefault(pp, []).append(p)
        rss[p] = r * 1024
    todo, out = list(lanes), []
    while todo:
        p = todo.pop()
        out.append(p)
        todo += kids.get(p, [])
    return out, rss


while True:
    pids, rss = tree()
    free = free_bytes()
    if pids:
        foot = {p: footprint(p) for p in pids}
        top = max(pids, key=lambda p: foot[p])
        big = max(pids, key=lambda p: rss.get(p, 0))
        g = 2 ** 30
        with open(LOG, "a") as f:
            f.write(f"{time.strftime('%F %T')} footprint max pid {top} {foot[top] / g:.2f} GB; resident max pid {big} "
                    f"{rss.get(big, 0) / g:.2f} GB; machine free+speculative+inactive {free / g:.1f} GB\n")
        if foot[top] > FOOT_LIMIT or free < FREE_MIN:
            ps = subprocess.run(["ps", "-o", "pid,rss,command", "-p", str(top)], capture_output=True, text=True).stdout
            (B / "MEMSTOP").write_text(f"{time.strftime('%F %T')}: pid {top} footprint {foot[top] / g:.2f} GB "
                                       f"(limit 18), machine free {free / g:.1f} GB (limit 12)\n{ps}")
            subprocess.run([str(B / "bin" / "scancel")])
            break
    time.sleep(30)
