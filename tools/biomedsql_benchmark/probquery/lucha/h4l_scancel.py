#!/usr/bin/env python3
"""Lucha's stand-in for `scancel -n h2s_cell` (PROTOCOL_HARD2_V4.md): ends every V4 lane of this experiment (the pids in
/private/tmp/nl_hard2_m9939/lanes/*.pid) and every process below them, except this one. Arguments are ignored."""
import os
import signal
import subprocess
from pathlib import Path

lanes = {int(p.read_text()) for p in Path("/private/tmp/nl_hard2_m9939/lanes").glob("*.pid")}
ps = [l.split() for l in subprocess.run(["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True).stdout.splitlines()]
children = {}
for pid, ppid in ((int(a), int(b)) for a, b in ps):
    children.setdefault(ppid, []).append(pid)
todo, tree = list(lanes), []
while todo:
    p = todo.pop()
    tree.append(p)
    todo += children.get(p, [])
for p in reversed(tree):
    if p != os.getpid():
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass
print(f"h4l_scancel: ended {len(tree)} processes of {len(lanes)} lanes")
