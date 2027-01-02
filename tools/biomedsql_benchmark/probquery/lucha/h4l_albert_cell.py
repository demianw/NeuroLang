"""Harness shake-down on Albert (hard2/albert_h4.py): one development cell of DeepSeek V4 Flash, arm n or s.

    python lucha/h4l_albert_cell.py ARM --dev

lucha/h4l_cell.py (the V4 runner: one process per question, the per-query limit, the stop rule's guard, the
watchdog, the lock that keeps one NeuroLang process at a time across the lanes), for the Albert model only, development
questions only (the scored questions stay unseen), with hard2/albert_run.py and the tag of hard2/albert_h4.py. Not a
reading of any protocol.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PQ / "hard2"))
import cell as C  # noqa: E402
import albert_h4 as AL  # noqa: E402
import fcntl  # noqa: E402

LIMIT_MB = "16000"   # per query, both languages, both models (PROTOCOL_HARD2_V4.md)
LOCK = PQ.parents[3] / "nl.lock"


def main():
    model, arm, run = "albert", sys.argv[1], 1
    dev = "--dev" in sys.argv
    assert dev, "development questions only: the scored questions stay unseen"
    assert arm in ("n", "s"), "arms n and s"
    prog, qset, env = C.ARMS[arm]
    t = f"{AL.TAG}-{arm}"
    label = f"{t}{'/dev' if dev else ''}"
    qs = [q for q in json.load(open(PQ / f"questions_{qset}.json")) if q["split"] == ("dev" if dev else "scored")]
    path = PQ / "results" / t / ("dev" if dev else "") / f"{prog}.jsonl"
    environ = {k: v for k, v in os.environ.items() if k not in C.CLEAR}
    route = AL.ENV
    environ |= route | env | {"PQ_SET": qset, "PQ_MESH": "E", "PQ_RESULTS_TAG": t, "PQ_QUERY_LIMIT_MB": LIMIT_MB}
    assert environ.get(route["PQ_API_KEY_ENV"]), "no key in the environment"
    runner = "albert_run.py"
    base = [sys.executable, "-W", "ignore", str(PQ / "hard2" / runner), prog, "--no-lock", "--max-usd", "1e9"]
    base += ["--dev"] if dev else []

    def records():
        return [json.loads(l) for l in open(path)] if path.exists() else []

    def guard(seen):
        cleared = set(C.CLEARED.read_text().split("\n")) if C.CLEARED.exists() else set()
        for r in records():
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            if f"{label} {r['id']}" in cleared:
                continue
            text = (r.get("error") or "") + " ".join(str(x.get("result", "")) for x in r.get("log") or [])
            m = C.INTERNAL.search(text)
            if m:
                C.STOP.write_text(f"{label} {r['id']}: {m.group(0)}\n")
                print(f"STOP: {label} {r['id']}: {m.group(0)}; cancelling every lane", flush=True)
                subprocess.run(["scancel", "-u", os.environ.get("USER", "bot"), "-n", "h2s_cell"])
                sys.exit(3)
        return seen

    if C.STOP.exists():
        sys.exit(f"{C.STOP} exists: the stop rule holds every cell")
    seen = guard(set())
    print(f"cell {label}: {prog} on {qset}, {len(qs)} questions, {len(seen)} done, one process per question", flush=True)
    for q in qs:
        if q["id"] in {r["id"] for r in records()}:
            continue
        lock = open(LOCK, "w") if arm != "s" else None
        if lock:
            fcntl.flock(lock, fcntl.LOCK_EX)    # one NeuroLang process at a time, across the lanes of both models
        proc = subprocess.Popen(base + ["--ids", q["id"]], cwd=PQ, env=environ, start_new_session=True)
        t0 = time.time()
        while proc.poll() is None:
            time.sleep(5)
            if time.time() - t0 > C.WALL:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a") as f:
                    f.write(json.dumps({"id": q["id"], "arm": prog, "level": q["level"], "template": q["template"],
                                        "split": q["split"], "set": qset, "answer": None, "wall_clock_stub": True,
                                        "error": f"wall-clock: no result after {C.WALL} s (runner watchdog)",
                                        "steps": 0, "usage": {"cost": 0, "list_cost": 0, "calls": 0}}) + "\n")
                break
        if lock:
            lock.close()                        # releases the lock
        seen = guard(seen)
        if q["id"] not in {r["id"] for r in records()}:
            print(f"cell {label}: no record for {q['id']} (exit {proc.returncode}); the cell ends", flush=True)
            sys.exit(2)
    n = len({r["id"] for r in records()})
    print(f"cell {label}: {n} of {len(qs)} records", flush=True)
    sys.exit(0 if n >= len(qs) else 2)


if __name__ == "__main__":
    main()
