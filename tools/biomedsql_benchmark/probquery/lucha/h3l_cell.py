"""PROTOCOL_HARD2_V3.md: one cell (arm n, nl, nb or s; a run) on Lucha, with one fresh process per question.

    python lucha/h3l_cell.py ARM RUN [--dev]

lucha/h2l_cell.py of V2 (settings, environment, guard of the stop rule, watchdog and result files of hard2/cell.py,
imported unchanged; hard2/h2_run.py started once per question without a record), with two changes: the process of a
question is hard2/h3_run.py, which is hard2/h2_run.py with the per-query limit of hard2/query_limits.py, with
PQ_QUERY_LIMIT_MB=16000 set here for every arm; and the arm s runs the same way (one process per question) instead of
through hard2/cell.py, so that the same runner applies the same limit to both languages.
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

LIMIT_MB = "16000"   # per query, both languages (PROTOCOL_HARD2_V3.md)


def main():
    arm, run = sys.argv[1], int(sys.argv[2])
    dev = "--dev" in sys.argv
    assert arm in ("n", "nl", "nb", "s"), "arm p is deferred (PROTOCOL_HARD2_V3.md)"
    prog, qset, env = C.ARMS[arm]
    t = C.tag(arm, run)
    label = f"{t}{'/dev' if dev else ''}"
    qs = [q for q in json.load(open(PQ / f"questions_{qset}.json")) if q["split"] == ("dev" if dev else "scored")]
    path = PQ / "results" / t / ("dev" if dev else "") / f"{prog}.jsonl"
    environ = {k: v for k, v in os.environ.items() if k not in C.CLEAR}
    environ |= C.ILAAS | env | {"PQ_SET": qset, "PQ_MESH": "E", "PQ_RESULTS_TAG": t, "PQ_QUERY_LIMIT_MB": LIMIT_MB}
    assert environ.get("ILAAS_API_KEY"), "no key in the environment"
    base = [sys.executable, "-W", "ignore", str(PQ / "hard2" / "h3_run.py"), prog, "--no-lock", "--max-usd", "1e9"]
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
        seen = guard(seen)
        if q["id"] not in {r["id"] for r in records()}:
            print(f"cell {label}: no record for {q['id']} (exit {proc.returncode}); the cell ends", flush=True)
            sys.exit(2)
    n = len({r["id"] for r in records()})
    print(f"cell {label}: {n} of {len(qs)} records", flush=True)
    sys.exit(0 if n >= len(qs) else 2)


if __name__ == "__main__":
    main()
