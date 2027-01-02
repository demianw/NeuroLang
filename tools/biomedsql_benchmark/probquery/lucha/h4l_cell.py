"""PROTOCOL_HARD2_V4.md: one cell (a model, an arm, a run) on Lucha, with one fresh process per question.

    python lucha/h4l_cell.py qwen|deepseek ARM RUN [--dev]

lucha/h3l_cell.py of V3 (settings, environment, guard of the stop rule, watchdog and result files of hard2/cell.py,
imported unchanged; one process per question; the per-query limit, PQ_QUERY_LIMIT_MB=16000, for every arm), with:
- a model: qwen runs hard2/h3_run.py on ILAAS with the tags of hard2/cell.py, as in V3; deepseek runs hard2/ds_run.py
  on OpenRouter (hard2/deepseek_h4.py: model, one host, settings, spending cap) with its own tags, arms n and s, run 1;
- for the NeuroLang arms, a lock ($B/nl.lock) held while a question's process runs, so that one NeuroLang process runs
  at a time on the Mac whichever model's lane it belongs to;
- for deepseek, no question starts once the ledger of hard2/deepseek_h4.py reaches the cap, and a question ended by
  the cap (exit 4) has no record: the cell ends.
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
import deepseek_h4 as DS  # noqa: E402
import fcntl  # noqa: E402

LIMIT_MB = "16000"   # per query, both languages, both models (PROTOCOL_HARD2_V4.md)
LOCK = PQ.parents[3] / "nl.lock"


def main():
    model, arm, run = sys.argv[1], sys.argv[2], int(sys.argv[3])
    dev = "--dev" in sys.argv
    assert arm in ("n", "nl", "nb", "s"), "arm p is deferred (PROTOCOL_HARD2_V4.md)"
    assert model in ("qwen", "deepseek"), model
    assert model == "qwen" or (arm in ("n", "s") and run == 1), "deepseek: arms n and s, one run"
    prog, qset, env = C.ARMS[arm]
    t = C.tag(arm, run) if model == "qwen" else f"{DS.TAG}-{arm}"
    label = f"{t}{'/dev' if dev else ''}"
    qs = [q for q in json.load(open(PQ / f"questions_{qset}.json")) if q["split"] == ("dev" if dev else "scored")]
    path = PQ / "results" / t / ("dev" if dev else "") / f"{prog}.jsonl"
    environ = {k: v for k, v in os.environ.items() if k not in C.CLEAR}
    route = C.ILAAS if model == "qwen" else DS.ENV
    environ |= route | env | {"PQ_SET": qset, "PQ_MESH": "E", "PQ_RESULTS_TAG": t, "PQ_QUERY_LIMIT_MB": LIMIT_MB}
    if model == "deepseek":
        environ["OPENROUTER_API_KEY"] = os.environ.get("OPENROUTER_API_KEY", "")  # hard2/cell.py clears it
    assert environ.get(route["PQ_API_KEY_ENV"]), "no key in the environment"
    runner = "h3_run.py" if model == "qwen" else "ds_run.py"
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
        if model == "deepseek" and DS.spent() >= DS.CAP_USD:
            print(f"cell {label}: the DeepSeek spending cap is reached ({DS.spent():.4f} USD); the cell ends", flush=True)
            sys.exit(4)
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
        if proc.returncode == 4 and model == "deepseek":
            print(f"cell {label}: the DeepSeek spending cap was reached during {q['id']}; the cell ends", flush=True)
            sys.exit(4)
        seen = guard(seen)
        if q["id"] not in {r["id"] for r in records()}:
            print(f"cell {label}: no record for {q['id']} (exit {proc.returncode}); the cell ends", flush=True)
            sys.exit(2)
    n = len({r["id"] for r in records()})
    print(f"cell {label}: {n} of {len(qs)} records", flush=True)
    sys.exit(0 if n >= len(qs) else 2)


if __name__ == "__main__":
    main()
