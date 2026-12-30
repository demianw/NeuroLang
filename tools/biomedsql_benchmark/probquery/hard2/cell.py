"""PROTOCOL_HARD2.md: one cell (an arm, a run) to its end, on a Margaret compute node, with the watchdog of
amend23_runs.run_cell.

    python hard2/cell.py ARM RUN [--dev] [--rerun]

ARM: n (NeuroLang, new syntax, the engine's default solvers), nl (the same, lifted solvers alone), s (SQL told to
compute, S1E, DuckDB), p (ProvSQL, S3), nb (arm n on the first 20 templates, PQ_SET=hard, not blind). RUN: 1, 2 or 3.
Results: results/qwen38-27b-ilaas-h2set-<arm>[-r2|-r3][-rerun]/[dev/]<S1|S2|S3>.jsonl (h1set-n-notblind for nb). A
relaunch resumes. qwen-3.8-27b on ILAAS only: the key ILAAS_API_KEY comes from the job's environment.

Watchdog: if no record comes for WALL seconds, the process group is killed and a record without an answer is written for
the question that hung ("wall-clock"); the cell then goes on. WALL is 7,200 s, twice the longest question of the first
set's scored runs (3,563 s, arm QG), so that it stops only a hang.
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
STOP = PQ.parents[3] / "STOP"
CLEARED = PQ.parents[3] / "CLEARED"     # "TAG ID" lines: guard hits read and cleared under the stop rule (not frozen)
WALL = 7200
INTERNAL = re.compile(r"Traceback|\b(AttributeError|KeyError|TypeError|IndexError|AssertionError|NameError|"
                      r"UnboundLocalError|ZeroDivisionError|RecursionError|NotImplementedError|RuntimeError)\b")
ILAAS = {"PQ_MODEL": "qwen-3.8-27b", "PQ_BASE_URL": "https://devllm.ilaas.fr/v1", "PQ_API_KEY_ENV": "ILAAS_API_KEY"}
NL = {"PQ_GUIDANCE": "v3", "PQ_INSPECT": "1", "PQ_H2_GIVEN": "1"}
ARMS = {
    "n": ("S2", "hard2", NL | {"PQ_SOLVERS": "default"}),
    "nl": ("S2", "hard2", NL),
    "s": ("S1", "hard2", {"PQ_SQL_RULES": "explicit"}),
    "p": ("S3", "hard2", {}),
    "nb": ("S2", "hard", NL | {"PQ_SOLVERS": "default"}),
}
CLEAR = ("PQ_MODEL PQ_BASE_URL PQ_API_KEY_ENV PQ_GUIDANCE PQ_INSPECT PQ_CODE_RULES PQ_SET PQ_SQL_RULES PQ_PROVIDER "
         "PQ_SOLVERS PQ_MAX_STEPS PQ_MESH PQ_H2_GIVEN PQ_RESULTS_TAG OPENROUTER_API_KEY ANTHROPIC_API_KEY "
         "ANTHROPIC_API_INRIA_KEY").split()


def tag(arm, run, rerun=False):
    base = "qwen38-27b-ilaas-h1set-n-notblind" if arm == "nb" else f"qwen38-27b-ilaas-h2set-{arm}"
    return base + ("" if run == 1 else f"-r{run}") + ("-rerun" if rerun else "")


def main():
    arm, run = sys.argv[1], int(sys.argv[2])
    dev, rerun = "--dev" in sys.argv, "--rerun" in sys.argv
    prog, qset, env = ARMS[arm]
    t = tag(arm, run, rerun)
    qs = [q for q in json.load(open(PQ / f"questions_{qset}.json")) if q["split"] == ("dev" if dev else "scored")]
    path = PQ / "results" / t / ("dev" if dev else "") / f"{prog}.jsonl"
    environ = {k: v for k, v in os.environ.items() if k not in CLEAR}
    environ |= ILAAS | env | {"PQ_SET": qset, "PQ_MESH": "E", "PQ_RESULTS_TAG": t}
    assert environ.get("ILAAS_API_KEY"), "no key in the environment"
    cmd = [sys.executable, "-W", "ignore", str(PQ / "hard2" / "h2_run.py"), prog, "--no-lock", "--max-usd", "1e9"]
    cmd += ["--dev"] if dev else []
    if rerun:
        cmd += ["--ids", os.environ["H2_IDS"]]
        qs = [q for q in qs if q["id"] in os.environ["H2_IDS"].split(",")]

    def done():
        return {json.loads(l)["id"] for l in open(path)} if path.exists() else set()

    def guard(seen):
        """The stop rule's guard on the records not seen yet; returns the ids now seen."""
        if prog != "S2" or not path.exists():
            return seen
        cleared = set(CLEARED.read_text().split("\n")) if CLEARED.exists() else set()
        for r in map(json.loads, open(path)):
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            if f"{t}{'/dev' if dev else ''} {r['id']}" in cleared:
                continue
            text = (r.get("error") or "") + " ".join(str(x.get("result", "")) for x in r.get("log") or [])
            m = INTERNAL.search(text)
            if m:
                STOP.write_text(f"{t}{'/dev' if dev else ''} {r['id']}: {m.group(0)}\n")
                print(f"STOP: {t}{'/dev' if dev else ''} {r['id']}: {m.group(0)}; cancelling every h2s_cell job", flush=True)
                subprocess.run(["scancel", "-u", os.environ.get("USER", "dwasserm"), "-n", "h2s_cell"])
                sys.exit(3)
        return seen

    if STOP.exists():
        sys.exit(f"{STOP} exists: the stop rule holds every cell")
    seen = guard(set())

    print(f"cell {t}: {prog} on {qset}, {len(qs)} questions, {len(done())} done; env "
          + " ".join(f"{k}={environ[k]}" for k in sorted(environ) if k.startswith("PQ_")), flush=True)
    while True:
        proc = subprocess.Popen(cmd, cwd=PQ, env=environ, start_new_session=True)
        last, t0, killed = len(done()), time.time(), False
        while proc.poll() is None:
            time.sleep(10)
            n = len(done())
            seen = guard(seen)
            if n != last:
                last, t0 = n, time.time()
            elif time.time() - t0 > WALL:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                killed = True
                seen = guard(seen)
                q = next(q for q in qs if q["id"] not in done())
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a") as f:
                    f.write(json.dumps({"id": q["id"], "arm": prog, "level": q["level"], "template": q["template"],
                                        "split": q["split"], "set": qset, "answer": None, "wall_clock_stub": True,
                                        "error": f"wall-clock: no result after {WALL} s (runner watchdog)", "steps": 0,
                                        "usage": {"cost": 0, "list_cost": 0, "calls": 0}}) + "\n")
                break
        seen = guard(seen)
        if not killed or len(done()) >= len(qs):
            print(f"cell {t}: {len(done())} of {len(qs)} records, exit {proc.returncode}", flush=True)
            sys.exit(0 if len(done()) >= len(qs) else 2)


if __name__ == "__main__":
    main()
