"""Which program forms written for H21-H40 the lifted solvers answer on a given build, with no model call.

    PQ_MESH=E H2_CHILD_MB=9000 python hard2/forms_h2.py OUT.jsonl STORED.jsonl ...   # then: ... report OUT.jsonl

Programs: every distinct text with PROB that an agent ran (run_query, check_query) or gave as its final query on a question
of H21-H40 in the STORED records (any outcome, right or not), plus the programs of results/hard2/trace_H21-7_dev.jsonl.
Texts in the old syntax are rewritten mechanically as in hard2/replay_h2.py (records whose run name has "h2set" are
already in the new syntax). Each text runs once with the lifted solvers alone (one row, its last number), in a forked
child (neurolang_apps' in_child, H2_CHILD_MB, 120 s). A text the lifted solvers decline runs again with the default
solvers (model counting allowed), in a child with the same caps; its time, outcome and the child's peak footprint
(ri_phys_footprint, sampled each second) are recorded.
"""
import json
import os
import sys
import time
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "n5"), str(PQ / "hard2")]
TEMPLATES = {f"H{i}" for i in range(21, 41)}
TRACE = PQ / "results" / "hard2" / "trace_H21-7_dev.jsonl"


def programs(stored):
    from h2_run import given_guidance as rewrite
    seen, out = set(), []

    def add(qid, text, source, new):
        if not text or "PROB" not in text or qid.split("-")[0] not in TEMPLATES:
            return
        try:
            t = text if new else rewrite(text)
        except Exception as e:  # noqa: BLE001
            t = None
            err = f"rewrite: {e}"
        if (qid, t or text) in seen:
            return
        seen.add((qid, t or text))
        out.append({"id": qid, "template": qid.split("-")[0], "source": source, "text": t,
                    **({} if t else {"rewrite_error": err})})

    for f in stored:
        new = "h2set" in str(f)
        src = Path(f).parent.name if Path(f).parent.name != "dev" else Path(f).parent.parent.name
        for r in map(json.loads, open(f)):
            for s in r.get("log") or []:
                if s.get("tool") in ("run_query", "check_query", "final_answer"):
                    add(r["id"], (s.get("arguments") or {}).get("query"), src, new)
            add(r["id"], r.get("final_query"), src, new)
    if TRACE.exists():
        for e in map(json.loads, open(TRACE)):
            if e.get("program") or e.get("text"):
                add("H21-7", e.get("program") or e.get("text"), "trace_H21-7_dev", True)
    return out


def imports_line():
    """The files of the imported NeuroLang packages, and the git commit of the checkout neurolang comes from."""
    import subprocess
    import neurolang
    import neurolang_apps
    import nl_core
    head = subprocess.run(["git", "-C", os.path.dirname(neurolang.__file__), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip() or (
        f"copy of {os.environ['H2_BUILD_COMMIT']}" if os.environ.get("H2_BUILD_COMMIT") else "not a git checkout")
    return (f"imports: neurolang {neurolang.__file__}, nl_core {nl_core.__file__}, "
            f"neurolang_apps {neurolang_apps.__file__}; commit {head}")


def run_one(arm, text, cap):
    import threading
    from neurolang_apps.utils.llm import validation as v
    import ctypes
    box, stop = {"peak": 0.0, "rss": 0.0}, threading.Event()
    lib, info = ctypes.CDLL("/usr/lib/libproc.dylib"), (ctypes.c_uint64 * 64)()

    def watch():  # the children in_child is running (validation.RUNNING), each second: ri_phys_footprint (the
        # memory of the child's own, as in_child's cap measures it: without the pages of the loaded tables it shares
        # with the parent) and ri_resident_size (ps rss: with the shared pages it has touched)
        while not stop.is_set():
            for pid in list(v.RUNNING):
                if lib.proc_pid_rusage(pid, 2, info) == 0:
                    box["peak"] = max(box["peak"], info[9] / 2 ** 30)
                    box["rss"] = max(box["rss"], info[8] / 2 ** 30)
            stop.wait(1)
    threading.Thread(target=watch, daemon=True).start()
    t0 = time.time()
    try:
        r = v.in_child(lambda: arm.evaluate(text), 120, float(cap))
    except v.QueryTooLarge:
        r = {"error": f"memory cap of the check ({cap} MB)"}
    except v.QueryTimeout:
        r = {"error": "time limit of the check (120 s)"}
    except Exception as e:  # noqa: BLE001
        r = {"error": f"{type(e).__name__}: {e}"}
    finally:
        stop.set()
    return {"answer": r.get("answer"), "error": r.get("error", ""), "seconds": round(time.time() - t0, 2),
            "peak_gb": round(box["peak"], 2), "peak_rss_gb": round(box["rss"], 2)}


def run_rss(arm, text, cap_gb, seconds):
    """As the runner of the other session (rerun1880.py): a fork, stopped when its resident size (with the shared
    tables) passes cap_gb or after seconds; also its footprint. Sampled each 0.1 s."""
    import ctypes
    import signal
    lib, info = ctypes.CDLL("/usr/lib/libproc.dylib"), (ctypes.c_uint64 * 64)()
    r, w = os.pipe()
    t0 = time.time()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            msg = arm.evaluate(text)
            msg = {"answer": msg.get("answer"), "error": msg.get("error", "")}
        except BaseException as e:  # noqa: BLE001
            msg = {"answer": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        os.write(w, json.dumps(msg).encode())
        os._exit(0)
    os.close(w)
    rss = fp = 0.0
    why = None
    while os.waitpid(pid, os.WNOHANG) == (0, 0):
        if lib.proc_pid_rusage(pid, 2, info) == 0:
            rss, fp = max(rss, info[8] / 2 ** 30), max(fp, info[9] / 2 ** 30)
        if rss > cap_gb or time.time() - t0 > seconds:
            why = f"memory cap ({cap_gb} GB resident)" if rss > cap_gb else f"time limit ({seconds} s)"
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            break
        time.sleep(0.1)
    data = os.read(r, 65536)
    os.close(r)
    msg = {"answer": None, "error": why} if why else (json.loads(data) if data else {"answer": None, "error": "died"})
    return {**msg, "seconds": round(time.time() - t0, 2), "peak_rss_gb": round(rss, 2), "peak_gb": round(fp, 2)}


def over_caps(r):
    """The program reached a memory or time cap of the check: with the default solvers, or with the lifted alone."""
    e = (r.get("default") or r.get("lifted") or {}).get("error", "")
    return "memory cap" in e or "time limit" in e


def rss_pass(out_path, cap_gb, seconds):
    """The programs of OUT over the caps, again with the default solvers, as rss_run (cap_gb resident, seconds), into
    OUT.rssCAP.jsonl; the DatalogArm is built once and each program forks from it."""
    from datalog_agent import DatalogArm
    print(imports_line(), flush=True)
    side = Path(out_path).with_suffix(f".rss{int(cap_gb)}.jsonl")
    done = {(r["id"], r["text"]) for r in map(json.loads, open(side))} if side.exists() else set()
    os.environ["PQ_SOLVERS"] = "default"
    arm = DatalogArm()
    with open(side, "a") as out:
        for r in load(out_path):
            if r.get("text") and over_caps(r) and (r["id"], r["text"]) not in done:
                while free_gb() < float(os.environ.get("H2_MIN_FREE_GB", 0)):
                    time.sleep(30)
                out.write(json.dumps({"id": r["id"], "text": r["text"], "template": r["template"],
                                      "rss": run_rss(arm, r["text"], cap_gb, seconds)}) + "\n")
                out.flush()


def free_gb():
    import subprocess
    pages = {l.split(":")[0]: int(l.split(":")[1].strip(" .")) for l in subprocess.run(
        ["vm_stat"], capture_output=True, text=True).stdout.splitlines()[1:] if ":" in l}
    return sum(pages[f"Pages {k}"] for k in ("free", "inactive", "speculative")) * 4096 / 2 ** 30


def run(out_path, stored):
    from datalog_agent import DatalogArm
    print(imports_line(), flush=True)
    cap = os.environ.get("H2_CHILD_MB", "9000")
    items = programs(stored)
    done = set()
    if Path(out_path).exists():
        done = {(r["id"], r["text"]) for r in map(json.loads, open(out_path))}
    os.environ.pop("PQ_SOLVERS", None)
    lifted = DatalogArm()
    os.environ["PQ_SOLVERS"] = "default"
    default = DatalogArm()
    with open(out_path, "a") as out:
        for it in items:
            if (it["id"], it["text"]) in done:
                continue
            rec = dict(it)
            if it["text"]:
                while free_gb() < float(os.environ.get("H2_MIN_FREE_GB", 0)):
                    time.sleep(30)
                os.environ.pop("PQ_SOLVERS", None)
                rec["lifted"] = run_one(lifted, it["text"], cap)
                if rec["lifted"]["answer"] is None and declined(rec["lifted"]["error"]):
                    while free_gb() < float(os.environ.get("H2_MIN_FREE_GB", 0)):
                        time.sleep(30)
                    os.environ["PQ_SOLVERS"] = "default"
                    rec["default"] = run_one(default, it["text"], cap)
            out.write(json.dumps(rec) + "\n")
            out.flush()


def declined(err):
    """The lifted solvers refuse the query (with the default solvers it goes to model counting)."""
    return err.startswith(("NotUnateException", "NonLiftableException", "UnsupportedSolverError"))


def fill(out_path):
    """Runs the default solvers on the records of OUT whose refusal was not counted as one when they ran, into
    OUT.fill.jsonl, which load() merges."""
    from datalog_agent import DatalogArm
    print(imports_line(), flush=True)
    cap = os.environ.get("H2_CHILD_MB", "9000")
    side = Path(out_path).with_suffix(".fill.jsonl")
    done = {(r["id"], r["text"]) for r in map(json.loads, open(side))} if side.exists() else set()
    os.environ["PQ_SOLVERS"] = "default"
    default = DatalogArm()
    with open(side, "a") as out:
        for r in map(json.loads, open(out_path)):
            if (r.get("text") and "default" not in r and r["lifted"]["answer"] is None
                    and declined(r["lifted"]["error"]) and (r["id"], r["text"]) not in done):
                while free_gb() < float(os.environ.get("H2_MIN_FREE_GB", 0)):
                    time.sleep(30)
                out.write(json.dumps({"id": r["id"], "text": r["text"], "default": run_one(default, r["text"], cap)})
                          + "\n")
                out.flush()


def load(path):
    recs = [json.loads(l) for l in open(path)]
    side = Path(path).with_suffix(".fill.jsonl")
    if side.exists():
        extra = {(r["id"], r["text"]): r["default"] for r in map(json.loads, open(side))}
        for r in recs:
            if (r["id"], r.get("text")) in extra:
                r["default"] = extra[r["id"], r["text"]]
    return recs


def reason(err):
    kind = err.split(":")[0]
    return kind + (": normal form too large" if "normal form" in err else
                   ": two types of quantifiers" if "two types of quantifiers" in err else "")


def report(path):
    from collections import Counter, defaultdict
    recs = load(path)
    by = defaultdict(Counter)
    reasons = defaultdict(Counter)
    slow = defaultdict(list)
    for r in recs:
        t = r["template"]
        by[t]["programs"] += 1
        if not r.get("text"):
            by[t]["rewrite failed"] += 1
            continue
        L = r["lifted"]
        if L["answer"] is not None:
            by[t]["lifted"] += 1
        elif declined(L["error"]):
            by[t]["declined"] += 1
            reasons[t][reason(L["error"])] += 1
            D = r["default"]
            if D["answer"] is not None:
                by[t]["declined, default answers"] += 1
                if D["seconds"] > 30 or D["peak_gb"] > 4:
                    slow[t].append(r)
            elif "memory cap" in D["error"] or "time limit" in D["error"]:
                by[t]["declined, default over the caps"] += 1
                slow[t].append(r)
            else:
                by[t]["declined, default error"] += 1
        else:
            by[t]["other error"] += 1
    cols = ["programs", "lifted", "declined", "declined, default answers", "declined, default over the caps",
            "declined, default error", "other error", "rewrite failed"]
    lines = [f"# Written by hard2/forms_h2.py report {Path(path).name}",
             "Distinct programs with PROB written by agents on H21-H40, run with the lifted solvers alone (120 s,"
             " child cap); declined ones run again with the default solvers.",
             "template | " + " | ".join(cols)]
    for t in sorted(by, key=lambda s: int(s[1:])):
        lines.append(f"{t} | " + " | ".join(str(by[t][c]) for c in cols))
    tot = Counter()
    for t in by:
        tot.update(by[t])
    lines.append("all | " + " | ".join(str(tot[c]) for c in cols))
    lines.append(f"templates with no program: {', '.join(sorted(TEMPLATES - set(by), key=lambda s: int(s[1:]))) or 'none'}")
    lines.append("\nReasons for declining, by template:")
    for t in sorted(reasons, key=lambda s: int(s[1:])):
        for e, n in reasons[t].most_common():
            lines.append(f"  {t}: {n} x {e}")
    lines.append("\nDeclined programs over the caps with the default solvers, or slower than 30 s or above 4 GB:")
    for t in sorted(slow, key=lambda s: int(s[1:])):
        for r in slow[t]:
            D = r["default"]
            lines.append(f"  {r['id']} ({r['source']}): {D['seconds']} s, peak {D['peak_gb']} GB, "
                         f"{'answer ' + format(D['answer'], '.6f') if D['answer'] is not None else D['error'][:80]}")
            lines.append("    " + r["text"].replace("\n", "\n    "))
    Path(path).with_suffix(".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "rss":
        rss_pass(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
    elif sys.argv[1] in ("report", "fill"):
        (report if sys.argv[1] == "report" else fill)(sys.argv[2])
    else:
        run(sys.argv[1], sys.argv[2:])
