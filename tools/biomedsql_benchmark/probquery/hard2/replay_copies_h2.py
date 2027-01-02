"""Replay of final programs on altered copies of the tables (DRAFT_RIGHT_ON_EVERY_COPY.md; not frozen), no model call.

    python hard2/replay_copies_h2.py ref OUT.jsonl COPIES_DIR
        the reference answer of every question (questions_hard2.json, questions_hard.json) on the original tables
        (checked against gold_hard2.json / gold_hard.json) and on each copy of COPIES_DIR (hard2/copies_h2.py)
    PQ_QUERY_LIMIT_MB=16000 PQ_MESH=E VECLIB_MAXIMUM_THREADS=1 \
    python hard2/replay_copies_h2.py run OUT.jsonl DATA_DIR datalog|sql [--solvers default|lifted] SOURCE.jsonl ...
        every final program of SOURCE on the tables of DATA_DIR (data/ or a copy), in this process's one engine or
        database, each program under the per-query limit (hard2/query_limits.py); appends one line per program
    python hard2/replay_copies_h2.py refcheck OUT.txt REF.jsonl
        the references: equal to the gold on the original tables; on each copy, none at 0 or 1, and how far from the
        original answer
    python hard2/replay_copies_h2.py report OUT.txt REF.jsonl RUN.jsonl ...

A SOURCE is either a result file of an arm (its records with an answer and a final_query) or an engine-check file
(results/hard2/replay.jsonl: "text" and "setting"; only the lines of the --solvers setting). The answer of a program is
taken as the arms take it: NeuroLang, datalog_agent.DatalogArm.evaluate (one row, its last number); SQL, the same rule
on the rows of sql_agent.Database.run (one row, its last number).

Report, per source: programs; replayable (on the original tables the replay gives the record's answer within 1e-3; a
SQL record whose answer was not computed by its final query is not); right on the original tables; right on copy i
(within 1e-3 of the reference on copy i); right on every copy; stops by the memory and time limits on the copies.
"""
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "hard2")]
TOL = 1e-3


def key(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---------------------------------------------------------------- references
def reference(qid, params, data):
    from hard_algebra import exact_bdd
    t = qid.split("-")[0]
    if int(t[1:]) >= 21:
        import gold_hard2 as G
    else:
        import gold_hard as G
    db = reference.dbs.get((G.__name__, str(data)))
    if db is None:
        db = reference.dbs[(G.__name__, str(data))] = G.HardDB(data)
    return sum(exact_bdd(u, db.prob) for u in G.TEMPLATES[t](db, **params))


reference.dbs = {}


def ref(out, copies):
    from build_tables import DATA
    qs = [q for f in ("questions_hard2.json", "questions_hard.json") for q in json.load(open(PQ / f))]
    gold = {**json.load(open(PQ / "gold_hard.json")), **json.load(open(PQ / "gold_hard2.json"))}
    dirs = [("original", DATA)] + [(d.name, d) for d in sorted(Path(copies).glob("copy*"))]
    with open(out, "w") as f:
        for q in qs:
            for name, d in dirs:
                t0 = time.time()
                v = reference(q["id"], q["params"], d)
                g = gold[q["id"]]
                f.write(json.dumps({"id": q["id"], "split": q["split"], "data": name, "ref": v,
                                    "gold": g["gold"] if isinstance(g, dict) else g,
                                    "seconds": round(time.time() - t0, 2)}) + "\n")
            f.flush()


def refcheck(out, ref_path):
    import statistics
    rs = list(map(json.loads, open(ref_path)))
    orig = {r["id"]: r["ref"] for r in rs if r["data"] == "original"}
    L = [f"# Written by hard2/replay_copies_h2.py refcheck {ref_path}", "",
         f"questions: {len(orig)}; reference equal to the gold on the original tables (1e-9): "
         f"{sum(abs(r['ref'] - r['gold']) <= 1e-9 for r in rs if r['data'] == 'original')}",
         "set | copy | questions | at 0 or 1 (1e-9) | within 1e-3 of the original | |change| median | max | seconds max"]
    for part, test in (("H21-H40", lambda i: int(i.split("-")[0][1:]) >= 21), ("H1-H20", lambda i: int(i.split("-")[0][1:]) < 21)):
        for c in sorted({r["data"] for r in rs} - {"original"}):
            sel = [r for r in rs if r["data"] == c and test(r["id"])]
            ch = [abs(r["ref"] - orig[r["id"]]) for r in sel]
            L.append(f"{part} | {c} | {len(sel)} | {sum(r['ref'] <= 1e-9 or r['ref'] >= 1 - 1e-9 for r in sel)} | "
                     f"{sum(x <= 1e-3 for x in ch)} | {statistics.median(ch):.4f} | {max(ch):.4f} | "
                     f"{max(r['seconds'] for r in sel)}")
    text = "\n".join(L) + "\n"
    print(text, end="")
    open(out, "w").write(text)


# ---------------------------------------------------------------- replay
def items(sources, solvers):
    for src in sources:
        for r in map(json.loads, open(src)):
            if "text" in r and "setting" in r:
                if r["setting"] == solvers:
                    yield {"source": f"{Path(src).name}:{r['source']}", "id": r["id"], "text": r["text"],
                           "record_answer": r.get("answer")}
            elif r.get("final_query") and r.get("answer") is not None:
                yield {"source": str(Path(src).relative_to(PQ) if Path(src).is_relative_to(PQ) else src),
                       "id": r["id"], "text": r["final_query"], "record_answer": r["answer"]}


def number(v):
    try:
        float(v)
        return not isinstance(v, bool)
    except (TypeError, ValueError):
        return False


def sql_answer(text):
    if text.startswith("Error"):
        return {"error": text[:300]}
    lines = text.split("\n")
    m = re.match(r"(\d+) rows:", lines[0])
    if not m or int(m.group(1)) != 1:
        return {"error": f"not one row: {lines[0][:60]}"}
    values = [v for v in lines[2].split("\t") if number(v)]
    return {"answer": float(values[-1])} if values else {"error": "no number in the answer row"}


def run(out, data, lang, solvers, sources):
    import arms
    import engine
    data = Path(data).resolve()
    arms.DATA = engine.DATA = data          # the arms read their tables from here (arms.table_files, engine.build)
    import query_limits
    query_limits.apply()
    from forms_h2 import imports_line
    todo = list(items(sources, solvers))
    if lang == "datalog":
        os.environ["PQ_SOLVERS"] = "default" if solvers == "default" else ""
        from datalog_agent import DatalogArm
        arm = DatalogArm()
        do = arm.evaluate
    else:
        import sql_agent
        db = sql_agent.Database()
        do = lambda text: sql_answer(db.run(text))  # noqa: E731
    print(imports_line(), f"| data {data} | {lang} {solvers} | {len(todo)} programs", flush=True)
    with open(out, "a") as f:
        for it in todo:
            query_limits.STOPS.update(memory=0, time=0)
            t0 = time.time()
            r = do(it["text"])
            f.write(json.dumps({**{k: it[k] for k in ("source", "id", "record_answer")}, "key": key(it["text"]),
                                "lang": lang, "solvers": solvers, "data": data.name if data.name.startswith("copy")
                                else "original", "answer": r.get("answer"), "error": (r.get("error") or "")[:300],
                                "stops": dict(query_limits.STOPS), "seconds": round(time.time() - t0, 2)}) + "\n")
            f.flush()


# ---------------------------------------------------------------- report
def report(out, ref_path, runs):
    refs = {(r["id"], r["data"]): r["ref"] for r in map(json.loads, open(ref_path))}
    copies = sorted({d for _, d in refs if d != "original"})
    by = defaultdict(dict)                  # (source, id, key, lang, solvers) -> data -> record
    for p in runs:
        for r in map(json.loads, open(p)):
            by[(r["source"], r["id"], r["key"], r["lang"], r["solvers"])][r["data"]] = r
    close = lambda a, b: a is not None and b is not None and abs(a - b) <= TOL  # noqa: E731
    rows = defaultdict(lambda: defaultdict(int))
    lost = []
    for (src, qid, k, lang, solv), d in sorted(by.items()):
        s = rows[(src, lang, solv)]
        s["programs"] += 1
        o = d.get("original")
        if o is None or len(d) < len(copies) + 1:
            s["incomplete"] += 1
            continue
        s["replayable"] += close(o["answer"], o["record_answer"])
        right0 = close(o["answer"], refs[(qid, "original")])
        s["right on the original"] += right0
        every = right0
        for c in copies:
            rc = close(d[c]["answer"], refs[(qid, c)])
            s[f"right on {c}"] += rc
            every &= rc
            s["memory stops on copies"] += d[c]["stops"]["memory"] > 0 or d[c]["error"].startswith("memory limit")
            s["time stops on copies"] += d[c]["stops"]["time"] > 0 or d[c]["error"].startswith("time limit")
        s["right on the original and every copy"] += every
        if right0 and not every:
            lost.append(f"  {src} {qid} {k}: " + "; ".join(
                f"{c} {d[c]['answer']} (ref {refs[(qid, c)]:.6f}) {d[c]['error'][:80]}" for c in copies))
    cols = ["programs", "incomplete", "replayable", "right on the original"] + [f"right on {c}" for c in copies] + [
        "right on the original and every copy", "memory stops on copies", "time stops on copies"]
    L = [f"# Written by hard2/replay_copies_h2.py report {ref_path} " + " ".join(map(str, runs)), "",
         "source | language | solvers | " + " | ".join(cols)]
    L += [f"{src} | {lang} | {solv} | " + " | ".join(str(s[c]) for c in cols) for (src, lang, solv), s in rows.items()]
    L += ["", f"right on the original tables, not on every copy: {len(lost)}"] + lost
    text = "\n".join(L) + "\n"
    print(text, end="")
    open(out, "w").write(text)


def main():
    mode = sys.argv[1]
    if mode == "ref":
        ref(sys.argv[2], sys.argv[3])
    elif mode == "run":
        args = sys.argv[2:]
        solvers = "default"
        if "--solvers" in args:
            i = args.index("--solvers")
            solvers = args[i + 1]
            del args[i:i + 2]
        run(args[0], args[1], args[2], solvers, args[3:])
    elif mode == "refcheck":
        refcheck(sys.argv[2], sys.argv[3])
    elif mode == "report":
        report(sys.argv[2], sys.argv[3], sys.argv[4:])


if __name__ == "__main__":
    main()
