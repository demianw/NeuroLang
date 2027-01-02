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

A SOURCE is either a result file of an arm (its records with an answer) or an engine-check file
(results/hard2/replay.jsonl: "text" and "setting"; only the lines of the --solvers setting). Which value is the arm's
answer on a copy, fixed here before any copy is read, the same on the original tables and on every copy:
- NeuroLang: the harness evaluates the final program and takes its one row's last number
  (datalog_agent.DatalogArm.evaluate); the replay evaluates the same program the same way.
- SQL: the harness takes the number the model submits in its reply. The replay finds the query whose result gave it:
  the last run_sql call of the record whose result has a cell equal to the submitted number (at the precision it was
  written with), and that cell, named by its column and the non-numeric values of its row (answer_cell). On a table
  set, the replay runs that query and reads that cell; an empty result reads 0 (no row supports the event), and a
  one-row result its one row. This is the rule of h2/recheck.py in PR 1405 (its `program`, `printed` and `holds`),
  with the row named by its values rather than by its position when the result has several rows. A record whose
  number is in no query result (computed outside SQL) is not replayable and is never right on a copy.
The check of the rule: on the original tables, each replay must give the recorded answer (at the same precision);
every record where it does not is listed by the report.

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
    dirs = [("original", DATA)] + [(d.name, d) for d in sorted(Path(copies).iterdir()) if d.is_dir()]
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
def matches(cell, answer):
    """A result cell gives the submitted answer: equal to it at the precision the answer was written with (as
    h2/recheck.py `printed` of PR 1405: within 0.51 units of its last written digit, at least 1e-9)."""
    a = repr(float(answer))
    d = 12 if "e" in a else min(len(a.split(".")[-1]), 12)
    return abs(float(cell) - answer) <= max(1e-9, 0.51 * 10.0 ** -d)


def table(text):
    """(columns, rows) of a sql_agent.Database.run result, or None for an error."""
    lines = text.split("\n")
    if not re.match(r"(\d+) rows:|More than", lines[0]) or len(lines) < 2:
        return None
    return lines[1].split("\t"), [l.split("\t") for l in lines[2:] if l and l != "[cut]"]


def ident_of(cols, row):
    return tuple((cols[k], x) for k, x in enumerate(row) if k < len(cols) and not number(x))


def answer_cell(record):
    """The rule for SQL, written before any copy is read: the arm's answer is the number the model submitted (the
    harness parses it from its reply). The query that gave it is the last run_sql call of the record's log whose
    result has a cell equal to that number (at the precision it was written with); the cell is named by its column
    and by the non-numeric values of its row (and, when several rows share those values, by its rank among them in
    the result's order). None when no query result holds it (the model computed it outside SQL):
    such a record is not replayable."""
    for step in reversed(record.get("log") or []):
        if step.get("tool") != "run_sql" or "query" not in (step.get("arguments") or {}):
            continue
        t = table(step.get("result") or "")
        if not t:
            continue
        cols, rows = t
        idents = [ident_of(cols, row) for row in rows]
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                if j < len(cols) and number(v) and matches(v, record["answer"]):
                    return {"query": step["arguments"]["query"], "column": cols[j], "row": idents[i],
                            "rank": idents[:i].count(idents[i]), "n_rows": len(rows)}
    return None


def items(sources, solvers):
    """NeuroLang: the program whose evaluation gave the answer (the record's final_query, or an engine-check text),
    read on a copy as datalog_agent.DatalogArm.evaluate reads it (one row, its last number). SQL: answer_cell()."""
    for src in sources:
        name = str(Path(src).relative_to(PQ) if Path(src).is_relative_to(PQ) else src)
        for r in map(json.loads, open(src)):
            if "text" in r and "setting" in r:
                if r["setting"] == solvers:
                    yield {"source": f"{Path(src).name}:{r['source']}", "id": r["id"], "text": r["text"],
                           "record_answer": r.get("pin_answer", r.get("answer")), "cell": None}
                    # pin_answer: the answer recorded by the agent run (or the reference program), not the check's
            elif r.get("answer") is not None and "log" in r and r.get("arm") == "S1":
                c = answer_cell(r)
                yield {"source": name, "id": r["id"], "text": c["query"] if c else "", "record_answer": r["answer"],
                       "cell": c}
            elif r.get("final_query") and r.get("answer") is not None:
                yield {"source": name, "id": r["id"], "text": r["final_query"], "record_answer": r["answer"],
                       "cell": None}


def number(v):
    try:
        float(v)
        return not isinstance(v, bool)
    except (TypeError, ValueError):
        return False


def sql_answer(text, cell):
    """The value of the answer cell (column, row by its non-numeric values) in the query's result on these tables."""
    if text.startswith("Error"):
        return {"error": text[:300]}
    t = table(text)
    if not t:
        return {"error": text[:120]}
    cols, rows = t
    if not rows:
        return {"answer": 0.0}              # no row supports the event (as h2/recheck.py of PR 1405)
    if cell["column"] not in cols:
        return {"error": f"no column {cell['column']}"}
    j = cols.index(cell["column"])
    if len(rows) == 1 and cell["n_rows"] == 1:
        hits = rows                         # a one-row result: its row, whatever its names (as h2/recheck.py)
    else:
        hits = [row for row in rows if ident_of(cols, row) == tuple(map(tuple, cell["row"]))]
    if len(hits) <= cell["rank"]:
        return {"error": f"the answer's row is missing ({len(hits)} rows share its values)"}
    v = hits[cell["rank"]][j]
    return {"answer": float(v)} if number(v) else {"error": "the answer cell is not a number"}


def run(out, data, lang, solvers, sources):
    import arms
    import engine
    from build_tables import DATA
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
        do = None
    print(imports_line(), f"| data {data} | {lang} {solvers} | {len(todo)} programs", flush=True)
    with open(out, "a") as f:
        for it in todo:
            query_limits.STOPS.update(memory=0, time=0)
            t0 = time.time()
            if lang == "datalog":
                r = do(it["text"])
            elif it["cell"] is None:
                r = {"error": "not replayable: no query result holds the submitted answer"}
            else:
                r = sql_answer(db.run(it["text"]), it["cell"])
            f.write(json.dumps({**{k: it[k] for k in ("source", "id", "record_answer")}, "key": key(it["text"]),
                                "lang": lang, "solvers": solvers,
                                "data": "original" if data == Path(DATA).resolve() else data.name, "answer": r.get("answer"), "error": (r.get("error") or "")[:300],
                                "stops": dict(query_limits.STOPS), "seconds": round(time.time() - t0, 2)}) + "\n")
            f.flush()


# ---------------------------------------------------------------- report
def report(out, ref_path, runs, leave_out=True):
    """leave_out: a copy whose reference is 0 or 1 is left out for that question (the draft's proposal); False: it
    is read like any other copy."""
    refs = {(r["id"], r["data"]): r["ref"] for r in map(json.loads, open(ref_path))}
    copies = sorted({d for _, d in refs if d != "original"})
    by = defaultdict(dict)                  # (source, id, key, lang, solvers) -> data -> record
    for p in runs:
        for r in map(json.loads, open(p)):
            by[(r["source"], r["id"], r["key"], r["lang"], r["solvers"])][r["data"]] = r
    close = lambda a, b: a is not None and b is not None and abs(a - b) <= TOL  # noqa: E731
    rows = defaultdict(lambda: defaultdict(int))
    lost, unrep = [], []
    for (src, qid, k, lang, solv), d in sorted(by.items()):
        s = rows[(src, lang, solv)]
        s["programs"] += 1
        o = d.get("original")
        if o is None or len(d) < len(copies) + 1:
            s["incomplete"] += 1
            continue
        rep = o["answer"] is not None and o["record_answer"] is not None and matches(o["answer"], o["record_answer"])
        s["replayable"] += rep
        if not rep:
            unrep.append(f"  {src} {qid} {k}: recorded {o['record_answer']}, replay {o['answer']} {o['error'][:100]}")
        right0 = rep and close(o["answer"], refs[(qid, "original")])   # not replayable: not right, every language
        s["right on the original"] += right0
        kinds = sorted({c.split("-")[0] for c in copies})
        every = {kd: right0 for kd in kinds}
        read = {kd: 0 for kd in kinds}
        for c in copies:
            if leave_out and (refs[(qid, c)] <= 1e-9 or refs[(qid, c)] >= 1 - 1e-9):
                s["copies left out (reference 0 or 1)"] += 1   # the rule of the draft: read on its other copies
                continue
            rc = close(d[c]["answer"], refs[(qid, c)])
            read[c.split("-")[0]] += 1
            s[f"right on {c}"] += rc
            every[c.split("-")[0]] &= rc
            s["memory stops on copies"] += d[c]["stops"]["memory"] > 0 or d[c]["error"].startswith("memory limit")
            s["time stops on copies"] += d[c]["stops"]["time"] > 0 or d[c]["error"].startswith("time limit")
        for kd in kinds:
            s[f"right on the original and every {kd} copy"] += every[kd]
            s[f"every {kd} copy left out (counted right on every {kd} copy)"] += read[kd] == 0
        both = all(every.values())
        s["right on the original and every copy of both kinds"] += both
        if right0 and not both:
            lost.append(f"  {src} {qid} {k}: " + "; ".join(
                f"{c} {d[c]['answer']} (ref {refs[(qid, c)]:.6f}) {d[c]['error'][:80]}" for c in copies))
    kinds = sorted({c.split("-")[0] for c in copies})
    for s in rows.values():
        s["not replayable"] = s["programs"] - s["incomplete"] - s["replayable"]
    cols = ["programs", "incomplete", "replayable", "not replayable", "right on the original"] + [f"right on {c}" for c in copies] + [
        f"right on the original and every {kd} copy" for kd in kinds] + [
        "right on the original and every copy of both kinds", "memory stops on copies", "time stops on copies",
        "copies left out (reference 0 or 1)"] + [f"every {kd} copy left out (counted right on every {kd} copy)"
                                                 for kd in kinds]
    L = [f"# Written by hard2/replay_copies_h2.py report{'' if leave_out else ' --keep-degenerate'} {ref_path} "
         + " ".join(map(str, runs)),
         "copies whose reference is 0 or 1: " + ("left out for that question" if leave_out else "read like any other"), "",
         "source | language | solvers | " + " | ".join(cols)]
    L += [f"{src} | {lang} | {solv} | " + " | ".join(str(s[c]) for c in cols) for (src, lang, solv), s in rows.items()]
    L += ["", f"records whose replay on the original tables does not give the recorded answer: {len(unrep)}"] + unrep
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
    elif mode == "report":          # report OUT REF RUN... [--keep-degenerate]
        args = sys.argv[2:]
        keep = "--keep-degenerate" in args
        args = [a for a in args if a != "--keep-degenerate"]
        report(args[0], args[1], args[2:], leave_out=not keep)


if __name__ == "__main__":
    main()
