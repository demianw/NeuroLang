"""Answers with and without the proposed limit (hard2/query_limits.py), for the engine check and the SQL queries.

    python hard2/limit_diff_h2.py OUT.txt REPLAY_OFF.jsonl REPLAY_ON.jsonl SQL_OFF.jsonl SQL_ON.jsonl
"""
import json
import sys
from pathlib import Path


def main(out, r_off, r_on, s_off, s_on):
    L = ["# Written by hard2/limit_diff_h2.py", "", "## Engine check (888 programs, both settings: 204 NeuroLang reference programs of H1-H20 and 240 stored agent programs (172 of H1-H20, 68 of H21-H40), each in two settings; H21-H40 has no NeuroLang reference program): without the option (9,000 MB check cap),"
         " with PQ_QUERY_LIMIT_MB=16000"]
    key = lambda r: (r["setting"], r["source"], r["id"], r["text"])  # noqa: E731
    off = {key(r): r for r in map(json.loads, open(r_off))}
    on = {key(r): r for r in map(json.loads, open(r_on))}
    same = changed = 0
    for k, a in off.items():
        b = on.get(k)
        if b is None:
            L.append(f"  missing with the option: {k[:3]}")
            continue
        x, y = a["answer"], b["answer"]
        if (x is None) == (y is None) and (x is None or abs(x - y) <= 1e-9):
            same += 1
        else:
            changed += 1
            L.append(f"  CHANGED {k[0]} {k[1]} {k[2]}: without {x} ({a['error'][:60]}, {a['seconds']} s); "
                     f"with {y} ({b['error'][:60]}, {b['seconds']} s)")
    stops = [b for b in on.values() if b["error"].startswith(("memory limit", "time limit"))]
    L.append(f"same outcome: {same}; changed: {changed}; stopped with the option: {len(stops)}")
    L += [f"  {b['setting']} {b['source']} {b['id']}: {b['error']}, {b['seconds']} s" for b in stops]
    L += ["", "## SQL queries: without the option, with PQ_QUERY_LIMIT_MB=16000"]
    off = {r["text"]: r for r in map(json.loads, open(s_off))}
    on = {r["text"]: r for r in map(json.loads, open(s_on))}
    same = changed = 0
    for t, a in off.items():
        b = on.get(t)
        if b is None:
            continue
        if a["ok"] == b["ok"] and (a["ok"] or a["error"][:40] == b["error"][:40]):
            same += 1
        else:
            changed += 1
            L.append(f"  CHANGED {a['id']}: without {a['ok']} {a['error'][:60]} ({a['seconds']} s, {a['peak_rss_gb']} GB);"
                     f" with {b['ok']} {b['error'][:60]} ({b['seconds']} s, {b['peak_rss_gb']} GB)")
    L.append(f"same outcome: {same}; changed: {changed}")
    Path(out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])
