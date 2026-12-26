"""Instances and reference answers of the templates H21-H40, Amendment 22.

    PYTHONPATH=. uv run --no-sync --with dd --with networkx python draw_hard2.py draw|reword|check

``draw``: the rules of ``draw_hard.py`` (2 to 80 uncertain rows, answer in
[0.02, 0.98], answers of one template more than 0.002 apart), with
``default_rng(6)``, 6 scored and 2 dev instances per template, and no instance
of an earlier question file. Writes ``questions_hard2.json`` and
``gold_hard2.json``.

``check``: for every question, enumeration up to 20 rows (to 1e-9) and 10^7
sampled worlds (seed 6, within 3 standard errors; an estimate outside is
listed, and the expected number outside by chance is about 0.3%). Writes
``results/amend22_gold_checks.txt``. No NeuroLang, pySDD or ProvSQL.
"""

import json
import sys

import numpy as np

import draw_hard
import gold_hard2
import questions_hard2
from hard_algebra import exact_enum, lineage_of, monte_carlo

HERE = draw_hard.HERE
SEED, SCORED, DEV = 6, 6, 2
EARLIER = ("questions.json", "questions_fresh.json", "questions_mesh.json",
           "questions_hard.json", "questions_sweep.json")
draw_hard.gold_hard = gold_hard2


def draw():
    db = gold_hard2.HardDB()
    old = [q["params"] for f in EARLIER for q in json.load(open(HERE / f))]
    rng = np.random.default_rng(SEED)
    questions, golds = [], {}
    for t in questions_hard2.TEXT:
        pool = [p for p in questions_hard2.candidates(db, t) if p not in old]
        kept, values = [], []
        for i in rng.permutation(len(pool)):
            v = draw_hard.acceptable(db, t, pool[i], values)
            if v is not None:
                kept.append(pool[i])
                values.append(v)
                if len(kept) == SCORED + DEV:
                    break
        print(f"{t}: {len(pool)} candidates, kept {len(kept)}", flush=True)
        assert len(kept) == SCORED + DEV, t
        for n, (params, v) in enumerate(zip(kept, values)):
            units = draw_hard.units_of(db, t, params)
            questions.append({
                "id": f"{t}-{n}", "level": t, "template": t, "params": params,
                "levers": questions_hard2.LEVER[t][0],
                "split": "scored" if n < SCORED else "dev",
                "engine_refused": False,
                "question": questions_hard2.text(t, params)})
            golds[f"{t}-{n}"] = {
                "gold": v, "lineage": len(draw_hard.rows_of(units)),
                "max_unit_lineage": max(len(lineage_of(u)) for u in units)}
    json.dump(questions, open(HERE / "questions_hard2.json", "w"), indent=1)
    json.dump(golds, open(HERE / "gold_hard2.json", "w"), indent=1)


def reword():
    """Render the questions again after a wording change; instances untouched."""
    qs = json.load(open(HERE / "questions_hard2.json"))
    for q in qs:
        q["question"] = questions_hard2.text(q["template"], q["params"])
    json.dump(qs, open(HERE / "questions_hard2.json", "w"), indent=1)


def check():
    db = gold_hard2.HardDB()
    golds = json.load(open(HERE / "gold_hard2.json"))
    rng = np.random.default_rng(SEED)
    log, bad, far = [], 0, 0
    for q in json.load(open(HERE / "questions_hard2.json")):
        g = golds[q["id"]]
        units = draw_hard.units_of(db, q["template"], q["params"])
        parts = [monte_carlo(u, db.prob, rng) for u in units]
        est, se = sum(e for e, _ in parts), sum(s * s for _, s in parts) ** 0.5
        z = abs(est - g["gold"]) / max(se, 1e-7)
        far += z > 3
        line = (f"{q['id']}: rows {g['lineage']} gold {g['gold']:.9f} mc {est:.6f} "
                f"se {se:.1e} z {z:.2f}{' OUTSIDE' if z > 3 else ''}")
        if g["lineage"] <= 20:
            enum = sum(exact_enum(u, db.prob) for u in units)
            agree = abs(enum - g["gold"]) <= 1e-9
            bad += not agree
            line += f" | enum {enum:.9f} {'agree' if agree else 'DISAGREE'}"
        log.append(line)
        print(line, flush=True)
    log.append(f"{len(log)} questions; {bad} enumeration failures; "
               f"{far} estimates outside 3 standard errors")
    print(log[-1])
    (HERE / "results" / "amend22_gold_checks.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    {"draw": draw, "reword": reword, "check": check}[sys.argv[1]]()
