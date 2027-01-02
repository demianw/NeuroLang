"""Altered copies of the tables, for the reading "right on every copy" (DRAFT_RIGHT_ON_EVERY_COPY.md; not frozen).

    python hard2/copies_h2.py OUT_DIR [QUESTIONS.json ...]      # default: questions_hard2.json questions_hard.json

Two kinds of copies, built and reported apart (KINDS below; seeds and sizes are parameters):
- "probabilities": the rows are identical; each probability of build_tables.UNCERTAIN changes,
  p -> sigmoid(logit(p) + SIGMA * z), z standard normal per row; p = 1 stays 1 (certain facts stay certain);
- "rows": the probabilities of the rows kept are identical; rows are deleted and added, in TABLES only. Each row
  is deleted with probability "drop", except a row named whole by one question (each of its key values a parameter
  of that question, e.g. the dataset, gene and disease of "is dataset d one of the datasets with evidence for g in
  D?"); a protected entity (any parameter value of the questions given: genes, drugs, MeSH headings, datasets; not
  the six diseases, which every question names) whose rows would all go keeps one of them, drawn at random, so every
  entity a question names is still in the table. "add" times the table's size new
  rows are added: a row drawn at random with one of its key columns (drawn at random) replaced by a value drawn
  from that column, the probability drawn from the table's probabilities below 1 (an added row is never certain), a
  key already present drawn again.
Writes OUT_DIR/<kind>-<i>/ for each seed of the kind: every table of build_tables.DATA (the same file names, so that
the arms and the reference can read a copy in place of data/), the probabilistic tables altered and everything else
copied byte for byte (the deterministic tables, the MeSH tables and ontology; the five BiomedSQL tables
are read from build_tables.DB, outside data/, and stay unchanged); and
OUT_DIR/copies.json (parameters, protected entities, rows per table, sha256 of every file).

build(out_dir, named, data=...) can be called by any experiment on these tables with its own questions' parameters.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PQ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PQ))
from build_tables import DATA, UNCERTAIN  # noqa: E402

# ------------------------------------------------------------------ parameters, fixed before any use
TABLES = ("test_evidence", "snp_causal", "indication_success")        # rows deleted and added in these only
KINDS = {
    "probabilities": {"seeds": (101, 102, 103), "sigma": 0.5, "drop": 0.0, "add": 0.0},
    "rows": {"seeds": (201, 202, 203), "sigma": 0.0, "drop": 0.10, "add": 0.10},
}
NOT_PROTECTED = {"AD", "PD", "ALS", "FTD", "LBD", "PSP"}   # the diseases
# ------------------------------------------------------------------


def protected_of(question_files):
    """The parameter values (strings) of each question: one set per question."""
    return [frozenset(v for v in (q.get("params") or {}).values() if isinstance(v, str))
            for f in question_files for q in json.load(open(f))]


def named_rows(df, keys, named):
    """Rows named whole by one question: each key value is a parameter of that question, or a disease when the
    question names none."""
    vals = df[keys].to_numpy()
    out = np.zeros(len(df), bool)
    for q in set(named):
        free = NOT_PROTECTED if not (q & NOT_PROTECTED) else set()
        out |= np.isin(vals, list(q | free)).all(axis=1)
    return out


def alter(df, rng, sigma, drop, add, named):
    df = df.reset_index(drop=True)
    keys = [c for c in df.columns if c != "prob"]
    protected = set().union(*named) - NOT_PROTECTED
    whole = named_rows(df, keys, named) if drop else np.zeros(len(df), bool)
    keep = (rng.random(len(df)) >= drop) | whole
    for c in keys:                           # every protected entity keeps at least one of its rows
        for v in sorted(set(df[c]) & protected):
            rows = np.flatnonzero((df[c] == v).to_numpy())
            if not keep[rows].any():
                keep[rng.choice(rows)] = True
    if sigma:
        p = df["prob"].to_numpy(dtype=float)
        certain = p >= 1.0
        base = np.where(certain, 0.5, p)
        q = 1 / (1 + np.exp(-(np.log(base / (1 - base)) + sigma * rng.standard_normal(len(df)))))
        df = df.assign(prob=np.where(certain, 1.0, q))
    out = df[keep]
    n_add = int(round(add * len(df)))
    if n_add:
        seen = set(map(tuple, df[keys].itertuples(index=False)))
        uncertain = df["prob"][df["prob"] < 1.0].to_numpy(dtype=float)
        new = []
        while len(new) < n_add:              # an existing row with one key column drawn again from that column
            k = list(df[keys].iloc[rng.integers(len(df))])
            j = rng.integers(len(keys))
            k[j] = df[keys[j]].iloc[rng.integers(len(df))]
            if tuple(k) not in seen:
                seen.add(tuple(k))
                new.append((*k, float(uncertain[rng.integers(len(uncertain))])))
        out = pd.concat([out, pd.DataFrame(new, columns=[*keys, "prob"])], ignore_index=True)
    return out.reset_index(drop=True), int(keep.sum()), n_add, int(whole.sum())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(out_dir, named, data=DATA, kinds=KINDS):
    """named: one set of parameter values per question (protected_of)."""
    out_dir = Path(out_dir)
    manifest = {"kinds": kinds, "tables_with_rows_changed": TABLES, "data": str(data),
                "protected_entities": sorted(set().union(*named) - NOT_PROTECTED), "copies": {}}
    for kind, k in kinds.items():
        for i, seed in enumerate(k["seeds"], 1):
            d = out_dir / f"{kind}-{i}"
            d.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(seed)
            info = {"kind": kind, "seed": seed, "tables": {}}
            for f in sorted(Path(data).iterdir()):
                if f.is_file() and f.stem not in UNCERTAIN:
                    shutil.copyfile(f, d / f.name)
            for name in sorted(UNCERTAIN):           # sorted: the draws do not depend on dict order
                df = pd.read_parquet(Path(data) / f"{name}.parquet")
                rows = name in TABLES
                new, kept, added, named_n = alter(df, rng, k["sigma"], k["drop"] if rows else 0.0,
                                                k["add"] if rows else 0.0, named)
                new.to_parquet(d / f"{name}.parquet", index=False)
                info["tables"][name] = {"rows": len(df), "kept": kept, "added": added, "rows_named_by_a_question": named_n}
            info["sha256"] = {f.name: sha(f) for f in sorted(d.iterdir()) if f.is_file()}
            manifest["copies"][d.name] = info
    json.dump(manifest, open(out_dir / "copies.json", "w"), indent=1)
    return manifest


def main():
    out = sys.argv[1]
    files = sys.argv[2:] or [str(PQ / "questions_hard2.json"), str(PQ / "questions_hard.json")]
    m = build(out, protected_of(files))
    for c, info in m["copies"].items():
        print(c, info["seed"], {t: f"{v['kept']}+{v['added']}/{v['rows']}" for t, v in info["tables"].items()})


if __name__ == "__main__":
    main()
