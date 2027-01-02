"""Altered copies of the tables, for the reading "right on every copy" (DRAFT_RIGHT_ON_EVERY_COPY.md; not frozen).

    python hard2/copies_h2.py OUT_DIR [QUESTIONS.json ...]      # default: questions_hard2.json questions_hard.json

Writes OUT_DIR/copy<i>/ for each seed of SEEDS: every table of build_tables.DATA (the same file names, so that the arms
and the reference can read a copy in place of data/), with the probabilistic tables altered and everything else copied
byte for byte, and OUT_DIR/copies.json (parameters, protected entities, rows kept, sha256 of every file).

Each probabilistic table of build_tables.UNCERTAIN is altered per seed:
- probabilities: p -> sigmoid(logit(p) + SIGMA * z), z standard normal per row; p = 1 stays 1 (certain facts stay certain);
- rows: each row is dropped with probability DROP[table], unless one of its values is a protected entity (any parameter
  value of the questions given: genes, drugs, MeSH headings, datasets; not the six diseases, which every question
  names and which would protect nearly every row); protected rows keep their row and have their probability altered.
The deterministic tables, the MeSH tables and ontology and the five BiomedSQL tables are not changed.

The parameters are in one place, below. build(out_dir, protected, data=...) can be called by any experiment on these
tables with its own set of protected entities.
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
SEEDS = (101, 102, 103)                      # K = 3 copies
SIGMA = 0.5                                  # standard deviation of the noise on the logit of a probability
DROP = {"test_evidence": 0.10, "snp_causal": 0.10, "indication_success": 0.10, "dataset_reliable": 0.0}
NOT_PROTECTED = {"AD", "PD", "ALS", "FTD", "LBD", "PSP"}   # the diseases
# ------------------------------------------------------------------


def protected_of(question_files):
    """Every parameter value of the questions (strings only): the entities they name."""
    out = set()
    for f in question_files:
        for q in json.load(open(f)):
            out |= {v for v in (q.get("params") or {}).values() if isinstance(v, str)}
    return out - NOT_PROTECTED


def alter(df, rng, drop, protected):
    df = df.reset_index(drop=True)
    keys = [c for c in df.columns if c != "prob"]
    named = df[keys].isin(protected).any(axis=1).to_numpy()
    keep = named | (rng.random(len(df)) >= drop)
    z = rng.standard_normal(len(df))
    p = df["prob"].to_numpy(dtype=float)
    certain = p >= 1.0
    logit = np.log(np.where(certain, 0.5, p) / (1 - np.where(certain, 0.5, p)))
    q = 1 / (1 + np.exp(-(logit + SIGMA * z)))
    df = df.assign(prob=np.where(certain, 1.0, q))
    return df[keep].reset_index(drop=True), int(keep.sum()), int(named.sum())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(out_dir, protected, data=DATA, seeds=SEEDS):
    out_dir = Path(out_dir)
    manifest = {"seeds": list(seeds), "sigma": SIGMA, "drop": DROP, "data": str(data),
                "protected": sorted(protected), "copies": {}}
    for i, seed in enumerate(seeds, 1):
        d = out_dir / f"copy{i}"
        d.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed)
        info = {"seed": seed, "tables": {}}
        for f in sorted(Path(data).iterdir()):
            if f.is_file() and f.stem not in UNCERTAIN:
                shutil.copyfile(f, d / f.name)
        for name in sorted(UNCERTAIN):           # sorted: the draws do not depend on dict order
            df = pd.read_parquet(Path(data) / f"{name}.parquet")
            new, kept, named = alter(df, rng, DROP[name], protected)
            new.to_parquet(d / f"{name}.parquet", index=False)
            info["tables"][name] = {"rows": len(df), "kept": kept, "protected_rows": named}
        info["sha256"] = {f.name: sha(f) for f in sorted(d.iterdir()) if f.is_file()}
        manifest["copies"][f"copy{i}"] = info
    json.dump(manifest, open(out_dir / "copies.json", "w"), indent=1)
    return manifest


def main():
    out = sys.argv[1]
    files = sys.argv[2:] or [str(PQ / "questions_hard2.json"), str(PQ / "questions_hard.json")]
    m = build(out, protected_of(files))
    for c, info in m["copies"].items():
        print(c, info["seed"], {t: f"{v['kept']}/{v['rows']}" for t, v in info["tables"].items()})


if __name__ == "__main__":
    main()
