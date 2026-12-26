"""Do the second readings of the blind readers (Amendment 22) change an answer?

H23, H30, H31: a variant between two genes has both in nearestGene ("A;B") and
one row of snp_causal for each. The reference counts it for both; the second
reading only counts variants whose nearestGene is exactly the gene. H32: a
dataset without an organ. H36: a drug's indications in drug_indication or in
indication_success. Prints the answers under both readings where they differ.
"""
import json

import pandas as pd

import draw_hard
import gold_hard2
from build_tables import DB as SRC
from engine import biomedsql_frames  # noqa: F401  (same source files)
from neurolang_apps.utils.engines.biomedsql.init import TABLES

draw_hard.gold_hard = gold_hard2
db = gold_hard2.HardDB()
read = lambda n, cols: pd.read_parquet(SRC / f"{TABLES[n]}.parquet", columns=cols)
print("datasets without an organ:",
      len({k[1] for k in db.prob if k[0] in "ER"} - set(db.organ)))
di = read("drug_indication", ["drugName", "mesh_heading"]).drop_duplicates()
pairs = {(x, m) for x, m in di.itertuples(index=False) if x and m}
rows = {(k[1], k[2]) for k in db.prob if k[0] == "I"}
print("(drug, heading) pairs in one of the two tables only:", len(pairs ^ rows))
near = set()
for D, n in (("AD", "ad_gwas"), ("PD", "pd_gwas")):
    snps = {k[1] for k in db.prob if k[0] == "C" and k[3] == D}
    g = read(n, ["SNP", "nearestGene"])
    g = g[g.SNP.isin(snps)]
    near |= {(s, a, D) for s, a in g.itertuples(index=False)}
golds = json.load(open(draw_hard.HERE / "gold_hard2.json"))
moved = 0
full = {k: list(v) for k, v in db.C_by.items()}
for q in json.load(open(draw_hard.HERE / "questions_hard2.json")):
    t, p = q["template"], q["params"]
    if t not in ("H23", "H30", "H31"):
        continue
    for (g, D), s in full.items():
        db.C_by[(g, D)] = [x for x in s if (x, g, D) in near] if g == p["g"] else s
    v, ref = draw_hard.value(db, draw_hard.units_of(db, t, p)), golds[q["id"]]["gold"]
    if abs(v - ref) > 1e-3:
        moved += 1
        print(q["id"], q["split"], p, f"reference {ref:.4f}, exact nearestGene {v:.4f}")
print("questions of H23, H30, H31 with another answer:", moved, "of 24")
