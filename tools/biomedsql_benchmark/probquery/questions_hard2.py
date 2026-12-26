"""Question templates H21..H40: texts, levers and instances.

``TEXT[t]`` is a format string; ``candidates(db, t)`` lists its instances as
parameter dicts (``D``, ``D1``, ``D2`` are disease codes, expanded to the full
name by ``text``); ``gold_hard2.TEMPLATES[t]`` gives the reference answer.
"""

import random
from collections import defaultdict
from itertools import combinations

from gold_hard2 import DISEASES, NOT_GENES, TEMPLATES
from hard_algebra import lineage_of

NAME = {"AD": "Alzheimer's disease (AD)", "PD": "Parkinson's disease (PD)",
        "ALS": "amyotrophic lateral sclerosis (ALS)",
        "FTD": "frontotemporal dementia (FTD)", "LBD": "Lewy body dementia (LBD)",
        "PSP": "progressive supranuclear palsy (PSP)"}

UNDER = (" (A heading is under '{H}' if it is '{H}' itself or can be reached from "
         "'{H}' by going down one or more times from a heading to a heading "
         "directly below it in the MeSH disease hierarchy.)")
UNDER_AB = (" (A heading is under a heading K if it is K itself or can be reached from "
            "K by going down one or more times from a heading to a heading directly "
            "below it in the MeSH disease hierarchy.)")
# After the blind readings (Amendment 22): said in H23, H30 and H31.
NEAREST = (" (Some variants lie between two genes and have both as nearest genes; "
           "such a variant counts for each of the two.)")

TEXT = {
    "H21": "What is the probability that exactly one of the genes {g} and {h} has "
           "evidence for {D} in at least one reliable QTL dataset (one of the two "
           "genes does and the other does not)?",
    "H22": "What is the probability that at least {k} different reliable QTL datasets "
           "each provide evidence for {D} for gene {g}, for gene {h}, or for both?",
    "H23": "What is the probability that gene {g} has evidence for {D} in at least one "
           "reliable QTL dataset, while none of the variants of the {D} GWAS whose "
           "nearest gene is {g} is a causal SNP of {g} for {D}?" + NEAREST,
    "H24": "Is there a brain-tissue QTL dataset that can be trusted and whose SMR test "
           "supports gene {g} as a mediator of {D1} but does not support it as a "
           "mediator of {D2}? Give the probability that at least one such dataset "
           "exists.",
    "H25": "What is the probability that the drug {x} succeeds for at least one of its "
           "indications under '{H}' and for none of its indications that are not "
           "under '{H}'?" + UNDER,
    "H26": "What is the probability that at least {k} different drugs each succeed for "
           "at least one indication under '{H}'?" + UNDER,
    "H27": "What is the probability that the drug {x} succeeds for strictly more of its "
           "indications under '{A}' than of its indications under '{B}'? An indication "
           "under both headings counts for both." + UNDER_AB,
    "H28": "Given that at least one drug succeeds for at least one indication under "
           "'{H}', what is the probability that the drug {x} succeeds for at least one "
           "indication under '{H}'?" + UNDER,
    "H29": "What is the probability that gene {g} has evidence for {D1} in some reliable "
           "QTL dataset and evidence for {D2} in some reliable QTL dataset, but no "
           "single reliable QTL dataset provides evidence for {g} for both {D1} and "
           "{D2}?",
    "H30": "What is the probability that gene {g} has strictly more causal SNPs for "
           "Alzheimer's disease (AD) than causal SNPs for Parkinson's disease (PD)? "
           "For each disease, count the variants of that disease's GWAS whose nearest "
           "gene is {g} and that are causal SNPs of {g} for that disease." + NEAREST,
    "H31": "For gene {g} and {D}, count on one side the trustworthy QTL datasets whose "
           "SMR test supports {g} as a mediator of {D}, and on the other side the "
           "variants of the {D} GWAS that lie nearest to {g} and are truly causal "
           "variants of {g} for {D}. How likely is it that the first count is strictly larger "
           "than the second?" + NEAREST,
    "H32": "Split the QTL datasets into those of brain tissue and those of any other "
           "tissue. How likely is it that the trustworthy non-brain datasets whose SMR "
           "test supports gene {g} as a mediator of {D} are at least as many as the "
           "trustworthy brain datasets that do so? (Both numbers may be zero.)",
    "H33": "Given that gene {g} has evidence for {D} in exactly one reliable QTL "
           "dataset, what is the probability that this dataset is a QTL dataset of "
           "brain tissue?",
    "H34": "Suppose we learn that no trustworthy blood-tissue QTL dataset supports "
           "gene {g} as a mediator of {D}. In light of that, how likely is it that "
           "some trustworthy QTL dataset, of any tissue, does support it?",
    "H35": "Given that gene {g} has evidence for {D} in at least two reliable QTL "
           "datasets, what is the probability that the dataset '{ds}' is reliable and "
           "is one of the datasets providing that evidence?",
    "H36": "What is the probability that at least one drug with an indication under "
           "'{H}' succeeds for every one of its indications under '{H}'?" + UNDER,
    "H37": "Of the six diseases Alzheimer's disease, Parkinson's disease, amyotrophic "
           "lateral sclerosis, frontotemporal dementia, Lewy body dementia and "
           "progressive supranuclear palsy, for how many does some trustworthy QTL "
           "dataset support gene {g} as a mediator? Give the probability that this "
           "number is at least {k}.",
    "H38": "What is the probability that gene {g} has evidence for {D} in at least one "
           "reliable QTL dataset of brain tissue, and that every reliable QTL dataset "
           "of brain tissue that provides evidence for {D} for {g} also provides "
           "evidence for {D} for gene {h}?",
    "H39": "Among the approved drugs that act on gene {g}, how likely is it that two "
           "or more each turn out to work for at least one indication of their own that "
           "falls under '{H}' (not necessarily the same indication for each drug)?"
           + UNDER,
    "H40": "What is the probability that strictly more drugs succeed for at least one "
           "indication under '{A}' than succeed for at least one indication under "
           "'{B}'? A drug counts at most once for each heading and can count for "
           "both." + UNDER_AB,
}

LEVER = {
    "H21": ((1, 4), "The two genes share reliability rows, and 'exactly one' is at "
                    "least one and not at least two."),
    "H22": ((1, 2), "A threshold over 25-80 rows of datasets, where each dataset's "
                    "reliability serves both genes."),
    "H23": ((2, 4), "Reliable evidence and the negation of every causal SNP of the gene, "
                    "25-80 rows."),
    "H24": ((4, 7), "Exists a reliable brain dataset with evidence for one disease and "
                    "not the other, in paraphrase."),
    "H25": ((3, 4), "Success under a heading reached through parent links, and no "
                    "success for any indication outside it."),
    "H26": ((2, 3), "At least k drugs succeed under a heading reached through parent "
                    "links, 25-80 rows."),
    "H27": ((1, 3, 6), "Strict comparison of one drug's successes under two headings "
                       "whose descendants overlap."),
    "H28": ((3, 5), "Conditional on any drug succeeding under the heading, which "
                    "contains the drug's own rows."),
    "H29": ((1, 4), "Backed for two diseases through shared reliability rows, but by no "
                    "single dataset for both."),
    "H30": ((6,), "Strict comparison of a gene's causal-SNP counts for AD and for PD."),
    "H31": ((6, 7), "Strict comparison of reliable-evidence datasets against causal "
                    "SNPs for one gene, in paraphrase."),
    "H32": ((6, 7), "Non-strict comparison of non-brain against brain reliable "
                    "evidence counts, in paraphrase."),
    "H33": ((4, 5), "Conditional on exactly one reliable dataset (not at least two), "
                    "that it is a brain dataset."),
    "H34": ((4, 5, 7), "Conditional on no blood backing, whose rows are part of the "
                       "event, in paraphrase."),
    "H35": ((2, 5), "Conditional on at least two reliable datasets, over 25-80 rows, "
                    "that a given dataset is one of them."),
    "H36": ((3, 4), "Exists a drug that succeeds for all of its indications under a "
                    "heading reached through parent links."),
    "H37": ((1, 7), "At least k of six diseases backed, with datasets shared across "
                    "diseases, in paraphrase."),
    "H38": ((1, 4), "Every reliable brain dataset backing one gene also backs the "
                    "other, and at least one does: shared rows."),
    "H39": ((3, 7), "At least two approved drugs of a gene work under a heading reached "
                    "through parent links, in paraphrase."),
    "H40": ((1, 3, 6), "Strict comparison of drug counts under two headings, where "
                       "shared drugs share indication rows."),
}

N_MAX = 120  # instances kept per template


# ---------------------------------------------------------------- pools

def _genes(db, D, min_ds=1):
    return sorted(g for (g, d), ds in db.E_by.items() if d == D and len(ds) >= min_ds)


def _fail(db, x, h):
    """P(drug x succeeds for no indication under h)."""
    out = 1.0
    for m in db.ind_under(x, h):
        out *= 1 - db.prob[("I", x, m)]
    return out


def _deep(db, drugs, h):
    """Some drug has an indication strictly below h (the walk down is needed)."""
    return any(m != h for x in drugs for m in db.ind_under(x, h))


def _none(db, d, genes, D):
    """P(none of the genes has a positive test in dataset d for D)."""
    out = 1.0
    for z in genes:
        out *= 1 - db.prob.get(("E", d, z, D), 0.0)
    return out


def _pool(db, t):
    """All structurally sensible parameter dicts of template t (before size)."""
    out = []
    if t in ("H21", "H22"):
        for D in DISEASES:
            genes = _genes(db, D, min_ds=2 if t == "H21" else 6)
            for g, h in combinations(genes, 2):
                sg, sh = set(db.E_by[(g, D)]), set(db.E_by[(h, D)])
                if not sg & sh or len(sg) + len(sh) + len(sg | sh) > 80:
                    continue
                if t == "H21":
                    out.append(dict(g=g, h=h, D=D))
                else:
                    mean = sum(db.prob[("R", d)] * (1 - _none(db, d, (g, h), D))
                               for d in sg | sh)
                    out.append(dict(g=g, h=h, D=D, k=max(2, round(mean))))
    elif t == "H31":
        for D in ("AD", "PD"):
            out += [dict(g=g, D=D) for g in _genes(db, D)
                    if 0 < len(db.C_by[(g, D)]) <= 40]
    elif t == "H23":
        for D in ("AD", "PD"):
            out += [dict(g=g, D=D) for g in _genes(db, D) if db.C_by[(g, D)]]
    elif t in ("H24", "H29"):
        for D1 in DISEASES:
            for g in _genes(db, D1):
                for D2 in DISEASES:
                    common = set(db.E_by[(g, D1)]) & set(db.E_by[(g, D2)])
                    if D2 == D1 or not common:
                        continue
                    if t == "H24" and any(db.organ[d] == "brain" for d in common):
                        out.append(dict(g=g, D1=D1, D2=D2))
                    if (t == "H29" and D1 < D2
                            and len(set(db.E_by[(g, D1)]) | set(db.E_by[(g, D2)])) >= 2):
                        out.append(dict(g=g, D1=D1, D2=D2))
    elif t in ("H25", "H27"):
        for x in sorted(db.I_by):
            heads = sorted({a for m in db.I_by[x] for a in db.ancestors(m)})
            sets = {h: frozenset(db.ind_under(x, h)) for h in heads}
            if t == "H25":
                for h in heads:
                    rest = [db.prob[("I", x, m)] for m in db.I_by[x] if m not in sets[h]]
                    if (len(sets[h]) >= 2 and 1 <= len(rest) <= 3 and max(rest) < 1
                            and _deep(db, [x], h)):
                        out.append(dict(x=x, H=h))
            else:
                for a, b in combinations(heads, 2):
                    if (sets[a] & sets[b] and sets[a] - sets[b] and sets[b] - sets[a]
                            and (_deep(db, [x], a) or _deep(db, [x], b))):
                        out += [dict(x=x, A=a, B=b), dict(x=x, A=b, B=a)]
    elif t == "H26":
        for h in db.headings():
            drugs = db.drugs_under(h)
            rows = sum(len(db.ind_under(x, h)) for x in drugs)
            if len(drugs) >= 4 and rows <= 80 and _deep(db, drugs, h):
                mean = sum(1 - _fail(db, x, h) for x in drugs)
                out.append(dict(H=h, k=max(2, round(mean))))
    elif t == "H36":
        out = [dict(H=h) for h in db.headings()
               if len(db.drugs_under(h)) >= 3 and _deep(db, db.drugs_under(h), h)]
    elif t == "H28":
        for h in db.headings():
            drugs = db.drugs_under(h)
            p_none = 1.0
            for x in drugs:
                p_none *= _fail(db, x, h)
            if 3 <= len(drugs) <= 30 and p_none > 0.05 and _deep(db, drugs, h):
                out += [dict(x=x, H=h) for x in drugs]
    elif t == "H30":
        for g in sorted({g for (g, D) in db.C_by} - NOT_GENES):
            n_ad, n_pd = len(db.C_by.get((g, "AD"), [])), len(db.C_by.get((g, "PD"), []))
            if n_ad and n_pd and n_ad + n_pd <= 80:
                out.append(dict(g=g))
    elif t in ("H32", "H33", "H34"):
        other = "blood" if t == "H34" else "brain"
        for D in DISEASES:
            for g in _genes(db, D):
                org = [db.organ[d] == other for d in db.E_by[(g, D)]]
                if any(org) and not all(org):
                    out.append(dict(g=g, D=D))
    elif t == "H35":
        for D in DISEASES:
            for g in _genes(db, D, min_ds=12):
                out += [dict(g=g, D=D, ds=d) for d in sorted(db.E_by[(g, D)])]
    elif t == "H37":
        genes = sorted({g for (g, D) in db.E_by})
        for g in genes:
            ds = [d for D in DISEASES for d in db.E_by[(g, D)]]
            n = sum(bool(db.E_by[(g, D)]) for D in DISEASES)
            if len(set(ds)) < len(ds):  # some dataset serves two diseases
                out += [dict(g=g, k=k) for k in (2, 3) if n >= k]
    elif t == "H38":
        for D in DISEASES:
            for g in _genes(db, D):
                S = {d for d in db.E_by[(g, D)] if db.organ[d] == "brain"}
                for h in _genes(db, D):
                    if h != g and len(S) >= 2 and len(S & set(db.E_by[(h, D)])) >= len(S) / 2:
                        out.append(dict(g=g, h=h, D=D))
    elif t == "H39":
        for h in db.headings():
            for g in sorted({g for x in db.drugs_under(h) if x in db.approved for g in db.T[x]}):
                drugs = [x for x in db.drugs_under(h) if x in db.approved and g in db.T[x]]
                if len(drugs) >= 3 and _deep(db, drugs, h):
                    out.append(dict(g=g, H=h))
    elif t == "H40":
        heads = [h for h in db.headings() if 2 <= len(db.drugs_under(h)) <= 12]
        for a, b in combinations(heads, 2):
            da, dbb = set(db.drugs_under(a)), set(db.drugs_under(b))
            if (da != dbb and (_deep(db, da, a) or _deep(db, dbb, b))
                    and any(set(db.ind_under(x, a)) & set(db.ind_under(x, b))
                            for x in da & dbb)):
                out += [dict(A=a, B=b), dict(A=b, B=a)]
    return out


SIZE = {t: (2, 80) for t in TEMPLATES}
SIZE.update({t: (25, 80) for t in ("H22", "H23", "H26", "H35")})
SIZE.update(H29=(2, 60), H37=(2, 55))

SPREAD = {"x": 2, "g": 2, "H": 2, "A": 3}  # at most this many instances per value


def candidates(db, t):
    lo, hi = SIZE[t]
    pool = sorted(_pool(db, t), key=lambda p: sorted(p.items()))
    rng = random.Random(f"{t}-2026")
    rng.shuffle(pool)
    groups = defaultdict(list)
    for p in pool:
        groups[p.get("D", p.get("D1", ""))].append(p)
    lists = [groups[k] for k in sorted(groups)]
    order = [l[i] for i in range(len(pool)) for l in lists if i < len(l)]
    kept, used = [], defaultdict(int)
    for p in order:
        key = next((k for k in ("x", "g", "H", "A") if k in p), None)
        if key and used[(key, p[key])] >= SPREAD[key]:
            continue
        n = len(lineage_of(TEMPLATES[t](db, **p)[0]))
        if lo <= n <= hi:
            kept.append(p)
            if key:
                used[(key, p[key])] += 1
        if len(kept) == N_MAX:
            break
    return sorted(kept, key=lambda p: sorted(p.items()))


def text(t, params):
    p = dict(params)
    for k in ("D", "D1", "D2"):
        if k in p:
            p[k] = NAME[p[k]]
    return TEXT[t].format(**p)
