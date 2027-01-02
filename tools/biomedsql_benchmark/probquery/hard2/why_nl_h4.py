"""Why NeuroLang answers are not right, in the development records of V4 (engine 9939e25be; not frozen, no model call,
no engine run). DeepSeek V4 Flash on Albert and Qwen on ILAAS, arm n; SQL shown for comparison.

    python hard2/why_nl_h4.py OUT.txt

1. right / wrong / no answer per model and arm (analysis_h2.outcome, 1e-3);
2. each NeuroLang record not right, with ONE cause, by the rules below, read from the record:
   (a) syntax errors never recovered from; (b) refused or declined by the engine; (c) a wrong reading of the question
   (the program computes another event); (d) a feature the language lacks (comparing two counts); (e) steps or reply
   length used up; (f) an engine fault.
   Rules, in order: a wrong number -> (c), its independent value recomputed here from the tables (pandas, not the
   engine), which must equal the engine's answer, else (f); a final program with several rows -> (c); no answer
   although a run_query result held the reference answer (1e-6) -> (e); a count-comparison template (H27 H30 H31
   H32 H40) where the agent wrote a comparison of two counts -> (d); most errors returned being parse errors -> (a);
   otherwise -> (b).
3. overlap of the two models by question, and the split count-comparison templates / the rest;
4. mean steps and mean errors returned by the engine per question.
"""
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

PQ = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PQ), str(PQ / "hard2")]
from analysis_h2 import outcome  # noqa: E402
from build_tables import DATA, DB  # noqa: E402

COUNT_CMP = {"H27", "H30", "H31", "H32", "H40"}
CC = re.compile(r"COUNT\([^;]*;[^)]*\)\)?\s*(>|<|>=|<=|==|-)\s*\(?COUNT\(")
TAGS = {"deepseek-v4-flash-albert": "deepseekv4f-albert-h2set", "qwen-ilaas": "qwen38-27b-ilaas-h2set"}
ERR = re.compile(r"Error — (\w+)|(Datalog parse error)")


def tables():
    t = {n: pd.read_parquet(DATA / f"{n}.parquet") for n in ("test_evidence", "dataset_reliable", "snp_causal",
                                                             "indication_success")}
    t["rel"] = t["dataset_reliable"].set_index("dataset").prob
    return t


def near(db_file, snps, gene):
    g = pd.read_parquet(DB / db_file, columns=["SNP", "nearestGene"])
    g = g[g.SNP.isin(snps)]
    return set(g[g.nearestGene.astype(str) == gene].SNP)          # exactly the gene, as the programs read it


# the independent value of the event each wrong program computes (from its final program, read by hand)
def v_ds_h23_7(t):
    te, rel, sc = t["test_evidence"], t["rel"], t["snp_causal"]
    e = te[(te.gene == "AP4M1") & (te.disease == "AD")]
    backed = 1 - pd.Series([1 - p * rel[d] for d, p in zip(e.dataset, e.prob)]).prod()
    c = sc[(sc.gene == "AP4M1") & (sc.disease == "AD")]
    bad = near("AlzheimerDisease_CombinedGeneData_UUID.parquet", set(c.snp), "AP4M1")
    return backed * pd.Series([1 - p for s, p in zip(c.snp, c.prob) if s in bad]).prod(), \
        "evidence in a reliable dataset and no causal variant among those whose nearest gene is exactly AP4M1 " \
        "(the variant listed with two nearest genes is left out)"


def v_ds_h26_7(t):
    return 1.0, "the probability that the heading 'Diabetic Neuropathies' exists (a certain fact); the agent had " \
                "computed the count event, then submitted this other query"


def v_ds_h31_7(t):
    te, rel, sc = t["test_evidence"], t["rel"], t["snp_causal"]
    e = {d: p * rel[d] for d, p in zip(*[te[(te.gene == "FGFRL1") & (te.disease == "PD")][c]
                                         for c in ("dataset", "prob")])}
    pc = dict(zip(*[sc[(sc.gene == "FGFRL1") & (sc.disease == "PD")][c] for c in ("snp", "prob")]))
    eb, em, a, b = e["blood_mcrae"], e["brain_mMeta"], pc["rs35220088"], pc["rs35654957"]
    tot = 0.0
    for E1, E2, C1, C2 in itertools.product([0, 1], repeat=4):
        w = (eb if E1 else 1 - eb) * (em if E2 else 1 - em) * (a if C1 else 1 - a) * (b if C2 else 1 - b)
        tot += w * bool((E1 and not C1 and not C2) or (E2 and not C1 and not C2) or (E1 and E2 and C1 and not C2)
                        or (E1 and E2 and not C1 and C2))
    return tot, "the two counts with two variants only (the three variants listed with two nearest genes left out)"


def v_ds_h35_7(t):
    return float(t["rel"]["Cortex_metaBrain"]), "the reliability of the dataset alone, without the condition " \
                                                "'given evidence in at least two reliable datasets'"


def one_of(t, target, others):
    r = t["rel"]
    ds = [target] + others
    only = {d: r[d] * pd.Series([1 - r[o] for o in ds if o != d]).prod() for d in ds}
    return only[target] / sum(only.values())


def v_q_h33_6(t):
    return one_of(t, "brain_mMeta", ["Nerve_Tibial", "Whole_Blood"]), \
        "exactly one of the datasets reliable, from the reliability table alone (the evidence rows are left out)"


def v_q_h33_7(t):
    return one_of(t, "multiancestry", ["blood_eQTLgen", "blood_mcrae"]), \
        "exactly one of the datasets reliable, from the reliability table alone (the evidence rows are left out)"


def v_q_h40_6(t):
    P = {(a, b): p for a, b, p in t["indication_success"].itertuples(index=False)}
    v = P[("Afamelanotide", "Xeroderma Pigmentosum")]
    for k in [("Dexmedetomidine", "Burns"), ("Fenofibrate", "Burns"), ("Glycopyrrolate", "Burns"),
              ("Doxycycline", "Eye Burns")]:
        v *= 1 - P.get(k, 0)
    return v, "one hand-picked combination of indication rows, not the comparison of the two counts"


VERIFY = {("deepseek-v4-flash-albert", "H23-7"): v_ds_h23_7, ("deepseek-v4-flash-albert", "H26-7"): v_ds_h26_7,
          ("deepseek-v4-flash-albert", "H31-7"): v_ds_h31_7, ("deepseek-v4-flash-albert", "H35-7"): v_ds_h35_7,
          ("qwen-ilaas", "H33-6"): v_q_h33_6, ("qwen-ilaas", "H33-7"): v_q_h33_7, ("qwen-ilaas", "H40-6"): v_q_h40_6}


def profile(r, gold):
    kinds, cc, seen = Counter(), 0, False
    for s in r.get("log") or []:
        res = str(s.get("result") or "")
        a = s.get("arguments") if isinstance(s.get("arguments"), dict) else {}
        if CC.search(a.get("query") or ""):
            cc += 1
        for m in ERR.finditer(res):
            kinds[m.group(1) or "parse error"] += 1
        if s.get("tool") == "run_query" and not res.startswith("You already"):
            seen |= any(abs(float(x) - gold) < 1e-6 for x in re.findall(r"\d*\.\d+", res))
    return kinds, cc, seen


def main():
    out = sys.argv[1]
    gold = {k: (v["gold"] if isinstance(v, dict) else v) for k, v in json.load(open(PQ / "gold_hard2.json")).items()}
    t = tables()
    L = ["# Written by hard2/why_nl_h4.py (development records, engine 9939e25be; not scored)", "",
         "## 1. Outcomes on the 40 development questions", "model | arm | records | right | wrong | no answer"]
    recs = {}
    for model, tag in TAGS.items():
        for arm, prog in (("n", "S2"), ("s", "S1")):
            rs = [json.loads(l) for l in open(PQ / "results" / f"{tag}-{arm}" / "dev" / f"{prog}.jsonl")]
            recs[(model, arm)] = {r["id"]: r for r in rs}
            o = [outcome(r) for r in rs]
            L.append(f"{model} | {'NeuroLang' if arm == 'n' else 'SQL'} | {len(rs)} | {o.count('right')} | "
                     f"{o.count('wrong')} | {o.count('none')}")
    causes = {}
    L += ["", "## 2. NeuroLang records not right, one cause each"]
    for model in TAGS:
        L.append(f"### {model}")
        cnt = Counter()
        for qid, r in sorted(recs[(model, "n")].items(), key=lambda x: [int(y) for y in x[0][1:].split("-")]):
            o = outcome(r)
            if o == "right":
                continue
            kinds, cc, seen = profile(r, gold[qid])
            tmpl = qid.split("-")[0]
            err = r.get("error") or ""
            if o == "wrong":
                f = VERIFY.get((model, qid))
                if f is None:
                    c, why = "?", "not yet read"
                else:
                    v, what = f(t)
                    c = "c" if abs(v - r["answer"]) < 1e-9 else "f"
                    why = f"the program computes {what}: independent value {v:.9f}, engine {r['answer']:.9f}"
            elif re.match(r"\d+ rows, not one", err):
                c, why = "c", f"final program returns {err.split(',')[0]}, one value per item, not the one event"
            elif seen:
                c, why = "e", "a run_query result held the reference answer, then the steps ran out"
            elif tmpl in COUNT_CMP and cc:
                c, why = "d", f"wrote a comparison of two counts {cc} times (refused: not in the language)"
            elif kinds and kinds["parse error"] + kinds["ParserError"] > sum(kinds.values()) / 2:
                c, why = "a", "most errors returned were parse errors"
            else:
                c, why = "b", "queries refused or declined by the engine"
            causes[(model, qid)] = c
            cnt[c] += 1
            L.append(f"  {qid} | {o} | ({c}) {why} | steps {r.get('steps')}; errors returned: "
                     + (", ".join(f"{k} x{n}" for k, n in kinds.most_common()) or "none"))
        L.append("  counts: " + ", ".join(f"({k}) {cnt[k]}" for k in "abcdef"))
    L += ["", "## 3. Overlap by question (NeuroLang, not right)", "question | deepseek-v4-flash-albert | qwen-ilaas"]
    ids = sorted({q for (_, q) in causes}, key=lambda x: [int(y) for y in x[1:].split("-")])
    for q in ids:
        L.append(f"{q} | {causes.get(('deepseek-v4-flash-albert', q), 'right')} | {causes.get(('qwen-ilaas', q), 'right')}")
    both = sum(1 for q in ids if all((m, q) in causes for m in TAGS))
    L.append(f"not right for both: {both}; DeepSeek only: "
             f"{sum(1 for q in ids if ('deepseek-v4-flash-albert', q) in causes and ('qwen-ilaas', q) not in causes)}; "
             f"Qwen only: {sum(1 for q in ids if ('qwen-ilaas', q) in causes and ('deepseek-v4-flash-albert', q) not in causes)}")
    L.append("template family | questions | DeepSeek not right | Qwen not right")
    for fam, test in (("count comparison (H27 H30 H31 H32 H40)", lambda q: q.split("-")[0] in COUNT_CMP),
                      ("the other 15 templates", lambda q: q.split("-")[0] not in COUNT_CMP)):
        n = sum(1 for q in recs[("qwen-ilaas", "n")] if test(q))
        L.append(f"{fam} | {n} | {sum(1 for (m, q) in causes if m.startswith('deepseek') and test(q))} | "
                 f"{sum(1 for (m, q) in causes if m.startswith('qwen') and test(q))}")
    L += ["", "## 4. Effort per question (NeuroLang)", "model | mean steps | mean errors returned by the engine"]
    for model in TAGS:
        rs = list(recs[(model, "n")].values())
        errs = [sum(profile(r, gold[r["id"]])[0].values()) for r in rs]
        L.append(f"{model} | {sum(r.get('steps') or 0 for r in rs) / len(rs):.1f} | {sum(errs) / len(rs):.1f}")
    text = "\n".join(L) + "\n"
    print(text, end="")
    open(out, "w").write(text)


if __name__ == "__main__":
    main()
