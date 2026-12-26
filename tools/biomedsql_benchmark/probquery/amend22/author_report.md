# Author report: templates H21-H40

Deliverables: `questions_hard2.py` (`TEXT`, `LEVER`, `candidates`, `text`),
`gold_hard2.py` (`HardDB`, `TEMPLATES`), and this report. The scripts that check
them are in `scratch/` (`check.py`, with its full log in `scratch/check_log.txt`;
`dump.py`; `report.py`).

## Design notes

* **"Under"** is defined in every MeSH question as the heading itself or anything
  reached by going down one or more parent-to-child steps. The gold walks
  `mesh_parent` (`HardDB.under`) and never uses the closure table. A check
  confirms that `under(h)` equals the closure from `mesh_ancestor.parquet`
  plus `h` for all 1932 headings.
* **"Strictly more"** is `more(a, b)`, the OR over k of
  (at least k of a) AND NOT (at least k of b). "At least as many" (H32) is
  NOT `more(b, a)`.
* **"Exactly one"** is `at_least(1)` AND NOT `at_least(2)`.
* **Parameters chosen from the data.** The thresholds `k` of H22 and H26 are
  set from the instance's own probabilities, so that the answers fall mid-range:
  `round` of the expected count, and at least 2. Each dataset, or each drug,
  is an independent block there. H37 uses k = 2 and k = 3.
* **Non-genes.** `novel_or_none`, `''` and `NONE` are dropped from the evidence
  and SNP indexes in `HardDB`.
* **Each lever holds on every candidate:**
  * lever 2: lineage 25-80;
  * lever 1: the two genes or diseases share a dataset, the two headings share
    an indication row, or a dataset serves two diseases;
  * lever 3: some lineage row is at a heading strictly below the named heading,
    so the walk down is needed;
  * lever 5: the event and the condition share rows. For H28 the condition has
    probability at most 0.95.
  * H38 needs at least two brain datasets for the first gene.
* **Candidates** are deterministic. A pool is sorted, then shuffled with
  `random.Random("<template>-2026")`, then interleaved across diseases. Each
  gene, drug or heading is used at most twice (three times for the first
  heading of H40). Lineage is kept within the template's bounds, and at most
  120 instances are kept, returned sorted. Two runs with `PYTHONHASHSEED=1`
  and `PYTHONHASHSEED=987` gave byte-identical candidate lists
  (`scratch/c1.json` and `scratch/c2.json`, compared with `cmp`).
* **Spread over diseases.** The SNP templates (H23, H30, H31) can only use AD
  and PD, because SNP rows exist only for those two. The gene templates mix
  all six diseases, but FTD is thin in some of them because the data has only
  69 FTD evidence rows.
* **Lever counts:** lever 1: 7, lever 2: 4, lever 3: 7, lever 4: 9,
  lever 5: 4, lever 6: 5, lever 7: 6.

## Checks (`scratch/check.py`; final run: "FAILURES: 0")

Global checks:

* the 39150 uncertain rows give 39150 distinct keys;
* the parent-table walk equals the closure;
* every lever has at least 3 templates.

For each template, the check covers:

* the parameters equal the placeholders, the list is sorted, and there are at
  most 300 candidates;
* no placeholder gene appears as a parameter;
* the texts contain no table or column name, no underscore identifier and no
  word "independen";
* lever-7 texts use none of the stock phrases ("has evidence for",
  "reliable QTL dataset", "succeeds for", "causal SNP");
* `exact_bdd` on every candidate, with a 20 s limit (no timeouts);
* acceptability (lineage 2-80, answer in [0.02, 0.98]), and greedy thinning to
  answers more than 0.002 apart.

Correctness checks on sampled instances:

* **`exact_bdd` against `exact_enum` (to 1e-9) on 20 instances of 2-20 rows per
  template.** These are drawn from the template's structural pool before the
  size filter, so the large-lineage templates are covered too. For H22 and H35
  they come from smaller gene pools.
* **On 20 sampled candidates.** Enumeration is used where the lineage is at
  most 20 rows. Otherwise the check uses `hard_algebra.monte_carlo` with 2e5
  worlds, within 4.5 SE. H22, H23, H26 and H35 are compared only by Monte
  Carlo (20 each).
* **An independent reading of each question, on 3-4 acceptable instances.**
  It is written directly in Python on lazily sampled worlds, which can draw any
  row, including rows outside the gold lineage. It uses 4000 worlds and must
  agree within 4.5 SE, so it catches encodings that are wrong or that leave out
  rows.

All 20 templates passed all of these. The per-template counts are in
`scratch/check_log.txt`.

## Templates and acceptable instances

"Acceptable" means a lineage of 2-80 rows and an `exact_bdd` answer in
[0.02, 0.98]. The last column counts the acceptable answers left after keeping
only values more than 0.002 apart, by greedy thinning.

| Template | Levers | Candidates | Acceptable | Acceptable, >0.002 apart |
|---|---|---|---|---|
| H21 | 1, 4 | 120 | 118 | 75 |
| H22 | 1, 2 | 120 | 120 | 77 |
| H23 | 2, 4 | 120 | 36 | 26 |
| H24 | 4, 7 | 120 | 84 | 39 |
| H25 | 3, 4 | 120 | 120 | 26 |
| H26 | 2, 3 | 120 | 120 | 59 |
| H27 | 1, 3, 6 | 120 | 75 | 63 |
| H28 | 3, 5 | 120 | 120 | 47 |
| H29 | 1, 4 | 120 | 41 | 27 |
| H30 | 6 | 37 | 27 | 25 |
| H31 | 6, 7 | 120 | 89 | 59 |
| H32 | 6, 7 | 120 | 104 | 40 |
| H33 | 4, 5 | 120 | 116 | 51 |
| H34 | 4, 5, 7 | 120 | 106 | 28 |
| H35 | 2, 5 | 116 | 116 | 41 |
| H36 | 3, 4 | 120 | 27 | 20 |
| H37 | 1, 7 | 120 | 86 | 61 |
| H38 | 1, 4 | 120 | 37 | 27 |
| H39 | 3, 7 | 120 | 80 | 59 |
| H40 | 1, 3, 6 | 120 | 45 | 37 |

### H21 (levers 1, 4)

The two genes share reliability rows, and 'exactly one' is at least one and not at least two.

* What is the probability that exactly one of the genes AC009506.1 and RP11-15A1.3 has evidence for Alzheimer's disease (AD) in at least one reliable QTL dataset (one of the two genes does and the other does not)?  
  answer 0.3977, lineage 15 rows
* What is the probability that exactly one of the genes ADAM15 and CDC37 has evidence for Lewy body dementia (LBD) in at least one reliable QTL dataset (one of the two genes does and the other does not)?  
  answer 0.2849, lineage 8 rows

### H22 (levers 1, 2)

A threshold over 25-80 rows of datasets, where each dataset's reliability serves both genes.

* What is the probability that at least 2 different reliable QTL datasets each provide evidence for Alzheimer's disease (AD) for gene ABCA1, for gene AL022393.7, or for both?  
  answer 0.5069, lineage 43 rows
* What is the probability that at least 2 different reliable QTL datasets each provide evidence for Lewy body dementia (LBD) for gene DGKQ, for gene IDUA, or for both?  
  answer 0.5991, lineage 29 rows

### H23 (levers 2, 4)

Reliable evidence and the negation of every causal SNP of the gene, 25-80 rows.

* What is the probability that gene ADCY10P1 has evidence for Alzheimer's disease (AD) in at least one reliable QTL dataset, while none of the variants of the Alzheimer's disease (AD) GWAS whose nearest gene is ADCY10P1 is a causal SNP of ADCY10P1 for Alzheimer's disease (AD)?  
  answer 0.7278, lineage 25 rows
* What is the probability that gene STX4 has evidence for Alzheimer's disease (AD) in at least one reliable QTL dataset, while none of the variants of the Alzheimer's disease (AD) GWAS whose nearest gene is STX4 is a causal SNP of STX4 for Alzheimer's disease (AD)?  
  answer 0.0933, lineage 45 rows

### H24 (levers 4, 7)

Exists a reliable brain dataset with evidence for one disease and not the other, in paraphrase.

* Is there a brain-tissue QTL dataset that can be trusted and whose SMR test supports gene APOC1 as a mediator of Alzheimer's disease (AD) but does not support it as a mediator of Lewy body dementia (LBD)? Give the probability that at least one such dataset exists.  
  answer 0.1344, lineage 3 rows
* Is there a brain-tissue QTL dataset that can be trusted and whose SMR test supports gene TMEM175 as a mediator of Lewy body dementia (LBD) but does not support it as a mediator of Alzheimer's disease (AD)? Give the probability that at least one such dataset exists.  
  answer 0.2121, lineage 7 rows

### H25 (levers 3, 4)

Success under a heading reached through parent links, and no success for any indication outside it.

* What is the probability that the drug Levoketoconazole succeeds for at least one of its indications under 'Adrenal Gland Diseases' and for none of its indications that are not under 'Adrenal Gland Diseases'? (A heading is under 'Adrenal Gland Diseases' if it is 'Adrenal Gland Diseases' itself or can be reached from 'Adrenal Gland Diseases' by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.2982, lineage 4 rows
* What is the probability that the drug Cobimetinib succeeds for at least one of its indications under 'Neoplasms' and for none of its indications that are not under 'Neoplasms'? (A heading is under 'Neoplasms' if it is 'Neoplasms' itself or can be reached from 'Neoplasms' by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.7100, lineage 18 rows

### H26 (levers 2, 3)

At least k drugs succeed under a heading reached through parent links, 25-80 rows.

* What is the probability that at least 12 different drugs each succeed for at least one indication under 'Abdominal Neoplasms'? (A heading is under 'Abdominal Neoplasms' if it is 'Abdominal Neoplasms' itself or can be reached from 'Abdominal Neoplasms' by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.6359, lineage 37 rows
* What is the probability that at least 23 different drugs each succeed for at least one indication under 'Myocardial Infarction'? (A heading is under 'Myocardial Infarction' if it is 'Myocardial Infarction' itself or can be reached from 'Myocardial Infarction' by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.7001, lineage 40 rows

### H27 (levers 1, 3, 6)

Strict comparison of one drug's successes under two headings whose descendants overlap.

* What is the probability that the drug Docetaxel succeeds for strictly more of its indications under 'Adenocarcinoma' than of its indications under 'Neoplasms, Germ Cell and Embryonal'? An indication under both headings counts for both. (A heading is under a heading K if it is K itself or can be reached from K by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.7904, lineage 8 rows
* What is the probability that the drug Lonafarnib succeeds for strictly more of its indications under 'Neoplasms by Site' than of its indications under 'Liver Diseases'? An indication under both headings counts for both. (A heading is under a heading K if it is K itself or can be reached from K by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.7886, lineage 10 rows

### H28 (levers 3, 5)

Conditional on any drug succeeding under the heading, which contains the drug's own rows.

* Given that at least one drug succeeds for at least one indication under 'Adrenal Cortex Diseases', what is the probability that the drug Lenvatinib succeeds for at least one indication under 'Adrenal Cortex Diseases'? (A heading is under 'Adrenal Cortex Diseases' if it is 'Adrenal Cortex Diseases' itself or can be reached from 'Adrenal Cortex Diseases' by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.3190, lineage 7 rows
* Given that at least one drug succeeds for at least one indication under 'Hypoalphalipoproteinemias', what is the probability that the drug Pantoprazole Sodium succeeds for at least one indication under 'Hypoalphalipoproteinemias'? (A heading is under 'Hypoalphalipoproteinemias' if it is 'Hypoalphalipoproteinemias' itself or can be reached from 'Hypoalphalipoproteinemias' by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.1935, lineage 8 rows

### H29 (levers 1, 4)

Backed for two diseases through shared reliability rows, but by no single dataset for both.

* What is the probability that gene APOC1 has evidence for Alzheimer's disease (AD) in some reliable QTL dataset and evidence for Lewy body dementia (LBD) in some reliable QTL dataset, but no single reliable QTL dataset provides evidence for APOC1 for both Alzheimer's disease (AD) and Lewy body dementia (LBD)?  
  answer 0.0791, lineage 10 rows
* What is the probability that gene NSFP1 has evidence for Alzheimer's disease (AD) in some reliable QTL dataset and evidence for progressive supranuclear palsy (PSP) in some reliable QTL dataset, but no single reliable QTL dataset provides evidence for NSFP1 for both Alzheimer's disease (AD) and progressive supranuclear palsy (PSP)?  
  answer 0.0272, lineage 35 rows

### H30 (levers 6)

Strict comparison of a gene's causal-SNP counts for AD and for PD.

* What is the probability that gene ARL17A has strictly more causal SNPs for Alzheimer's disease (AD) than causal SNPs for Parkinson's disease (PD)? For each disease, count the variants of that disease's GWAS whose nearest gene is ARL17A and that are causal SNPs of ARL17A for that disease.  
  answer 0.0268, lineage 31 rows
* What is the probability that gene MAPT-IT1 has strictly more causal SNPs for Alzheimer's disease (AD) than causal SNPs for Parkinson's disease (PD)? For each disease, count the variants of that disease's GWAS whose nearest gene is MAPT-IT1 and that are causal SNPs of MAPT-IT1 for that disease.  
  answer 0.3777, lineage 34 rows

### H31 (levers 6, 7)

Strict comparison of reliable-evidence datasets against causal SNPs for one gene, in paraphrase.

* For gene ABCF3 and Alzheimer's disease (AD), count on one side the trustworthy QTL datasets whose SMR test supports ABCF3 as a mediator of Alzheimer's disease (AD), and on the other side the variants of the Alzheimer's disease (AD) GWAS that lie nearest to ABCF3 and are truly causal variants of ABCF3 for Alzheimer's disease (AD). How likely is it that the first count is strictly larger than the second?  
  answer 0.1089, lineage 12 rows
* For gene ZNF646 and Alzheimer's disease (AD), count on one side the trustworthy QTL datasets whose SMR test supports ZNF646 as a mediator of Alzheimer's disease (AD), and on the other side the variants of the Alzheimer's disease (AD) GWAS that lie nearest to ZNF646 and are truly causal variants of ZNF646 for Alzheimer's disease (AD). How likely is it that the first count is strictly larger than the second?  
  answer 0.4730, lineage 21 rows

### H32 (levers 6, 7)

Non-strict comparison of non-brain against brain reliable evidence counts, in paraphrase.

* Split the QTL datasets into those of brain tissue and those of any other tissue. How likely is it that the trustworthy non-brain datasets whose SMR test supports gene ABCF1 as a mediator of Alzheimer's disease (AD) are at least as many as the trustworthy brain datasets that do so? (Both numbers may be zero.)  
  answer 0.9262, lineage 4 rows
* Split the QTL datasets into those of brain tissue and those of any other tissue. How likely is it that the trustworthy non-brain datasets whose SMR test supports gene ZDHHC13 as a mediator of frontotemporal dementia (FTD) are at least as many as the trustworthy brain datasets that do so? (Both numbers may be zero.)  
  answer 0.8092, lineage 10 rows

### H33 (levers 4, 5)

Conditional on exactly one reliable dataset (not at least two), that it is a brain dataset.

* Given that gene AC011816.1 has evidence for Alzheimer's disease (AD) in exactly one reliable QTL dataset, what is the probability that this dataset is a QTL dataset of brain tissue?  
  answer 0.5318, lineage 4 rows
* Given that gene APOC1 has evidence for Lewy body dementia (LBD) in exactly one reliable QTL dataset, what is the probability that this dataset is a QTL dataset of brain tissue?  
  answer 0.7494, lineage 8 rows

### H34 (levers 4, 5, 7)

Conditional on no blood backing, whose rows are part of the event, in paraphrase.

* Suppose we learn that no trustworthy blood-tissue QTL dataset supports gene AP000295.9 as a mediator of Alzheimer's disease (AD). In light of that, how likely is it that some trustworthy QTL dataset, of any tissue, does support it?  
  answer 0.0787, lineage 4 rows
* Suppose we learn that no trustworthy blood-tissue QTL dataset supports gene ZDHHC13 as a mediator of frontotemporal dementia (FTD). In light of that, how likely is it that some trustworthy QTL dataset, of any tissue, does support it?  
  answer 0.2179, lineage 10 rows

### H35 (levers 2, 5)

Conditional on at least two reliable datasets, over 25-80 rows, that a given dataset is one of them.

* Given that gene PVRIG has evidence for Alzheimer's disease (AD) in at least two reliable QTL datasets, what is the probability that the dataset 'Basalganglia_metaBrain' is reliable and is one of the datasets providing that evidence?  
  answer 0.0787, lineage 34 rows
* Given that gene RP11-259G18.3 has evidence for Parkinson's disease (PD) in at least two reliable QTL datasets, what is the probability that the dataset 'Brain_Anterior_cingulate_cortex_BA24' is reliable and is one of the datasets providing that evidence?  
  answer 0.9000, lineage 40 rows

### H36 (levers 3, 4)

Exists a drug that succeeds for all of its indications under a heading reached through parent links.

* What is the probability that at least one drug with an indication under 'Carotid Artery Diseases' succeeds for every one of its indications under 'Carotid Artery Diseases'? (A heading is under 'Carotid Artery Diseases' if it is 'Carotid Artery Diseases' itself or can be reached from 'Carotid Artery Diseases' by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.6421, lineage 3 rows
* What is the probability that at least one drug with an indication under 'Infratentorial Neoplasms' succeeds for every one of its indications under 'Infratentorial Neoplasms'? (A heading is under 'Infratentorial Neoplasms' if it is 'Infratentorial Neoplasms' itself or can be reached from 'Infratentorial Neoplasms' by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.9507, lineage 12 rows

### H37 (levers 1, 7)

At least k of six diseases backed, with datasets shared across diseases, in paraphrase.

* Of the six diseases Alzheimer's disease, Parkinson's disease, amyotrophic lateral sclerosis, frontotemporal dementia, Lewy body dementia and progressive supranuclear palsy, for how many does some trustworthy QTL dataset support gene AC016725.4 as a mediator? Give the probability that this number is at least 2.  
  answer 0.0240, lineage 6 rows
* Of the six diseases Alzheimer's disease, Parkinson's disease, amyotrophic lateral sclerosis, frontotemporal dementia, Lewy body dementia and progressive supranuclear palsy, for how many does some trustworthy QTL dataset support gene MGC57346 as a mediator? Give the probability that this number is at least 3.  
  answer 0.6653, lineage 7 rows

### H38 (levers 1, 4)

Every reliable brain dataset backing one gene also backs the other, and at least one does: shared rows.

* What is the probability that gene ABCA1 has evidence for Alzheimer's disease (AD) in at least one reliable QTL dataset of brain tissue, and that every reliable QTL dataset of brain tissue that provides evidence for Alzheimer's disease (AD) for ABCA1 also provides evidence for Alzheimer's disease (AD) for gene LRRC37A4P?  
  answer 0.1041, lineage 10 rows
* What is the probability that gene KLHL7-AS1 has evidence for Parkinson's disease (PD) in at least one reliable QTL dataset of brain tissue, and that every reliable QTL dataset of brain tissue that provides evidence for Parkinson's disease (PD) for KLHL7-AS1 also provides evidence for Parkinson's disease (PD) for gene CRHR1-IT1?  
  answer 0.6903, lineage 44 rows

### H39 (levers 3, 7)

At least two approved drugs of a gene work under a heading reached through parent links, in paraphrase.

* Among the approved drugs that act on gene PSMB10, how likely is it that two or more turn out to work for some indication that falls under 'Amyloidosis'? (A heading is under 'Amyloidosis' if it is 'Amyloidosis' itself or can be reached from 'Amyloidosis' by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.6855, lineage 7 rows
* Among the approved drugs that act on gene HDAC2, how likely is it that two or more turn out to work for some indication that falls under 'Lymphoma, T-Cell, Cutaneous'? (A heading is under 'Lymphoma, T-Cell, Cutaneous' if it is 'Lymphoma, T-Cell, Cutaneous' itself or can be reached from 'Lymphoma, T-Cell, Cutaneous' by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.5614, lineage 6 rows

### H40 (levers 1, 3, 6)

Strict comparison of drug counts under two headings, where shared drugs share indication rows.

* What is the probability that strictly more drugs succeed for at least one indication under 'Bone Diseases, Developmental' than succeed for at least one indication under 'Bone Diseases, Endocrine'? A drug counts at most once for each heading and can count for both. (A heading is under a heading K if it is K itself or can be reached from K by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.5501, lineage 16 rows
* What is the probability that strictly more drugs succeed for at least one indication under 'Malnutrition' than succeed for at least one indication under 'Deficiency Diseases'? A drug counts at most once for each heading and can count for both. (A heading is under a heading K if it is K itself or can be reached from K by going down one or more times from a heading to a heading directly below it in the MeSH disease hierarchy.)  
  answer 0.8158, lineage 9 rows

## Files opened or listed, and the commands that did it

Everything I opened, listed, read or wrote is inside `/private/tmp/a22_author/`.
I made no network call and no call to a language model. I ran no search of the
file system: no `find`, and no `grep -r`.

### Inputs from the folder

| File or directory | Command |
|---|---|
| `.` (listing), `BRIEF.md` | `cd /private/tmp/a22_author && ls -la && cat BRIEF.md` |
| `schema_mesh_E.txt`, `mesh_description.txt`, `style_examples.txt`, `earlier_texts.txt`, `data/` (listing) | `cat schema_mesh_E.txt mesh_description.txt style_examples.txt earlier_texts.txt; ls data` |
| `gold.py`, `hard_algebra.py`, `schema.txt` | `cat gold.py hard_algebra.py; diff schema.txt schema_mesh_E.txt` (I saw `schema.txt` only through the diff) |
| `data/*.parquet`: test_evidence, dataset_reliable, indication_success, snp_causal, drug_target, drug_approved, dataset_organ, mesh_parent, mesh_ancestor | read with pandas by my scripts, run as `PYTHONPATH=. /usr/local/bin/uv run --no-project --with dd --with numpy --with pandas --with pyarrow --with networkx python scratch/<script>.py` (see below) |

The scripts that read the parquet files:

* `scratch/explore.py` printed heads and summaries of all nine files.
* `gold.DB` and `gold_hard2.HardDB` read the uncertain, certain and
  `mesh_parent` tables in `scratch/explore2.py`, `feas.py`, `check.py`,
  `dump.py` and `report.py`.
* `scratch/check.py` also reads `mesh_ancestor.parquet` (for the closure check)
  and the four uncertain tables (for the key count).

### Files I wrote, and commands run on them

* **Written with the Write or Edit tools:** `gold_hard2.py`,
  `questions_hard2.py`, and in `scratch/`: `explore.py`, `explore2.py`,
  `feas.py`, `check.py`, `dump.py`, `report.py`, `report_head.md` and
  `report_tail.md`.
* **Written by my scripts or by shell redirection:**
  * `scratch/check_log.txt`, written by `check.py` through shell redirection;
  * `scratch/c1.json` and `scratch/c2.json`, written by `dump.py`;
  * `scratch/report_body.md`, written by `report.py`;
  * `__pycache__/`, created by Python when it imported the modules.
* **`author_report.md`** was built with
  `cat scratch/report_head.md scratch/report_body.md scratch/report_tail.md > author_report.md`.
  A first version was then edited in place with `sed -i ''`.
* **Read back:**
  * `scratch/report_body.md`, with `head -25` and then the Read tool;
  * `questions_hard2.py`, with the Read tool (lines 150-285);
  * `scratch/check_log.txt`, with `grep -E`;
  * `author_report.md`, with `grep -c '^### H'`.
* **Compared:** `scratch/c1.json` and `scratch/c2.json`, with `cmp`.
* **Final listing:** `ls`, of the folder.

### Failed attempts (nothing was created, read or run)

* **Three shell here-documents failed** with "can't create temp file for here
  document: operation not permitted":
  1. `cat > /tmp/a22_explore.py <<'EOF' ...`, which aimed to write a script
     outside the folder;
  2. `cat > scratch/explore.py <<'EOF' ...`, inside the folder;
  3. `python3 - <<'X' ...`, an empty here-document.

  The shell's own temporary file for a here-document lives outside the folder
  and was refused, so no file was created. After that I wrote all scripts with
  the Write tool into `scratch/`.
* **`timeout 590 ...`** failed with "command not found", so nothing ran.

### Python environment

`uv run` loaded Python and the packages dd, numpy, pandas, pyarrow and networkx
from its own cache, as the brief prescribes. I did not open those files. Their
paths appeared only in `dd` tracebacks, printed when my time limit interrupted
a BDD computation.
