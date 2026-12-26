# Draft protocol: NeuroLang against SQL on the second set of harder templates

Draft of 2026-12-26, approved by the owner on 2026-12-26 with the settings recommended below and the stop rule. Not frozen yet. No model has seen the 120 scored questions. This text replaces the draft of amendment 22, whose scored runs never started.

## What needs your approval

1. The protocol below, with qwen-3.8-27b only, billed 0 USD.
2. The solver setting of the NeuroLang arm, choice 1 at the end.

Sonnet 5.5 is not part of this approval. It would follow as a separate request, with its cost, once the Qwen result is known.

## Question

To claim that an agent writes a probabilistic language as well as SQL, the claim must hold on questions that were not used to tune anything. On the first 20 harder templates, NeuroLang was less accurate than SQL told to compute, by 0.158 in the first run. Since then the engine and the syntax were revised. Hence this protocol asks, on 20 other templates, whether the revised NeuroLang is as accurate as SQL, and whether it gives fewer wrong numbers.

## Questions

The questions are templates H21 to H40, with 6 scored instances each, that is, 120 questions, and 2 development instances each. A separate author wrote them without access to NeuroLang, the arms or any result, and blind readers checked that each has one reading. The reference answers come from exact code that uses no engine under test. The five question files are unchanged since 23 December, and their hashes equal those recorded then.

## What was known before

The templates are not untouched, and the article will say so.

- On 24 December, qwen-3.8-27b answered the 40 development questions on earlier engines. It was right on 19 of 40 with the engine of the first set, on 29 of 40 with the engine of that day and its default solvers, and on 28 of 40 in SQL told to compute.
- We read the failures of these development runs. 27 of the 52 failed NeuroLang questions compared two counts, 8 conditioned on a count and 7 used a negation.
- After this reading, the language changed: a negation that is a whole disjunct, a comparison of the count after `//`, counts over listed values, the syntax in which `//` always reads as "given", and clearer error messages. Some of these changes answer failures seen on the development questions.
- No model has answered any of the 120 scored questions, and no instance was redrawn.

Hence a gain on these templates would show that the revised language answers this kind of question. It would not show a gain on templates nobody has looked at. The development figures suggest a result close to SQL, with no assurance of a gain.

## Arms

All arms use qwen-3.8-27b at temperature 0, at most 25 replies, the tables with the MeSH hierarchy, and three runs of each question.

| Arm | What the agent writes | Engine |
|---|---|---|
| N | NeuroLang, new syntax | Commit a051f90a6, the one of the frozen region protocol |
| S | SQL told to compute the probability in the query | DuckDB |
| P | ProvSQL | ProvSQL, as in the first set |

The guidance of arm N has two parts. The first is the language reference shipped with the pinned commit. The second is the dataset guidance of the first set, with its forms rewritten mechanically to the new syntax. Before the freeze, a script checks that neither part shares five consecutive words with a scored question or holds a reference answer. The prompts of S and P are those of the first set.

## Readings

A record is right if its number is within 0.001 of the reference, a wrong number if it is further, and no answer otherwise. No answer counts as not right.

- **Primary 1, share right, N minus S.**
- **Primary 2, share of wrong numbers, N minus S.**

The outcome of a question is its mean over the three runs. The interval that carries the reading is at 95%, from 10,000 draws of templates and then of questions inside each. The interval over questions alone is printed beside it.

| Primary 1 | What we write |
|---|---|
| Interval wholly above 0 | NeuroLang is more accurate than SQL on these templates |
| Lower end above −0.05 | NeuroLang is as accurate, within 5 points |
| Interval wholly below 0 | **A loss: NeuroLang is less accurate, as on the first set** |
| Anything else | Not settled |

Primary 2 is read the same way with the sign reversed: an interval wholly above 0 is a loss on wrong numbers. Both readings are reported together, whatever they are, and a gain on one does not stand for the other. The result is called a loss for H1 if Primary 1 is a loss, or if Primary 1 is not a gain and Primary 2 is a loss.

Secondary readings, fixed now: N minus P on both outcomes; each run alone; the templates grouped by whether the reference program is answered by the lifted solvers; where the missing answers come from; and the right answers that come from programs that are wrong on altered copies of the tables, counted for every arm with the code of the checker experiment.

## Power

The test settles only a large difference. If the new templates vary as the first 20 did, the interval over templates has a half-width of about 0.196.

| True difference in share right | Read as more accurate | Lower end above −0.05 |
|---|---|---|
| 0.00 | not computed | 7% |
| +0.05 | 7% | 17% |
| +0.10 | 17% | 32% |
| +0.15 | 32% | 52% |
| +0.20 | 52% | not computed |
| +0.30 | 85% | not computed |

A true loss of 0.20 would be read as a loss in 52% of cases. These figures are in `power.txt`, written by `power.py` from the analysis of the first set. They use the spread of its first run and the old engine, which is an assumption. The interval over questions is narrower, with a half-width of about 0.083, and it does not carry the reading, because the claim is about templates.

Hence the most likely outcome of this test is "not settled", unless NeuroLang gains or loses about 0.25 or more.

## Steps before any scored call

1. The question files, the runner and the analysis script are committed by path.
2. The reference programs are run on the pinned engine with no model call. A wrong number stops the work.
3. The leak check of the guidance passes.
4. The 40 development questions run once on each arm, to check that the records are complete. Their accuracy changes nothing.
5. The protocol is frozen with its hashes, pushed, and you give the go.

If a step fails, the work stops and I report.

## Stop rule for failures of the language

The owner set this rule for every run. During the development and scored runs, each NeuroLang record that is not right is read as soon as its file is complete. If the cause is an error of the language or of the engine, as opposed to a program that states another question or a query that the engine refuses with a correct message, the runs of this experiment stop. The error is reported to the owner with an issue on the NeuroLang repository that holds a minimal reproduction. No analysis is computed from the stopped files.

A run continues only on the owner's decision, in one of two ways that this text fixes now. Either the frozen run resumes as it is, and the error counts against NeuroLang. Or the engine is fixed, the protocol is frozen again on the new commit, every arm starts again from zero, and the article says that the engine changed after scored questions were seen. The stopped records are kept and reported in both cases.

## Not claimed, whatever comes out

- That the templates are untouched by the revisions.
- That one LLM stands for others.
- That questions written by our group stand for questions written by others.

## Cost and time

Qwen is billed 0 USD. With the fourth arm and the first 20 templates, the runs are 1,800 records, one to two days on Margaret with four clients, which is my estimate from the earlier runs. Sonnet 5.5 on the same arms, one run, would cost about 70 USD, from the cost per question on the first set. It is not requested here.

## Settings chosen by the owner

1. **Solvers of arm N:** the engine as shipped, which tries the lifted solvers and then model counting. A fourth arm, NL, has the lifted solvers alone.
2. **The first 20 templates again:** arm N also runs on them, three runs, labelled as not blind, since the revisions were made after reading their failures. It changes no published number.
3. **The margin of 5 points** for "as accurate" is the one of the region tests.

## Implementation, added before the freeze (no design choice above is changed)

Not frozen. This section adds file names and step outputs only; the points marked **open** need the owner's decision before the freeze.

- **Engine.** NeuroLang commit e8c166cac (`hard2/ENGINE`): a051f90a6 with pull request 1847, the pin of the region protocol (`amend27/ENGINE`), set before any model call of this protocol. Built on Margaret in `/scratch/dwasserm/nl_hard2` by `margaret/h2s_setup.sh`: Python 3.12, the dependency lock of amendment 27 (`hard2/requirements.txt`), duckdb 2.0.1, psycopg 3.3.9 (`hard2/venv_freeze.txt`). Default solvers of arm N: `results/hard2/solvers.txt`. `engine.py` reads `PQ_SOLVERS=default` (N) or keeps the lifted solvers (NL).
- **Guidance of N and NL.** Part 1: the reference shipped with the engine (`results/hard2/prompts/N_reference.txt`). Part 2: the guidance of the first set (`N_guidance_v3.txt`), rewritten by `hard2/h2_run.py` with `amend23_replay.translate` then `n5/given_syntax.py` (`N_guidance.txt`). The prompts of S and P are byte-identical to the first set's (`results/hard2/prompts/README.txt`).
- **Step 2.** No reference program exists for H21-H40. The check ran, as gate 2 of amendment 22, the reference programs of H1-H20 and every stored right program (development runs of 24 December on H21-H40, the three scored QG runs on H1-H20), rewritten to the new syntax, with both solver settings: no wrong number (`results/hard2/replay.txt`).
- **Step 3.** `hard2/leaks_h2.py`, output `results/hard2/leaks.txt`. **Open:** see below.
- **Runs.** One Slurm job per cell (`margaret/h2s_cell.sbatch`, `hard2/cell.py`), all named `h2s_cell`. The cells of all arms and runs run side by side, interleaved, so that every arm meets the same load of the model server (the owner's addition of 2026-12-26), at most 8 ILAAS clients of this experiment at once; one client uses about 23,000 tokens a minute (`results/hard2/tokens.txt`) and the server reports limits of 300,000 or 1,000,000 tokens a minute (`results/hard2/ilaas_burst.txt`). A runner watchdog writes a record without an answer when no record comes for 7,200 s, twice the longest question of the first set.
- **Stop rule.** As each NeuroLang record is written, a guard searches it for an internal error (a Python exception that is not a refusal of the engine, or a traceback). On a hit it writes `STOP` and cancels every job of this experiment at once (`scancel -n h2s_cell`); the hit is then read, and if the language is not at fault the cells resume on the same files. Other failures are read as each file completes (`hard2/triage_h2.py`).
- **Analysis.** `hard2/analysis_h2.py` writes `results/hard2/analysis.txt` and `results/hard2/macros.tex` (prefix `\hT`). It reproduces the first set's interval of `power.txt` (-0.158, [-0.350, +0.042], [-0.242, -0.075]). The verdict rows are applied in order, the first that holds gives the reading. Arm NL is printed without a reading. Arm N on H1-H20 is printed apart, against the first set's QG and S1E.
- **Right answers from wrong programs.** The code of the checker experiment (`h2/`) is tied to the templates H1-H20 (their reference functions, their altered databases and the rule that drops a database contradicting a question). This reading is done later, after its adaptation to H21-H40 is written down.

### Open points for the owner

1. **Leak check, five words in a row.** It fails on stock phrases only: the shipped reference shares "is the probability that the / at" and "the probability that at least" with 48 scored questions, and the guidance shares "is a causal SNP of" with the 6 questions of H23; the latter comes from the description of the tables that the S and P prompts also hold. No part holds a reference answer or names an entity of a question. Either the check stands, and the work stops; or phrases also found in the S prompt and in the shipped reference are exempted, with the hits listed.
2. **Templates grouped by whether the reference program is answered by the lifted solvers.** No reference program exists for H21-H40. Either references are written now, before any scored call, by someone who has not seen the answers of the runs, or this secondary reading is dropped, or it is replaced by the share of each template's development answers of NL.
