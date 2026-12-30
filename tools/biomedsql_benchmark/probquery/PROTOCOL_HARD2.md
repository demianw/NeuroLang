# Protocol: NeuroLang against SQL on the second set of harder templates (H21-H40)

Frozen on the date of `PROTOCOL_HARD2.at` (UTC), from the draft of 2026-12-26 (`PROTOCOL_HARD2_DRAFT.md`), which the owner approved on 2026-12-26 with the settings below and the stop rule. The two points the draft left open were decided by the owner on 2026-12-30 (section "Decisions of 2026-12-30"). The owner approved the runs with qwen-3.8-27b on ILAAS only, billed 0 USD, on 2026-12-30. No model has seen the 120 scored questions when this text is frozen. No scored call is made before the commit that holds this text is pushed.

## Question

To claim that an agent writes a probabilistic language as well as SQL, the claim must hold on questions that were not used to tune anything. On the first 20 harder templates, NeuroLang was less accurate than SQL told to compute, by 0.158 in the first run. Since then the engine and the syntax were revised. Hence this protocol asks, on 20 other templates, whether the revised NeuroLang is as accurate as SQL, and whether it gives fewer wrong numbers.

## Questions

The questions are templates H21 to H40, with 6 scored instances each, that is, 120 questions, and 2 development instances each, that is, 40. A separate author wrote them without access to NeuroLang, the arms or any result, and blind readers checked that each has one reading. The reference answers come from exact code that uses no engine under test. The five question files are unchanged since 23 December: their hashes equal those of `amend22/FROZEN.sha256`, and they are listed again in `FROZEN_HARD2.sha256`.

## What was known before

The templates are not untouched, and the article will say so.

- On 24 December, qwen-3.8-27b answered the 40 development questions on earlier engines. It was right on 19 of 40 with the engine of the first set, on 29 of 40 with the engine of that day and its default solvers, and on 28 of 40 in SQL told to compute.
- We read the failures of these development runs. 27 of the 52 failed NeuroLang questions compared two counts, 8 conditioned on a count and 7 used a negation.
- After this reading, the language changed: a negation that is a whole disjunct, a comparison of the count after `//`, counts over listed values, the syntax in which `//` always reads as "given", and clearer error messages. Some of these changes answer failures seen on the development questions.
- No model has answered any of the 120 scored questions, and no instance was redrawn.

Hence a gain on these templates would show that the revised language answers this kind of question. It would not show a gain on templates nobody has looked at. The development figures suggest a result close to SQL, with no assurance of a gain.

## Arms

All arms use qwen-3.8-27b on ILAAS at temperature 0, at most 25 replies, at most 8,000 tokens a reply, the tables with the MeSH hierarchy, and **three runs of each question**.

| Arm | What the agent writes | Engine | Questions |
|---|---|---|---|
| N | NeuroLang, new syntax, the engine's default solvers (lifted solvers, then model counting) | NeuroLang e8c166cac | H21-H40 |
| S | SQL told to compute the probability in the query (S1E) | DuckDB | H21-H40 |
| P | ProvSQL (S3), as in the first set | ProvSQL | H21-H40 |
| NL | as N, with the lifted solvers alone | NeuroLang e8c166cac | H21-H40 |
| NB | as N | NeuroLang e8c166cac | H1-H20, **not blind** |

The engine is NeuroLang commit e8c166cacfde1b331b4b7b47fe1b033373557606 (`hard2/ENGINE`): a051f90a6, the commit of the frozen region protocol, with pull request 1847, the pin of the region protocol (`amend27/ENGINE`). It was set before any model call of this protocol and is not changed during the runs.

The guidance of arms N, NL and NB has two parts. The first is the language reference shipped with the pinned commit (`results/hard2/prompts/N_reference.txt`). The second is the dataset guidance of the first set (`N_guidance_v3.txt`), with its forms rewritten mechanically to the new syntax by `hard2/h2_run.py` (`amend23_replay.translate`, then `n5/given_syntax.py`; output `N_guidance.txt`). The prompts of S and P are byte-identical to those of the first set (`results/hard2/prompts/README.txt`).

## Readings

A record is right if its number is within 0.001 of the reference, a wrong number if it is further, and no answer otherwise. No answer counts as not right.

- **Primary 1, share right, N minus S.**
- **Primary 2, share of wrong numbers, N minus S.**

The outcome of a question is its mean over the three runs. The interval that carries the reading is at 95%, from 10,000 draws of templates and then of questions inside each (seed 5). The interval over questions alone (questions redrawn inside each template) is printed beside it and carries no reading.

| Primary 1 | What we write |
|---|---|
| Interval wholly above 0 | NeuroLang is more accurate than SQL on these templates |
| Lower end above −0.05 | NeuroLang is as accurate, within 5 points |
| Interval wholly below 0 | **A loss: NeuroLang is less accurate, as on the first set** |
| Anything else | Not settled |

Primary 2 is read the same way with the sign reversed: an interval wholly below 0 is a gain (fewer wrong numbers), an upper end below +0.05 is "as few, within 5 points", an interval wholly above 0 is a loss on wrong numbers, anything else is not settled. The rows of each table are applied in order, and the first that holds gives the reading. Both readings are reported together, whatever they are, and a gain on one does not stand for the other. The result is called a **loss for H1** if Primary 1 is a loss, or if Primary 1 is not a gain and Primary 2 is a loss. The margin of 5 points is the one of the region tests.

**Secondary readings, fixed now:** N minus P on both outcomes; each run alone, N minus S; where the missing answers come from, by arm; and the right answers that come from programs that are wrong on altered copies of the tables, counted for every arm with the code of the checker experiment. The last needs that code adapted to H21-H40 (it is tied to the reference functions and altered databases of H1-H20); it is done later, after its adaptation is written down, and it is reported as done after the runs. Arm NL is printed without a reading (NL minus S, N minus NL). Arm NB is analysed apart, against the first set's published QG and S1E, and changes no published number.

The secondary reading of the draft that grouped the templates by whether their reference program is answered by the lifted solvers is **dropped** (decision 2 below).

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

## Decisions of 2026-12-30 (the owner's go-ahead on the written recommendations)

1. **Leak check: four stock phrases exempted.** The check of the guidance (`hard2/leaks_h2.py`) looks, in each part of the guidance of N, NL and NB and for each scored question, for (1) five consecutive words shared with the question, (2) a reference answer and (3) an entity the question names. Check (1) now exempts these four phrases, verbatim (after lowering the case and keeping letters and digits only), each only in the part where it was found:
   - "is the probability that the" (in the language reference only)
   - "is the probability that at" (in the language reference only)
   - "the probability that at least" (in the language reference only)
   - "is a causal snp of" (in the dataset guidance only)

   Why: the first three are the generic wording of a probability question, shared by the shipped language reference with 48 scored questions (templates H22, H24, H25, H26, H27, H28, H35, H36); the fourth comes from the description of the tables, which the S and P prompts hold as well, and it is shared with the 6 questions of H23. None of them holds an answer, and none names an entity of a question. Their hits are still printed, apart, in `results/hard2/leaks.txt`. Every other five-word phrase still fails the check, and checks (2) and (3) are unchanged. With this exemption the check passes (`results/hard2/leaks.txt`, "LEAK CHECK: PASSED"); a hit outside the four phrases would stop the work.
2. **The reading by solver class is dropped.** No reference program exists for H21-H40, and none is written. The secondary reading that grouped the templates by whether the reference program is answered by the lifted solvers is not computed, and the analysis says so.

## Steps before any scored call

1. The question files, the runner, the analysis script and this text are committed by path; the hashes are in `FROZEN_HARD2.sha256`, which every scored job checks before it starts.
2. Engine check with no model call. No reference program exists for H21-H40; the check ran, as gate 2 of amendment 22, the reference programs of H1-H20 and every stored right program (development runs of 24 December on H21-H40, the three scored QG runs on H1-H20), rewritten to the new syntax, with both solver settings: no wrong number (`results/hard2/replay.txt`, "ENGINE CHECK: PASSED").
3. The leak check passes with the exemption of decision 1 (`results/hard2/leaks.txt`).
4. The commit with this text and `PROTOCOL_HARD2.at` is pushed.
5. The 40 development questions run once on each of the arms N, NL, S and P, to check that the records are complete and that the stop rule finds nothing. Their accuracy changes nothing. The stop rule applies to them.
6. The scored cells start.

If a step fails, the work stops and is reported.

## Runs

One Slurm job per cell (an arm and a run; `margaret/h2s_cell.sbatch`, `hard2/cell.py`), all named `h2s_cell`, on Margaret, from `/scratch/dwasserm/nl_hard2`. Each cell is one ILAAS client. **At most 4 clients of this experiment run at once**, because ILAAS allows about 300,000 tokens a minute in total and two other experiments share it (one client uses about 23,000 tokens a minute, `results/hard2/tokens.txt`); the draft's 8 is lowered to 4 for that reason. The client retries rate-limit and server errors itself, waiting as the server asks or longer and longer (at most 6 attempts). The 15 scored cells (5 arms, 3 runs) run in 4 lanes of cells one after the other; each lane mixes arms, so that every arm meets the same load of the model server (the owner's addition of 2026-12-26). A relaunched cell resumes at its first question without a record. A runner watchdog writes a record without an answer when no record comes for 7,200 s, twice the longest question of the first set.

**Reruns.** Only a question lost to a failure of the model service (an `LLMError`: HTTP 5xx, a timeout of the service, rate limits that exhaust the client's retries) is rerun, once, in a `-rerun` folder; the rerun record replaces the failed one in the readings, and the list of such questions is reported. Nothing else is rerun.

## Stop rule for failures of the language

The owner set this rule for every run. Every NeuroLang record (arms N, NL, NB, development and scored) that ends in an internal error, a refusal, a timeout or a wrong number is read and put in one class:

- **(a)** the agent's program states another question;
- **(b)** a documented refusal, a time limit, or a failure of the model service;
- **(c)** the language is at fault: an internal error of the engine, a valid program given a number other than its possible-worlds value, or a valid program refused against the documentation.

On the first class (c) record, all jobs of this experiment are cancelled, a minimal reproduction is written and checked on the pinned engine, an issue is opened on the NeuroLang repository, and the owner decides. A wrong number from a valid program always stops the runs. Two issues already open on the NeuroLang repository, numbers 1851 and 1852, do not stop the runs: their records are counted, by issue, and the runs go on.

Mechanically: as each NeuroLang record is written, a guard in `hard2/cell.py` searches it for an internal error (a Python exception that is not a refusal of the engine, or a traceback). On a hit it writes `STOP` and cancels every job of this experiment at once (`scancel -n h2s_cell`); the hit is then read, and if it is of class (a) or (b), or one of the two open issues, its record is written to a list of cleared records (`/scratch/dwasserm/nl_hard2/CLEARED`, outside the frozen files, one `folder id` line each), which the guard skips, and the cells resume on the same files (a question that was cut by the cancellation has no record and is asked again from its start). The cleared list is reported with the results. Other failures are read as each file completes, with `hard2/triage_h2.py`.

A stopped run continues only on the owner's decision, in one of two ways that this text fixes now. Either the frozen run resumes as it is, and the error counts against NeuroLang. Or the engine is fixed, the protocol is frozen again on the new commit, every arm starts again from zero, and the article says that the engine changed after scored questions were seen. The stopped records are kept and reported in both cases. No analysis is computed from stopped files.

## Analysis

`hard2/analysis_h2.py` writes `results/hard2/analysis.txt` and `results/hard2/macros.tex` (prefix `\hT`), from the result files only. It reproduces the first set's interval of `power.txt` (-0.158, [-0.350, +0.042], [-0.242, -0.075]) with `--check-first-set`. The counts of the stop-rule classes and of the two open issues are written by a script from the triage, with the record ids.

## Not claimed, whatever comes out

- That the templates are untouched by the revisions.
- That one LLM stands for others.
- That questions written by our group stand for questions written by others.

## Cost and time

Qwen on ILAAS is billed 0 USD. The scored runs are 1,800 records (5 arms, 120 questions, 3 runs) and the development runs 160; one to two days or more on Margaret with four clients. No other model is called.
