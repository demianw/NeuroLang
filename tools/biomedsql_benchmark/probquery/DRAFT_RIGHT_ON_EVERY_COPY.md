# DRAFT — NOT FROZEN — a proposed secondary reading: "right on every copy"

This file is a draft. It is not part of `PROTOCOL_HARD2_V4.md` and applies to nothing until the owner accepts it and a later freeze adds it, before the first scored call. The scored run is on hold until then.

## The reading

- The **primary reading is unchanged**: an answer is right when it is within 1e-3 of the reference answer on the original tables, as frozen.
- **Secondary reading, pre-specified: "right on every copy."** An answer counts as right on every copy when:
  - it is right on the original tables, and
  - the arm's final program, re-executed with no model call on each altered copy of the tables, gives an answer within 1e-3 of the reference computed on the same copy.
- It is reported **for each kind of copy apart** (probabilities only; rows added and deleted) **and for both kinds together** (right on the original and on all six copies).
- **Which value is the arm's answer on a copy.** This rule is fixed before any copy is read, and applied the same way on the original tables and on every copy, in both languages (`hard2/replay_copies_h2.py`, `items`, `answer_cell`, `sql_answer`). It follows `h2/recheck.py` of PR 1405 (branch `feat/biomedsql-engine`, commit e91be10fd) where that script's rule fits:
  - **NeuroLang:** the harness evaluates the record's final program and takes its one row's last number (`datalog_agent.DatalogArm.evaluate`). The replay evaluates the same program the same way.
  - **SQL:** the harness takes the number the model submits in its reply. The program is the last `run_sql` call of the record whose result holds that number, at the precision the number was written with: within 0.51 units of its last written digit, at least 1e-9 (recheck.py's `printed`). The answer cell is named by its column and the non-numeric values of its row (and by its rank among rows sharing those values). On a table set the replay runs that query and reads:
    - a one-row result, when the original result had one row: that row, whatever its names (as recheck.py);
    - an empty result: 0 (no row supports the event; as recheck.py);
    - otherwise the row with the same names and rank. A missing row is an error, so not right.
  - A SQL record whose number appears in no query result is "not replayable". The model computed it outside SQL, for example by arithmetic in its reply.
  - The answer is not read from the last query that ran, and not from one fixed cell.
  - Not taken from recheck.py: its match of a cell by "the same string words" (the rule above names the row by its non-numeric values instead).
- **Check of the rule on the original tables.** The replay of each record on the original tables must give its recorded answer. Every record where it does not is listed (`report_*.txt`, first list).
- **Proposed: a record that cannot be replayed counts as not right** in this reading, in every language (SQL: no query result holds the submitted number; NeuroLang: the final program, evaluated again on the original tables, does not give the recorded answer). The number of such records is reported apart, per arm and run (column "not replayable"). The primary reading is not affected.
- **Proposed: a copy where the reference is 0 or 1** (the alteration removed every row that supports the event, or made it certain) is left out for that question: the question is read on its other copies. **This leave-out rule was written after seeing the counts of such references in the trial below.** The results are therefore always given both ways: with those (question, copy) pairs left out, and with them read like any other copy. The count of pairs left out is reported.
- **Reported with the rows copies:** per copy, how many questions have a reference answer unchanged by the copy (within 1e-3 of the original). On those questions that copy tests nothing.
- A memory or time stop on a copy (the per-query limit of 16,000 MB and 300 s, measured as in the protocol) counts as not right. Stops are reported apart, per arm, memory and time separately.
- The reading is reported per arm and per run:
  - the share right on every copy (per kind, and both kinds);
  - the share right on the original but not on every copy;
  - the share not replayable (counted not right, reported apart).
- It uses the same draws and verdict tables as the primary reading. Its difference between arms is reported as secondary; no verdict of the primary readings depends on it.

## The copies, fixed beforehand

- Built by `hard2/copies_h2.py` from the frozen tables; all parameters sit in one place at the top of that file (`KINDS`, `TABLES`, `NOT_PROTECTED`). The protocol would freeze their sha256 (`copies.json`).
- **Proposed: 3 copies of each kind, at the sizes below** (the sizes of the trial).
- **Kind "probabilities"** (K = 3; seeds 101, 102, 103): the rows are identical. Each probability of the four probabilistic tables (`build_tables.UNCERTAIN`: `test_evidence`, `dataset_reliable`, `indication_success`, `snp_causal`) becomes `sigmoid(logit(p) + 0.5 z)`, with z standard normal per row. A probability of 1 stays 1.
- **Kind "rows"** (K = 3; seeds 201, 202, 203): the probabilities of the rows kept are identical; in `test_evidence`, `snp_causal` and `indication_success`:
  - each row is deleted with probability 0.10, except a row that one question names whole (each of its key values a parameter of that question, for example the dataset, gene and disease of "is dataset d one of the datasets with evidence for g in D?");
  - every entity a question names is kept: an entity (gene, drug, MeSH heading, dataset; not the six diseases) whose rows would all be deleted keeps one of them, drawn at random;
  - 10% new rows are added: a row drawn at random with one of its key columns (drawn at random) replaced by a value drawn from that column; its probability drawn from the table's probabilities below 1; a key already present is drawn again.
  - `dataset_reliable` is unchanged.
- **Unchanged in both kinds:** the deterministic tables, the MeSH tables and ontology (copied byte for byte), and the five BiomedSQL tables (read from their own directory, `build_tables.DB`, not copied).
- The builder takes its questions' parameters as an argument (`build(out_dir, named)`), so the refused and many-gene experiment, on the same tables, can call it unchanged.
- **The reference on a copy** is the reference program of the question (`gold_hard2.TEMPLATES` / `gold_hard.TEMPLATES`, exact by BDD) run on the copy (`hard2/replay_copies_h2.py ref`).
- **The replay:** `hard2/replay_copies_h2.py run`. It is one process per table set, with the arm's engine or database built on that set and each program under the per-query limit (`hard2/query_limits.py`).

## Prompt variants (prepared, not frozen)

- **Variant A:** the prompts unchanged (`results/hard2/prompts_v4/`).
- **Variant B:** one sentence, identical in every arm (NeuroLang N and NL, SQL, ProvSQL), added as the last paragraph of the system prompt:
  > Your program must also give the right answer on other tables with the same schema: do not write rows or values read from the tables into it.
  - Added at run time by `hard2/prompt_variant_b.py` (`apply()`), which wraps the three prompt builders; no frozen file changes. `hard2/test_prompt_variant_b.py` checks, without a model, that the system message each arm builds ends with the sentence, once, and that A holds none of it (`results/hard2/test_prompt_variant_b.txt`: all pass). No cell runner calls `apply()` yet: wiring it in belongs to the freeze that would adopt B.
  - The leak check's gate covers the two guidance parts of N and NL, which B does not change, so its PASSED holds by construction; the informative result is that its output for B is identical to A's below the first line (only the S and P prompts, printed for information, gain the sentence). Its prompts: `results/hard2/prompts_b/`; its leak check: `results/hard2/leaks_b.txt`; the comparison with A and the sha256 of both sets: `results/hard2/prompts_b_vs_a.txt`.
- **What B does to comparability with the first 20 templates.** The first set (H1-H20) was run with prompts without the sentence. If the new set is run with B:
  - a difference between the two sets mixes the effect of the sentence with the effect of the templates; it cannot be read as a template effect alone;
  - the contrast between languages within the new set stays clean: every arm reads the same sentence.
  - Under A, comparability with the first set is as frozen, and the reading measures how often programs hold on other tables when the agent is not told to make them hold.

## Trial without a model (not frozen)

All in `results/hard2/copies2/` (the copies of both kinds in `/private/tmp/nl-hard2-copies2/`, not in git). The first trial, with one kind combining both alterations, is kept in `results/hard2/copies/`, not used.

- **References** (`refcheck.txt`, 400 questions: H21-H40 and H1-H20):
  - On the original tables they equal the frozen gold, 400 of 400. The longest computation on a copy is 2.8 s.
  - **Probabilities copies:** no reference at 0 or 1. Within 1e-3 of the original answer: 4, 2, 2 of 160 (H21-H40) and 3, 0, 5 of 240 (H1-H20). Median change 0.024-0.036.
  - **Rows copies: two trial criteria are not met.**
    - References at 0 or 1: 6, 4, 3 of 160 (H21-H40) and 13, 5, 7 of 240 (H1-H20). Deleted rows remove every row that supports the event (or make it certain). The leave-out rule above is a proposal written after seeing these counts; the SQL results are given with and without it.
    - Answers that do not move: within 1e-3 of the original on rows-1, rows-2, rows-3: 50, 60, 51 of 160 (H21-H40) and 92, 100, 111 of 240 (H1-H20). For those questions a rows copy tests nothing. Median change 0.018-0.026 (H21-H40), 0.002-0.009 (H1-H20).
  - An earlier version of the rows kind (named entities' rows never deleted; added rows with any probability) left about two thirds of the answers unchanged and added certain rows; it was replaced before any program was replayed on it.
- **SQL dry run** (`report_sql.txt`; without the leave-out rule `report_sql_keep_degenerate.txt`): the stored SQL records of the first set (S1E, three runs, H1-H20; 358 records with an answer), on the original tables and the six copies.
  - The rule reproduces the recorded answer on the original tables for 349 of the 358 records. The 9 others (2, 3, 4 in the three runs) hold a number found in no query result (computed outside SQL): not replayable, counted not right.
  - Right on the original tables: 85, 89, 81 in the three runs (rep2, rep3, run 1).
  - Right on the original and every probabilities copy: 65, 66, 62.
  - Right on the original and every rows copy: 55, 56, 53 with the leave-out rule (14 question-copy pairs left out per run); 48, 49, 45 without it.
  - Right on the original and every copy of both kinds: 52, 52, 48 with the rule; 45, 45, 41 without it.
  - No question had all three rows copies left out.
  - No query was stopped by the memory or time limit.
  - Most programs lost on the probabilities copies carry the probabilities as literal numbers (for example H10-1: `SELECT 0.81 * (1 - POWER(1-0.0874,2)) ...`); they give the same value on every copy.
- **NeuroLang dry run** (`report_datalog.txt`): the 444 programs of the engine check in the default setting (204 reference programs of H1-H20 and 240 stored agent programs), compared with the answer each program recorded (`pin_answer`), not with the engine check's own output. It runs after the NeuroLang development lanes end (one NeuroLang process at a time), each table set in its heavy-queue turn and under the experiment lock. Not yet run.

## Proposals for the owner to confirm

- 3 copies of each kind, at the sizes built (σ = 0.5; 10% deletion and 10% addition).
- The two kinds reported separately and together.
- Results given both with and without the (question, copy) pairs whose reference is 0 or 1; the leave-out rule was written after seeing the counts.
- A record that cannot be replayed counts as not right, in every language; the number of such records reported apart.
- Per rows copy, the number of questions whose reference answer it leaves unchanged (within 1e-3).
- Still open: variant A or B for the new set.
