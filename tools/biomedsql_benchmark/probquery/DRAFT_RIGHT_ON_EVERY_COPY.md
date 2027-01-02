# DRAFT — NOT FROZEN — a proposed secondary reading: "right on every copy"

This file is a draft. It is not part of `PROTOCOL_HARD2_V4.md` and applies to nothing until the owner accepts it and a later freeze adds it, before the first scored call. The scored run is on hold until then.

## The reading

- The **primary reading is unchanged**: an answer is right when it is within 1e-3 of the reference answer on the original tables, as frozen.
- **Secondary reading, pre-specified: "right on every copy."** An answer counts as right on every copy when:
  - it is right on the original tables, and
  - the arm's final program, re-executed with no model call on each of K altered copies of the tables, gives an answer within 1e-3 of the reference computed on the same copy.
- **Which value is the arm's answer on a copy.** This rule is fixed before any copy is read, and applied the same way on the original tables and on every copy (`hard2/replay_copies_h2.py`, `items`, `answer_cell`):
  - **NeuroLang:** the harness evaluates the record's final program and takes its one row's last number (`datalog_agent.DatalogArm.evaluate`). The replay evaluates the same program the same way.
  - **SQL:** the harness takes the number the model submits in its reply. The replay looks for the query whose result gave that number: the last `run_sql` call of the record whose result has a cell equal to it, at the precision the number was written with. That cell is named by its column and the non-numeric values of its row (and by its rank among rows sharing those values). On a table set the replay runs that query and reads that cell.
  - A SQL record whose number appears in no query result is "not replayable" and never right on a copy. The model computed it outside SQL, for example by arithmetic in its reply.
  - The answer is not read from the last query that ran, and not from one fixed cell.
- **Check of the rule on the original tables.** The replay of each record on the original tables must give its recorded answer. Every record where it does not is listed (`report_sql.txt`, first list).
- A memory or time stop on a copy (the per-query limit of 16,000 MB and 300 s, measured as in the protocol) counts as not right. Stops are reported apart, per arm, memory and time separately.
- The reading is reported per arm and per run:
  - the share right on every copy;
  - the share right on the original but not on every copy;
  - the share not replayable.
- It uses the same draws and verdict tables as the primary reading. Its difference between arms is reported as secondary; no verdict of the primary readings depends on it.

## The copies, fixed beforehand

- Built by `hard2/copies_h2.py` (parameters in one place at the top of the file), from the frozen tables. The protocol would freeze their sha256 (`copies.json`).
- **K = 3; seeds 101, 102, 103.**
- **Probabilities:** each probabilistic table (`build_tables.UNCERTAIN`: `test_evidence`, `dataset_reliable`, `indication_success`, `snp_causal`) gets `p -> sigmoid(logit(p) + 0.5 z)`, with z standard normal per row. A probability of 1 stays 1.
- **Rows:** each row of `test_evidence`, `snp_causal` and `indication_success` is dropped with probability 0.10. It is kept when one of its values is an entity a question names: any parameter of `questions_hard2.json` and `questions_hard.json` (genes, drugs, MeSH headings, datasets), not the six diseases. No row of `dataset_reliable` is dropped.
- **Unchanged:** the deterministic tables, the MeSH tables and ontology, and the five BiomedSQL tables.
- The builder takes its protected entities as an argument, so the refused and many-gene experiment, on the same tables, can call it unchanged.
- **The reference on a copy** is the reference program of the question (`gold_hard2.TEMPLATES` / `gold_hard.TEMPLATES`, exact by BDD) run on the copy (`hard2/replay_copies_h2.py ref`).
- **The replay:** `hard2/replay_copies_h2.py run`. It is one process per table set, with the arm's engine or database built on that set and each program under the per-query limit (`hard2/query_limits.py`).

## Trial without a model (not frozen)

All in `results/hard2/copies/`.

- **References** (`refcheck.txt`, 400 questions: H21-H40 and H1-H20):
  - On the original tables they equal the frozen gold, 400 of 400.
  - On the copies:
    - one of the 480 H21-H40 values is 0: the development question H40-6 on copy 3, where dropped indication rows leave no drug under the headings compared;
    - 7 of 480 (H21-H40) and 7 of 720 (H1-H20) are within 1e-3 of the original answer;
    - the median change is 0.024-0.036;
    - the longest computation is 3.1 s.
- **SQL dry run** (`report_sql.txt`): the stored SQL records of the first set (S1E, three runs, H1-H20, 358 records with an answer), on the original tables and the three copies.
  - The rule reproduces the recorded answer on the original tables for 349 of the 358 records.
  - The 9 others hold a number found in no query result. It was computed outside SQL, so those records are not replayable.
  - Of the records right on the original tables (85, 89 and 81 in the three runs), 65, 65 and 62 are right on every copy.
  - Most of those lost are queries that carry the probabilities as literal numbers (for example H10-1: `SELECT 0.81 * (1 - POWER(1-0.0874,2)) ...`). They give the same value on every copy.
  - No query was stopped by the memory or time limit.
  - A first version read the last number of a one-row result of the final query. It is replaced by the rule above; its output is kept apart (`run_sql_lastnumber_rule.jsonl`, not used).
- **NeuroLang dry run:** the 444 programs of the engine check in the default setting (204 reference programs of H1-H20 and 240 stored agent programs). Reported in `report_datalog.txt` when it has run. It waits for its turn, since one NeuroLang process runs at a time on Lucha.

## Open choices for the owner

- K, σ = 0.5 and the 10% row drop.
- Whether rows under a named MeSH heading should also be protected. H40-6 on copy 3 became impossible.
- Whether SQL final queries that are not replayable should count as not right (proposed) or be reported only.
