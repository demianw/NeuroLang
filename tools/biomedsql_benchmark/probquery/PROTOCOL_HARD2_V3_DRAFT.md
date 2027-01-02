# DRAFT — NOT FROZEN — a proposal awaiting the owner's decision

# Third protocol of the second set (H21-H40): one limit per query for both languages

This file is a draft. It is not frozen, has no `.at` time and no `FROZEN_*.sha256` list. Nothing in it applies until the
owner decides. `PROTOCOL_HARD2.md`, `PROTOCOL_HARD2_V2.md` and `PROTOCOL_HARD2_V2_MEMORY.md` are unchanged, and their
hash lists still verify (`shasum -a 256 -c FROZEN_HARD2_V2.sha256`). The engine to freeze, the questions, prompts, arms,
runs, readings and stop rule are not set here. They stay as in the second freeze until a freeze of this draft names them.

## The proposal

Each query of either language, whether an agent's tool query or the NeuroLang final query, has the same two limits:

- **Memory: 16 GB (16,000 MB).**
- **Time: 300 s** (as today, `arms.QUERY_TIMEOUT`).

A query stopped by either limit counts as a failure of its question. Stopped queries are counted per arm and reported
in the results, memory and time separately (see "Records" below). Neither limit is a stop of the run.

## How the memory is measured

- **NeuroLang**
  - **Tool queries:** as today, in a forked child (`neurolang_apps.utils.llm.validation.in_child`). The child's
    `ri_phys_footprint` is polled every 0.25 s, and the child is killed above the cap. The cap moves from 30,000 to
    16,000 MB.
  - **Final query:** it runs today in the agent's process with a 300 s alarm and no memory cap. Under this proposal it
    runs in a child in the same way, with the same 16,000 MB cap.
  - **What the footprint excludes:** a forked child's footprint leaves out the pages of the loaded tables that it
    shares with its parent, which are about 7.7 GB. So the limit applies to what the query itself adds. With the
    parent, a NeuroLang question can use about 24 GB.
- **SQL:** the arm's DuckDB runs with `SET memory_limit = '16000MB'`, set before its configuration is locked. The
  process is also watched during each query (`ri_phys_footprint`, every 0.25 s); above 16,000 MB the query is
  interrupted. DuckDB's own out-of-memory error and the watch both give the same outcome. The process holds no tables
  (the views read the parquet files), about 0.1 GB.
- **Both languages** use `ri_phys_footprint`, the measure of `PROTOCOL_HARD2_V2_MEMORY.md`. Resident size is not used:
  on macOS it counts shared file pages.
- **Lucha's memory watch** (18 GB of footprint per process, 12 GB free) stays above the query limit. One NeuroLang
  process at a time plus one SQL lane come to about 24 + 16 GB of the 64 GB.

## Evidence

All figures come from script-written files on branch `hard2-qwen-prep`, with no model call.

- **NeuroLang agent-written programs** (`results/hard2/limits/limits.txt`, from the forms runs of 885 distinct programs
  agents wrote on H21-H40):
  - Every program that answers, on every build checked, peaks at or below **7.47 GB** of child footprint and at or
    below **114 s**. The builds are master 3909e5e9, master 6c807edef, draft PR #1882, the model-counting fix, and a
    combined build of five fixes.
  - The 99th percentiles are at or below 3.42 GB on every build except the combined build (6.68 GB), and at or below
    74 s.
- **Programs over the check's caps** (9 GB, 120 s):
  - On the combined build, the 7 programs over those caps ran again at 30 GB resident and 300 s. None answered; all
    stopped at 300 s, at 1.6-20.8 GB resident (`results/hard2/combined/forms_comb.rss30.jsonl`).
  - A larger memory limit would therefore not have won any of them.
- **SQL** (`results/hard2/limits/sql_mem_mesh.txt`: 1,812 distinct stored SQL texts, from the first set's S1 runs
  and the H21-H40 development records, one fresh process each, with the MeSH views as the arms run):
  - The 1,600 that run take at most 2.84 s and 1.68 GB resident (99th percentile 1.58 s and 0.38 GB).
  - Three grow past 30 GB resident in 12-18 s (H5-5, and H14-5 twice).
- **Programs that pass under 16 GB and 300 s:** everything that answers under 9 GB and 120 s. The counts are 396 on
  master 6c807edef, 406 on PR #1882, 420 on the model-counting fix and 470 on the combined build. The other 405 are the
  agents' own errors (several rows, syntax), the same on every build.
- **Test with the option on**, master 6c807edef, no model:
  - **The 888 programs of the engine check** (204 NeuroLang reference programs of H1-H20 and 240 stored agent programs,
    172 of H1-H20 and 68 of H21-H40, each in two settings; H21-H40 has no NeuroLang reference program;
    `results/hard2/limits/limit_diff.txt`): all 888 have the same outcome as without the
    option. Three are stopped, none of which answered without the option either: two reference programs by the memory
    limit (131 s and 169 s), and one by the time limit.
  - **The stored SQL queries:** the same outcome for 1,809 of 1,812. The three that grew past 30 GB now stop with
    `Error: memory limit (16000 MB).` after 150-182 s, at 16.0-16.5 GB resident. DuckDB works within its memory limit
    before it fails, so a memory stop in SQL can take minutes.
  - **Unit tests** of the three outcomes in each language, with the option off and on: `hard2/test_query_limits.py`,
    all pass.

## Records

With the limit on, each question's record gains `"limits": {"memory": n, "time": n}`: the queries of the question,
tool and final, that the memory limit or the time limit stopped. The record shape is the same in both languages.

A NeuroLang final query that is stopped has the error `memory limit (16000 MB)` or `time limit (300 s)`. A SQL query
that is stopped returns `Error: memory limit (16000 MB).` or, as today, `Error: the query took more than 300 s.` to the
model.

The analysis would report, per arm:
- the questions with at least one stopped query;
- the stopped queries, memory and time separately;
- whether the final query of a NeuroLang question was stopped.

## Implementation (option off unless set)

- `hard2/query_limits.py` reads `PQ_QUERY_LIMIT_MB` in one place (`limit_mb()`). Unset or 0 leaves today's behaviour.
- `hard2/h3_run.py` is `hard2/h2_run.py` with `query_limits.apply()` first.
- The frozen files are not edited; the option wraps their functions.
- To apply the proposal, a freeze of this draft would:
  - set `PQ_QUERY_LIMIT_MB=16000`;
  - start the cells with `hard2/h3_run.py` in place of `hard2/h2_run.py`;
  - keep `VECLIB_MAXIMUM_THREADS=1`, which the option requires so that the children fork.

## Still open

- The owner's decision on the limit.
- The engine to freeze.
- The date of the freeze.
