# Protocol, fourth freeze: NeuroLang against SQL on the second set of harder templates (H21-H40), engine of master, one limit per query, a second model

Frozen on the date of `PROTOCOL_HARD2_V4.at` (UTC); hashes in `FROZEN_HARD2_V4.sha256`.

Everything of `PROTOCOL_HARD2_V3.md` holds except the points below: the same questions, prompts, model (Qwen), limit of 16,000 MB and 300 s per query for both languages, arms, runs, readings and stop rule. No scored call of any model was made under V2, V3 or V4 before this freeze. Under V3 no model call succeeded: the development lanes were stopped at their first calls, which the API refused for authentication, and their records were set aside.

## What differs from V3

1. **Engine.** NeuroLang commit 9939e25be87dca3780f78e704ff1d5bd8b8b8034, the head of master of NeuroLang/NeuroLang on 2027-01-02 (`hard2/ENGINE_V4`), replaces 024d86ffe. The biomedsql engine folder of this branch and its block of `engines.yaml` are laid over it, as before. Build: `lucha/h4l_setup.sh`, in `/private/tmp/nl_hard2_m9939` (tables checked against their hashes; a uv venv with Python 3.12, the lock of amendment 27, then the four NeuroLang packages of the engine; `hard2/venv_freeze_lucha_v4.txt`).
2. **A second model, DeepSeek, added on the owner's instruction of 2027-01-02** ("make the runs in parallel with the deepseek model using the openrouter api key"). It was added before any scored call of any model.
   - **Model:** `deepseek/deepseek-v4.1-flash-1214`, through OpenRouter (`https://openrouter.ai/api/v1`, key `OPENROUTER_API_KEY` from the environment only).
   - **Host:** every request is pinned to one host, DeepInfra at fp8 precision (`provider: {"order": ["deepinfra/fp8"], "allow_fallbacks": false}`). No other host may serve. OpenRouter's endpoint list on 2027-01-02 gives that host at $0.098 per million input tokens and $0.294 per million output tokens, with tools, reasoning and a seed. If the account's privacy setting does not let that host serve, the runs stop and the owner is told; fallbacks are not enabled.
   - **Settings as for Qwen:**
     - the same prompts (the files of `results/hard2/prompts_v4/`);
     - temperature 0;
     - at most 25 turns;
     - the same tools;
     - at most 8,000 tokens per reply (`arms.MAX_TOKENS`, reasoning included);
     - the same per-query limit;
     - the same runner and stop rule.
   - **What is added for DeepSeek only:**
     - reasoning is fixed at OpenRouter's setting `reasoning: {"effort": "medium"}`. Qwen on ILAAS reasons by the model's default and no reasoning field is sent;
     - a seed of 0;
     - the client's name header is a generic `benchmark-client`.
   - **Replies cut at 8,000 tokens** are counted and reported per arm, for both models.
   - **Arms:** NeuroLang arm N (default solvers, the guidance of the NeuroLang arms) and SQL arm S, on Lucha. Arm P (ProvSQL) is deferred to Margaret as for Qwen. **One run** of the 120 scored questions, after the 40 development questions. Qwen keeps its runs as frozen (N, NL, NB and S, three runs each).
   - **Readings:** Qwen stays the primary reading. DeepSeek is a pre-specified secondary reading. It uses the same outcome definitions (right within 1e-3 of the reference, wrong, no answer) and the same contrast: NeuroLang against SQL, paired by question. It uses the same functions, draws, seed, margin and verdict tables as the primary readings, on its one run (`hard2/secondary_ds_h4.py`, tested on stand-in records). It is reported in full whatever it shows, with its stops by the per-query limit, replies cut, hosts and cost.
   - **Cost and cap:**
     - Estimate (`hard2/ds_estimate_h4.py`; `results/hard2/v4/ds_estimate.txt`), from Qwen's token counts per question. N: 188,541 input and 22,536 output tokens on the development questions of H21-H40 (three runs of amendment 22), more than on the first set. S: 41,127 and 10,278 on the first set, more than on the 9 development records of H21-H40. The larger figure is taken per arm.
     - For DeepSeek's 160 questions (development and scored) in N and S, that is 36.7 million input and 5.25 million output tokens.
     - At the pinned host's price, which is the price billed, that costs $5.14, of which $1.29 is development. At OpenRouter's list price for the model ($0.15 / $0.60) it would cost $8.66.
     - **Hard stop at $10 in total for DeepSeek, development and scored together.** Each call's cost, as the API returns it (or its tokens at the list price when it returns none), is appended by the runner to a ledger (`/private/tmp/nl_hard2_m9939/deepseek_ledger.jsonl`).
     - Before each call the ledger is summed; at or past $10 the process ends with no record and no question starts again. The DeepSeek lanes then end and this is reported.
     - The ledger and the cap are tested with a mock API, with no paid call: `hard2/test_deepseek_h4.py`, all pass (`results/hard2/v4/test_deepseek_h4.txt`).
   - **Results:** `results/deepseek41f-or-h2set-n/` and `results/deepseek41f-or-h2set-s/` (`dev/` for development).
   - **Implementation:** `hard2/deepseek_h4.py` (model, host, settings, cap, ledger, in one place) and `hard2/ds_run.py` (`hard2/h3_run.py` with the client changed first). No frozen file is edited.
3. **Lanes and parallelism.** The model calls of DeepSeek and Qwen run in parallel lanes. There are up to four lanes: an engine lane and an SQL lane per model. Every cell runs with `lucha/h4l_cell.py MODEL ARM RUN`, which is `lucha/h3l_cell.py` with the model as a parameter. It adds a lock of this experiment (`/private/tmp/nl_hard2_m9939/nl.lock`): at most one NeuroLang process runs at a time on the Mac, whichever model's lane it belongs to. A NeuroLang question waits for the lock before its process starts, and the runner watchdog starts only when the process starts.
   - The NeuroLang questions do not take turns in the Mac's shared heavy-job queue (`/private/tmp/nmethods-heavy.queue`), as in V2 and V3: a question's process holds the engine during the model's turns, for minutes, and queuing each question behind other experiments' hours-long jobs would stall the lanes. The steps without a model (engine check, replays) keep taking turns in that queue. Lanes: `lucha/h4l_lane.sh MODEL NAME DEV CELLS`; stop-rule cancellation `lucha/h4l_scancel.py` (as `scancel` in `/private/tmp/nl_hard2_m9939/bin`; it ends the lanes of both models); memory watch `lucha/h4l_memwatch.py`.
   - Development: Qwen `n:1 nl:1` and `s:1`; DeepSeek `n:1` and `s:1`.
   - Scored: Qwen as in V3; DeepSeek `n:1` and `s:1`.
4. **Prompts** (`hard2/prompts_h2.py` on the V4 build; `results/hard2/prompts_v4/`): all seven files are byte-identical to those of V3 and V2.
5. **Leak check** (`hard2/leaks_h2.py`, unchanged, with the same four exempted phrases, verbatim: in N_reference "is the probability that the", "is the probability that at", "the probability that at least"; in N_guidance "is a causal snp of"; `results/hard2/leaks_v4.txt`): PASSED. The output file is byte-identical to that of V3.
6. **Engine check on the V4 engine, with no model call, with the limit on** (see "Engine check" below).
7. **Harness.** No file of an earlier freeze changed. New files:
   - `hard2/ENGINE_V4`, `hard2/deepseek_h4.py`, `hard2/ds_run.py`, `hard2/test_deepseek_h4.py`, `hard2/ds_estimate_h4.py`, `hard2/secondary_ds_h4.py`, `hard2/dev_h4.py`, `hard2/compare_v4_h2.py`;
   - `lucha/h4l_*`;
   - the prompts, the leak check and the engine-check files below.

## All that differs from V2, stated plainly

- **Engine:** master at 9939e25be in place of 23f905749.
- **One limit per query for both languages:** 16,000 MB and 300 s, for tool queries and the NeuroLang final query. The NeuroLang final query now runs in a child with that limit. SQL runs under DuckDB's memory limit and a footprint watch.
- **The SQL arm** runs one process per question through the same runner as NeuroLang (`lucha/h4l_cell.py`, as `lucha/h3l_cell.py` of V3), in place of `hard2/cell.py`.
- **A second model, DeepSeek,** as a secondary reading, on its own pinned host, with a $10 cap. Qwen and its runs are unchanged.
- **The runner scripts** of V3 and V4 and the engine-check scripts are new.

## Limits added by the machine

As in V3, with one change. With two SQL lanes beside the one NeuroLang process, the worst case is about 24 + 16 + 16 GB of the 64 GB. So the memory watch (18 GB footprint per process, 12 GB free) can end the lanes of both models. That is reported, and the questions cut are asked again on relaunch.

## Engine check

Run on the V4 build with `PQ_QUERY_LIMIT_MB=16000`, one program after the other, in a turn of the shared queue of the Mac.

- **The 888 programs of the engine check of the first freeze** (`hard2/replay_check_h2.py`; `results/hard2/v4/replay_m9939.txt`): ENGINE CHECK PASSED.
  - Default setting: 444 of 444 right.
  - Lifted setting: 358 right, 86 declined by the lifted solvers.
  - No wrong number, no other error, and no program stopped by the memory or time limit.
- **Against 024d86ffe and 6c807edef**, the same 888 programs (`hard2/compare_v4_h2.py`; `results/hard2/v4/compare_m024.txt`):
  - every program has the same outcome as on 024d86ffe: 802 right, 86 declined;
  - every program right on 6c807edef is right here.
- **The guidance forms on toy data** (`results/hard2/v4/guidance_forms_default.txt`, `guidance_forms_lifted.txt`): 8 of 8 give their possible-worlds values, in both solver settings.
- **H33-6, lifted solvers only, under `PYTHONHASHSEED` 0, 1 and 2** (`results/hard2/v4/h33_6_seeds_m9939.txt`): the same right answer, 0.37823883, under the three seeds.
- **The tests of the per-query limit** (`results/hard2/v4/test_query_limits.txt`): all 9 pass.
