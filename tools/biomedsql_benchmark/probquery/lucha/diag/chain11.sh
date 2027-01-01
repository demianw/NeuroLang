#!/bin/zsh
# chain11.sh: the proposed limit (PQ_QUERY_LIMIT_MB=16000) on master 6c807edef, no model call: the 888 stored programs
# (hard2/replay_check_h2.py, final query in a child with the cap), then the stored SQL queries (hard2/sql_mem_h2.py).
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
R=/private/tmp/nl_hard2_m3/code/tools/biomedsql_benchmark/probquery/results
PY=/private/tmp/nl_hard2_m6/venv/bin/python
cd /private/tmp/nl_hard2_m6/code/tools/biomedsql_benchmark/probquery
export VECLIB_MAXIMUM_THREADS=1 PQ_MESH=E H2_MIN_FREE_GB=30 PQ_QUERY_LIMIT_MB=16000
zsh $H "engine check with the proposed limit" $PY hard2/replay_check_h2.py results/hard2/replay_m6_limit.jsonl > /private/tmp/nl-hard2-logs/check_m6_limit.log 2>&1
$PY hard2/replay_check_h2.py report results/hard2/replay_m6_limit.jsonl >> /private/tmp/nl-hard2-logs/check_m6_limit.log 2>&1
zsh $H "SQL queries with the proposed limit" $PY hard2/sql_mem_h2.py results/hard2/sql_mem_limit.jsonl \
  $R/qwen38-27b-ilaas-a18-s1e/S1.jsonl $R/qwen38-27b-ilaas-a18-s1e-rep2/S1.jsonl $R/qwen38-27b-ilaas-a18-s1e-rep3/S1.jsonl \
  /private/tmp/nl_hard2_run/code/tools/biomedsql_benchmark/probquery/results/qwen38-27b-ilaas-h2set-s/dev/S1.jsonl > /private/tmp/nl-hard2-logs/sql_mem_limit.log 2>&1
$PY hard2/sql_mem_h2.py report results/hard2/sql_mem_limit.jsonl >> /private/tmp/nl-hard2-logs/sql_mem_limit.log 2>&1
echo chain11 done
