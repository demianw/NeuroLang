#!/bin/zsh
# chain13.sh: after chain12.sh, the SQL texts recorded "died" because DuckDB's progress bar shared their output line run
# again (hard2/sql_mem_h2.py, fixed parsing), without and with the limit; then both reports.
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
R=/private/tmp/nl_hard2_m3/code/tools/biomedsql_benchmark/probquery/results
PY=/private/tmp/nl_hard2_m6/venv/bin/python
while pgrep -f "nl-hard2-diag/chain12.sh" >/dev/null; do sleep 20; done
cd /private/tmp/nl_hard2_m6/code/tools/biomedsql_benchmark/probquery
export PQ_MESH=E
for f in sql_mem_mesh sql_mem_limit; do
  grep -v '"error": "died"' results/hard2/$f.jsonl > results/hard2/$f.tmp; grep '"error": "died"' results/hard2/$f.jsonl > /private/tmp/nl-hard2-logs/${f}_died.jsonl; mv results/hard2/$f.tmp results/hard2/$f.jsonl
done
STORED=($R/qwen38-27b-ilaas-a18-s1e/S1.jsonl $R/qwen38-27b-ilaas-a18-s1e-rep2/S1.jsonl $R/qwen38-27b-ilaas-a18-s1e-rep3/S1.jsonl /private/tmp/nl_hard2_run/code/tools/biomedsql_benchmark/probquery/results/qwen38-27b-ilaas-h2set-s/dev/S1.jsonl)
( unset PQ_QUERY_LIMIT_MB; zsh $H "SQL died texts, no limit" $PY hard2/sql_mem_h2.py results/hard2/sql_mem_mesh.jsonl $STORED >> /private/tmp/nl-hard2-logs/sql_mem_mesh.log 2>&1 )
( export PQ_QUERY_LIMIT_MB=16000; zsh $H "SQL died texts, limit" $PY hard2/sql_mem_h2.py results/hard2/sql_mem_limit.jsonl $STORED >> /private/tmp/nl-hard2-logs/sql_mem_limit.log 2>&1 )
$PY hard2/sql_mem_h2.py report results/hard2/sql_mem_mesh.jsonl > /dev/null; $PY hard2/sql_mem_h2.py report results/hard2/sql_mem_limit.jsonl > /dev/null
echo chain13 done
