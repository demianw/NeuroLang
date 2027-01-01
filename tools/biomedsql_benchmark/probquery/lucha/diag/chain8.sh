#!/bin/zsh
# chain8.sh: after chain7.sh, the time and memory of the stored SQL queries (hard2/sql_mem_h2.py), in its own queue turn.
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
R=/private/tmp/nl_hard2_m3/code/tools/biomedsql_benchmark/probquery/results
while pgrep -f "nl-hard2-diag/chain7.sh" >/dev/null; do sleep 30; done
cd /private/tmp/nl_hard2_m6/code/tools/biomedsql_benchmark/probquery
zsh $H "SQL query memory, no model" /private/tmp/nl_hard2_m6/venv/bin/python hard2/sql_mem_h2.py results/hard2/sql_mem.jsonl \
  $R/qwen38-27b-ilaas-a18-s1e/S1.jsonl $R/qwen38-27b-ilaas-a18-s1e-rep2/S1.jsonl $R/qwen38-27b-ilaas-a18-s1e-rep3/S1.jsonl \
  /private/tmp/nl_hard2_run/code/tools/biomedsql_benchmark/probquery/results/qwen38-27b-ilaas-h2set-s/dev/S1.jsonl > /private/tmp/nl-hard2-logs/sql_mem.log 2>&1
/private/tmp/nl_hard2_m6/venv/bin/python hard2/sql_mem_h2.py report results/hard2/sql_mem.jsonl >> /private/tmp/nl-hard2-logs/sql_mem.log 2>&1
echo chain8 done
