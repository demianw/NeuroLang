#!/bin/zsh
# chain12.sh: the SQL queries again without the option, with PQ_MESH=E as the arms run (the first SQL check ran
# without the MeSH views), after the H5-5 test.
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
R=/private/tmp/nl_hard2_m3/code/tools/biomedsql_benchmark/probquery/results
while pgrep -f "h5_5_test.py" >/dev/null; do sleep 20; done
cd /private/tmp/nl_hard2_m6/code/tools/biomedsql_benchmark/probquery
unset PQ_QUERY_LIMIT_MB; export PQ_MESH=E
zsh $H "SQL queries without the limit, MeSH views" /private/tmp/nl_hard2_m6/venv/bin/python hard2/sql_mem_h2.py results/hard2/sql_mem_mesh.jsonl \
  $R/qwen38-27b-ilaas-a18-s1e/S1.jsonl $R/qwen38-27b-ilaas-a18-s1e-rep2/S1.jsonl $R/qwen38-27b-ilaas-a18-s1e-rep3/S1.jsonl \
  /private/tmp/nl_hard2_run/code/tools/biomedsql_benchmark/probquery/results/qwen38-27b-ilaas-h2set-s/dev/S1.jsonl > /private/tmp/nl-hard2-logs/sql_mem_mesh.log 2>&1
/private/tmp/nl_hard2_m6/venv/bin/python hard2/sql_mem_h2.py report results/hard2/sql_mem_mesh.jsonl >> /private/tmp/nl-hard2-logs/sql_mem_mesh.log 2>&1
echo chain12 done
