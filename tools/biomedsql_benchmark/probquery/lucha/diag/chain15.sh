#!/bin/zsh
# chain15.sh: on the V3 build, no model call, one turn of the queue: the guidance forms on toy data in both solver
# settings (hard2/guidance_forms_h2.py), then the tests of the per-query limit (hard2/test_query_limits.py).
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
PY=/private/tmp/nl_hard2_m024/venv/bin/python
LOG=/private/tmp/nl-hard2-logs
cd /private/tmp/nl_hard2_m024/code/tools/biomedsql_benchmark/probquery
mkdir -p results/hard2/v3
export VECLIB_MAXIMUM_THREADS=1 PQ_MESH=E PYTHONDONTWRITEBYTECODE=1 H2_BUILD_COMMIT=$(cat ../../../SHA)
zsh $H "V3 guidance forms and limit tests" zsh -c "
  PQ_SOLVERS=default $PY -W ignore hard2/guidance_forms_h2.py results/hard2/v3/guidance_forms_default.txt
  PQ_SOLVERS= $PY -W ignore hard2/guidance_forms_h2.py results/hard2/v3/guidance_forms_lifted.txt
  $PY -W ignore hard2/test_query_limits.py > results/hard2/v3/test_query_limits.txt 2>&1; cat results/hard2/v3/test_query_limits.txt" > $LOG/chain15_run.log 2>&1
echo chain15 done
