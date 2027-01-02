#!/bin/zsh
# chain16.sh: engine check of V4 on master 9939e25be (/private/tmp/nl_hard2_m9939), no model call, the limit on
# (PQ_QUERY_LIMIT_MB=16000), one turn of the queue, one process after the other: the 888 stored programs
# (hard2/replay_check_h2.py), H33-6 lifted only under PYTHONHASHSEED 0-2, the guidance forms in both solver settings,
# the limit tests.
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
PY=/private/tmp/nl_hard2_m9939/venv/bin/python
LOG=/private/tmp/nl-hard2-logs
cd /private/tmp/nl_hard2_m9939/code/tools/biomedsql_benchmark/probquery
mkdir -p results/hard2/v4; O=results/hard2/v4
export VECLIB_MAXIMUM_THREADS=1 PQ_MESH=E H2_MIN_FREE_GB=30 PQ_QUERY_LIMIT_MB=16000 PYTHONDONTWRITEBYTECODE=1 H2_BUILD_COMMIT=$(cat ../../../SHA)
zsh $H "V4 engine check on master 9939e25be" zsh -c "
  $PY hard2/replay_check_h2.py $O/replay_m9939.jsonl; $PY hard2/replay_check_h2.py report $O/replay_m9939.jsonl
  for s in 0 1 2; do PYTHONHASHSEED=\$s PQ_SOLVERS= $PY -W ignore hard2/one_program_h2.py /private/tmp/nl-hard2-diag/h33_6.txt 2>&1 | tail -1; done > $O/h33_6_seeds_m9939.txt
  PQ_SOLVERS=default $PY -W ignore hard2/guidance_forms_h2.py $O/guidance_forms_default.txt
  PQ_SOLVERS= $PY -W ignore hard2/guidance_forms_h2.py $O/guidance_forms_lifted.txt
  env -u PQ_QUERY_LIMIT_MB $PY -W ignore hard2/test_query_limits.py > $O/test_query_limits.txt 2>&1; cat $O/test_query_limits.txt $O/h33_6_seeds_m9939.txt" > $LOG/check_m9939.log 2>&1
echo chain16 done
