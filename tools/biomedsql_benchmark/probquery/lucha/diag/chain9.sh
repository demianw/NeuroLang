#!/bin/zsh
# chain9.sh: after chain8.sh, the H33-6 program that fails with RecursionError on some builds, on master 6c807edef, the
# fix and the combined build, default and lifted solvers, hash seeds 0-2; one process at a time, in one queue turn.
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
while pgrep -f "nl-hard2-diag/chain8.sh" >/dev/null; do sleep 30; done
cd /private/tmp/nl_hard2_m6/code/tools/biomedsql_benchmark/probquery
cat > /private/tmp/nl-hard2-diag/h33_runs.sh <<'IN'
PY=/private/tmp/nl_hard2_m6/venv/bin/python; F=/private/tmp/nl-1880/packages; C=/private/tmp/nl_hard2_combined/packages
export PQ_MESH=E PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1
for seed in 0 1 2; do for solv in default ""; do
  PYTHONHASHSEED=$seed PQ_SOLVERS=$solv $PY -W ignore hard2/one_program_h2.py /private/tmp/nl-hard2-diag/h33_6.txt 2>&1 | grep imports
  PYTHONHASHSEED=$seed PQ_SOLVERS=$solv PYTHONPATH=$F/neurolang:$F/nl_core:$F/nl_expr $PY -W ignore hard2/one_program_h2.py /private/tmp/nl-hard2-diag/h33_6.txt 2>&1 | grep imports
  PYTHONHASHSEED=$seed PQ_SOLVERS=$solv H2_BUILD_COMMIT=ec18ae1be PYTHONPATH=$C/neurolang:$C/nl_core:$C/nl_expr:$C/neurolang_apps $PY -W ignore hard2/one_program_h2.py /private/tmp/nl-hard2-diag/h33_6.txt 2>&1 | grep imports
done; done
IN
zsh $H "one program on three builds" zsh /private/tmp/nl-hard2-diag/h33_runs.sh > /private/tmp/nl-hard2-logs/h33_6.log 2>&1
echo chain9 done
