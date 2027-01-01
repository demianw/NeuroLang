#!/bin/zsh
# chain14.sh: engine check of V3 on master 024d86ffe (/private/tmp/nl_hard2_m024), no model call, the limit on
# (PQ_QUERY_LIMIT_MB=16000): the 888 stored programs (hard2/replay_check_h2.py), then H33-6 with the lifted solvers
# only under PYTHONHASHSEED 0, 1 and 2 (hard2/one_program_h2.py), each in its own turn of the queue.
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
PY=/private/tmp/nl_hard2_m024/venv/bin/python
LOG=/private/tmp/nl-hard2-logs
cd /private/tmp/nl_hard2_m024/code/tools/biomedsql_benchmark/probquery
export VECLIB_MAXIMUM_THREADS=1 PQ_MESH=E H2_MIN_FREE_GB=30 PQ_QUERY_LIMIT_MB=16000 PYTHONDONTWRITEBYTECODE=1
zsh $H "V3 engine check on master 024d86ffe" $PY hard2/replay_check_h2.py results/hard2/replay_m024.jsonl > $LOG/check_m024.log 2>&1
$PY hard2/replay_check_h2.py report results/hard2/replay_m024.jsonl >> $LOG/check_m024.log 2>&1
zsh $H "H33-6 lifted only, seeds 0-2" zsh -c 'for s in 0 1 2; do echo "seed $s"; PYTHONHASHSEED=$s PQ_SOLVERS= '$PY' -W ignore hard2/one_program_h2.py /private/tmp/nl-hard2-diag/h33_6.txt 2>&1 | tail -4; done' > $LOG/h33_6_m024.log 2>&1
echo chain14 done
