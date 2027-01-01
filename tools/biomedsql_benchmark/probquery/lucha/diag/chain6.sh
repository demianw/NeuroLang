#!/bin/zsh
# chain6.sh: the model-counting fix at /private/tmp/nl-1880 (read only; its neurolang, nl_core and nl_expr on PYTHONPATH)
# over the venv of master 6c807edef (/private/tmp/nl_hard2_m6, neurolang_apps with the biomedsql engine): real-table case,
# toy series, engine check, forms; then the same engine check and forms on master 6c807edef alone, as the control.
# One NeuroLang process at a time, each step in its own turn of the shared queue; every output records its imports.
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
LOG=/private/tmp/nl-hard2-logs
W=/private/tmp/nl-1880; P=$W/packages
PY=/private/tmp/nl_hard2_m6/venv/bin/python
S=/private/tmp/claude-504/-Users-bot-claude/db959d9f-8920-5f2d-b37c-57b49fab3465/scratchpad/in.GCe
STORED=($S/qwen38-27b-ilaas-a22-e0-dev/S2.jsonl $S/qwen38-27b-ilaas-a22-e1-dev/S2.jsonl $S/qwen38-27b-ilaas-a22-e2-dev/S2.jsonl /private/tmp/nl_hard2_run/code/tools/biomedsql_benchmark/probquery/results/qwen38-27b-ilaas-h2set-n/dev/S2.jsonl)
head() { echo "fix worktree HEAD $(git -C $W rev-parse HEAD), status: $(git -C $W status --short | wc -l | tr -d ' ') changed files, $(date '+%F %T')"; }
freegb() { vm_stat | awk '/Pages (free|inactive|speculative)/{gsub("\\.","",$NF); s+=$NF} END{printf "%d", s*4096/2^30}'; }
cd /private/tmp/nl_hard2_m6/code/tools/biomedsql_benchmark/probquery
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$P/neurolang:$P/nl_core:$P/nl_expr
{ head; while (( $(freegb) < 30 )); do sleep 30; done; echo "free $(freegb) GB"
  zsh $H "1880 series on the model-counting fix e4b0d13b6" zsh -c "$PY /private/tmp/nl-hard2-diag/real.py 24 600; $PY /private/tmp/nl-hard2-diag/drive.py $PY 600 24 '5 10 4' '5 12 4' '5 13 4' '5 14 4' '5 25 4' '5 25 4 default 5979'"
  head; } > $LOG/series_fix2.log 2>&1
{ head; VECLIB_MAXIMUM_THREADS=1 H2_CHILD_MB=9000 H2_MIN_FREE_GB=30 PQ_MESH=E zsh $H "engine check on the model-counting fix" \
    $PY hard2/replay_master_h2.py results/hard2/replay_fix2.jsonl; $PY hard2/replay_master_h2.py report results/hard2/replay_fix2.jsonl; head; } > $LOG/check_fix2.log 2>&1
{ head; VECLIB_MAXIMUM_THREADS=1 H2_CHILD_MB=9000 H2_MIN_FREE_GB=30 PQ_MESH=E zsh $H "forms check on the model-counting fix" \
    $PY hard2/forms_h2.py results/hard2/forms_fix2.jsonl $STORED; $PY hard2/forms_h2.py report results/hard2/forms_fix2.jsonl; head; } > $LOG/forms_fix2.log 2>&1
unset PYTHONPATH
VECLIB_MAXIMUM_THREADS=1 H2_CHILD_MB=9000 H2_MIN_FREE_GB=30 PQ_MESH=E zsh $H "engine check on master 6c807edef" \
    $PY hard2/replay_master_h2.py results/hard2/replay_m6.jsonl > $LOG/check_m6.log 2>&1; $PY hard2/replay_master_h2.py report results/hard2/replay_m6.jsonl >> $LOG/check_m6.log 2>&1
VECLIB_MAXIMUM_THREADS=1 H2_CHILD_MB=9000 H2_MIN_FREE_GB=30 PQ_MESH=E zsh $H "forms check on master 6c807edef" \
    $PY hard2/forms_h2.py results/hard2/forms_m6.jsonl $STORED > $LOG/forms_m6.log 2>&1; $PY hard2/forms_h2.py report results/hard2/forms_m6.jsonl >> $LOG/forms_m6.log 2>&1
echo chain6 done
