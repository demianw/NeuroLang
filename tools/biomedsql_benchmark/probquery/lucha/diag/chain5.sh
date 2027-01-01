#!/bin/zsh
# chain5.sh: chain3.sh again with neurolang_apps from the master venv (the biomedsql engine of the harness is not in the
# fix worktree; its neurolang_apps is otherwise identical); the real-table run only, the toy series of chain3 stands.
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
LOG=/private/tmp/nl-hard2-logs
W=/private/tmp/nl-1880; P=$W/packages
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$P/neurolang:$P/nl_core:$P/nl_expr
PY=/private/tmp/nl_hard2_m3/venv/bin/python
S=/private/tmp/claude-504/-Users-bot-claude/db959d9f-8920-5f2d-b37c-57b49fab3465/scratchpad/in.GCe
STORED=($S/qwen38-27b-ilaas-a22-e0-dev/S2.jsonl $S/qwen38-27b-ilaas-a22-e1-dev/S2.jsonl $S/qwen38-27b-ilaas-a22-e2-dev/S2.jsonl /private/tmp/nl_hard2_run/code/tools/biomedsql_benchmark/probquery/results/qwen38-27b-ilaas-h2set-n/dev/S2.jsonl)
head() { echo "fix worktree HEAD $(git -C $W rev-parse HEAD), status: $(git -C $W status --short | wc -l | tr -d ' ') changed files, $(date '+%F %T')"; }
cd /private/tmp/nl_hard2_m3/code/tools/biomedsql_benchmark/probquery
{ head; $PY -c "import neurolang, nl_core, neurolang_apps; print(neurolang.__file__, nl_core.__file__, neurolang_apps.__file__)"
  zsh $H "1880 real-table run on the model-counting fix" $PY /private/tmp/nl-hard2-diag/real.py 24 600; head; } > $LOG/real_lm.log 2>&1
{ head; VECLIB_MAXIMUM_THREADS=1 H2_CHILD_MB=9000 H2_MIN_FREE_GB=30 PQ_MESH=E zsh $H "engine check on the model-counting fix" \
    $PY hard2/replay_master_h2.py results/hard2/replay_lm.jsonl; $PY hard2/replay_master_h2.py report results/hard2/replay_lm.jsonl; head; } > $LOG/check_lm.log 2>&1
{ head; VECLIB_MAXIMUM_THREADS=1 H2_CHILD_MB=9000 H2_MIN_FREE_GB=30 PQ_MESH=E zsh $H "forms check on the model-counting fix" \
    $PY hard2/forms_h2.py results/hard2/forms_lm.jsonl $STORED; $PY hard2/forms_h2.py report results/hard2/forms_lm.jsonl; head; } > $LOG/forms_lm.log 2>&1
echo chain5 done
