#!/bin/zsh
# chain2.sh: after chain.sh, the forms check (hard2/forms_h2.py) on both builds, each in its own turn of the queue.
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
LOG=/private/tmp/nl-hard2-logs
S=/private/tmp/claude-504/-Users-bot-claude/db959d9f-8920-5f2d-b37c-57b49fab3465/scratchpad/in.GCe
STORED=($S/qwen38-27b-ilaas-a22-e0-dev/S2.jsonl $S/qwen38-27b-ilaas-a22-e1-dev/S2.jsonl $S/qwen38-27b-ilaas-a22-e2-dev/S2.jsonl /private/tmp/nl_hard2_run/code/tools/biomedsql_benchmark/probquery/results/qwen38-27b-ilaas-h2set-n/dev/S2.jsonl)
while pgrep -f "nl-hard2-diag/chain.sh" >/dev/null; do sleep 20; done
for b in m3 pr1882; do
  d=/private/tmp/nl_hard2_$b/code/tools/biomedsql_benchmark/probquery
  cd $d
  VECLIB_MAXIMUM_THREADS=1 H2_CHILD_MB=9000 H2_MIN_FREE_GB=30 PQ_MESH=E zsh $H "forms check on $b" \
    /private/tmp/nl_hard2_$b/venv/bin/python hard2/forms_h2.py results/hard2/forms_$b.jsonl $STORED > $LOG/forms_$b.log 2>&1
  /private/tmp/nl_hard2_$b/venv/bin/python hard2/forms_h2.py report results/hard2/forms_$b.jsonl >> $LOG/forms_$b.log 2>&1
done
echo chain2 done
