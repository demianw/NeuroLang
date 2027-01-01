#!/bin/zsh
# chain7.sh: after chain6.sh. The combined build (a copy of the packages of /private/tmp/nl-combined at ec18ae1be, with
# the biomedsql engine of the harness) on the master 6c807edef venv: real-table case, toy series, engine check, forms.
# Then, for each build, the programs of its forms run over the caps again with a 30 GB resident cap and 300 s
# (forms_h2.py rss, measured as rerun1880.py does). One NeuroLang process at a time, each step in its own queue turn.
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
LOG=/private/tmp/nl-hard2-logs
C=/private/tmp/nl_hard2_combined; CP=$C/packages
PY6=/private/tmp/nl_hard2_m6/venv/bin/python
Q6=/private/tmp/nl_hard2_m6/code/tools/biomedsql_benchmark/probquery
S=/private/tmp/claude-504/-Users-bot-claude/db959d9f-8920-5f2d-b37c-57b49fab3465/scratchpad/in.GCe
STORED=($S/qwen38-27b-ilaas-a22-e0-dev/S2.jsonl $S/qwen38-27b-ilaas-a22-e1-dev/S2.jsonl $S/qwen38-27b-ilaas-a22-e2-dev/S2.jsonl /private/tmp/nl_hard2_run/code/tools/biomedsql_benchmark/probquery/results/qwen38-27b-ilaas-h2set-n/dev/S2.jsonl)
freegb() { vm_stat | awk '/Pages (free|inactive|speculative)/{gsub("\\.","",$NF); s+=$NF} END{printf "%d", s*4096/2^30}'; }
while pgrep -f "nl-hard2-diag/chain6.sh" >/dev/null; do sleep 30; done
export VECLIB_MAXIMUM_THREADS=1 H2_CHILD_MB=9000 H2_MIN_FREE_GB=30 PQ_MESH=E PYTHONDONTWRITEBYTECODE=1
cd $Q6
(
  export PYTHONPATH=$CP/neurolang:$CP/nl_core:$CP/nl_expr:$CP/neurolang_apps H2_BUILD_COMMIT=$(cat $C/SHA)
  { echo "combined copy of $(cat $C/SHA)"; while (( $(freegb) < 30 )); do sleep 30; done; echo "free $(freegb) GB"
    zsh $H "1880 series on the combined build" zsh -c "$PY6 /private/tmp/nl-hard2-diag/real.py 24 600; $PY6 /private/tmp/nl-hard2-diag/drive.py $PY6 600 24 '5 10 4' '5 12 4' '5 13 4' '5 14 4' '5 25 4' '5 25 4 default 5979'"
  } > $LOG/series_comb.log 2>&1
  { zsh $H "engine check on the combined build" $PY6 hard2/replay_master_h2.py results/hard2/replay_comb.jsonl
    $PY6 hard2/replay_master_h2.py report results/hard2/replay_comb.jsonl; } > $LOG/check_comb.log 2>&1
  { zsh $H "forms check on the combined build" $PY6 hard2/forms_h2.py results/hard2/forms_comb.jsonl $STORED
    $PY6 hard2/forms_h2.py report results/hard2/forms_comb.jsonl; } > $LOG/forms_comb.log 2>&1
  zsh $H "30 GB pass, combined" $PY6 hard2/forms_h2.py rss results/hard2/forms_comb.jsonl 30 300 > $LOG/rss_comb.log 2>&1
)
( export PYTHONPATH=/private/tmp/nl-1880/packages/neurolang:/private/tmp/nl-1880/packages/nl_core:/private/tmp/nl-1880/packages/nl_expr
  echo "fix worktree HEAD $(git -C /private/tmp/nl-1880 rev-parse HEAD)" > $LOG/rss_fix2.log
  zsh $H "30 GB pass, fix" $PY6 hard2/forms_h2.py rss results/hard2/forms_fix2.jsonl 30 300 >> $LOG/rss_fix2.log 2>&1 )
zsh $H "30 GB pass, master 6c807edef" $PY6 hard2/forms_h2.py rss results/hard2/forms_m6.jsonl 30 300 > $LOG/rss_m6.log 2>&1
for b in m3 pr1882; do
  cd /private/tmp/nl_hard2_$b/code/tools/biomedsql_benchmark/probquery
  zsh $H "30 GB pass, $b" /private/tmp/nl_hard2_$b/venv/bin/python hard2/forms_h2.py rss results/hard2/forms_$b.jsonl 30 300 > $LOG/rss_$b.log 2>&1
done
echo chain7 done
