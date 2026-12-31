#!/bin/zsh
# chain.sh: after the series on master, the series on the PR build, then the engine check on both builds,
# each in its own turn of the shared queue, one NeuroLang process at a time.
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
LOG=/private/tmp/nl-hard2-logs
while pgrep -f "series.sh /private/tmp/nl_hard2_m3" >/dev/null; do sleep 20; done
zsh $H "1880 reproduction on PR build" zsh /private/tmp/nl-hard2-diag/series.sh /private/tmp/nl_hard2_pr1882 > $LOG/series_pr1882.log 2>&1
for b in m3 pr1882; do
  d=/private/tmp/nl_hard2_$b/code/tools/biomedsql_benchmark/probquery
  cd $d
  VECLIB_MAXIMUM_THREADS=1 H2_CHILD_MB=9000 H2_MIN_FREE_GB=30 PQ_MESH=E zsh $H "engine check on $b" \
    /private/tmp/nl_hard2_$b/venv/bin/python hard2/replay_master_h2.py results/hard2/replay_$b.jsonl > $LOG/check_$b.log 2>&1
  /private/tmp/nl_hard2_$b/venv/bin/python hard2/replay_master_h2.py report results/hard2/replay_$b.jsonl >> $LOG/check_$b.log 2>&1
done
echo chain done
