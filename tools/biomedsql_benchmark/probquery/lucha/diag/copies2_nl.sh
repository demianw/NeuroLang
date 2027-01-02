#!/bin/bash
# NeuroLang dry run of "right on every copy": the 444 engine-check programs (default setting) on the original and the
# six copies. Starts after the NeuroLang development lanes end; registers in $B/lanes so h4l_memwatch.py watches it;
# per table set: 30 GB free memory, then the heavy-queue turn, then nl.lock.
B=/private/tmp/nl_hard2_m9939
P=$B/code/tools/biomedsql_benchmark/probquery
cd $P
export PQ_QUERY_LIMIT_MB=16000 PQ_MESH=E VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
while ls $B/lanes/*-dev-engine.pid >/dev/null 2>&1; do sleep 60; done
echo "development NeuroLang lanes ended $(date '+%F %T')"
echo $$ > $B/lanes/copies-nl.pid; trap 'rm -f $B/lanes/copies-nl.pid' EXIT
pgrep -f h4l_memwatch.py >/dev/null || { echo "memory watch not running, stop"; exit 5; }
freegb() { vm_stat | awk '/page size of/{ps=$8} /Pages free|Pages speculative|Pages inactive/{gsub("\\.","",$NF); s+=$NF} END{printf "%d", s*ps/2^30}'; }
rm -f results/hard2/copies2/run_nl.jsonl
for d in data /private/tmp/nl-hard2-copies2/probabilities-1 /private/tmp/nl-hard2-copies2/probabilities-2 /private/tmp/nl-hard2-copies2/probabilities-3 /private/tmp/nl-hard2-copies2/rows-1 /private/tmp/nl-hard2-copies2/rows-2 /private/tmp/nl-hard2-copies2/rows-3; do
  [ -e $B/STOP ] || [ -e $B/MEMSTOP ] && { echo "STOP or MEMSTOP present, stop"; exit 3; }
  until [ "$(freegb)" -ge 30 ]; do echo "free memory $(freegb) GB < 30, waiting"; sleep 60; done
  echo "free memory $(freegb) GB; $(basename $d)"
  zsh lucha/h2l_heavy.sh copies-nl-$(basename $d) $B/venv/bin/python lucha/h4l_nl_locked.py \
    $B/venv/bin/python -W ignore hard2/replay_copies_h2.py run results/hard2/copies2/run_nl.jsonl $d datalog --solvers default results/hard2/v4/replay_m9939.jsonl
done
echo copies2_nl done
