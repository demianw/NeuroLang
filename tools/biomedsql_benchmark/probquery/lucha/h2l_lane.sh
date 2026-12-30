#!/bin/zsh
# PROTOCOL_HARD2_V2.md: one lane on Lucha, cells one after the other, niced; resumable (a relaunched cell resumes at its
# first question without a record). Arms n, nl, nb: lucha/h2l_cell.py (one fresh process per question); arm s:
# hard2/cell.py. VECLIB_MAXIMUM_THREADS=1 lets the agent's queries run in forked children with their memory cap on macOS
# (neurolang_apps.BLAS_FORK_SAFE), as they do on Linux. The key ILAAS_API_KEY comes from the environment only.
#   nohup zsh lucha/h2l_lane.sh NAME DEV "arm:run arm:run ..." > /private/tmp/nl-hard2-logs/lane_NAME.log 2>&1 &
# The stop rule: hard2/cell.py writes $B/STOP and calls `scancel`, which on Lucha is $B/bin/scancel (h2l_scancel.py):
# it ends every lane of this experiment and all their processes.
B=/private/tmp/nl_hard2_run
PQ=$B/code/tools/biomedsql_benchmark/probquery
NAME=$1; DEV=$2; CELLS=$3
mkdir -p $B/lanes; echo $$ > $B/lanes/$NAME.pid
trap 'rm -f $B/lanes/$NAME.pid' EXIT
cd $PQ
[[ -n $ILAAS_API_KEY ]] || { echo "no key in the environment"; exit 1; }
[[ $(cat $B/code/SHA) == $(head -1 hard2/ENGINE_V2) ]] || { echo "engine $(cat $B/code/SHA) is not hard2/ENGINE_V2"; exit 1; }
[[ $DEV == 1 ]] || [[ -f PROTOCOL_HARD2_V2.at ]] || { echo "no scored call before PROTOCOL_HARD2_V2.at"; exit 1; }
shasum -a 256 -c --quiet FROZEN_HARD2_V2.sha256 || { echo "a frozen file differs"; exit 1; }
export PATH=$B/bin:$PATH USER=${USER:-bot} VECLIB_MAXIMUM_THREADS=1
echo "lane $NAME pid $$ on $(hostname); engine $(cat $B/code/SHA); harness $(cat $B/code/HARNESS_SHA); dev $DEV; cells $CELLS"
for c in ${=CELLS}; do
  [[ -e $B/STOP ]] && { echo "STOP exists: lane $NAME ends"; exit 3; }
  arm=${c%%:*}; run=${c##*:}
  echo "== $(date '+%F %T') cell $arm run $run dev $DEV"
  [[ $arm == s ]] && runner=hard2/cell.py || runner=lucha/h2l_cell.py
  nice -n 10 $B/venv/bin/python -W ignore $runner $arm $run ${${DEV:#0}:+--dev}
  rc=$?
  echo "== $(date '+%F %T') cell $arm run $run exit $rc"
  [[ $rc == 3 || -e $B/STOP ]] && { echo "stop rule: lane $NAME ends"; exit 3; }
done
echo "lane $NAME DONE $(date '+%F %T')"
