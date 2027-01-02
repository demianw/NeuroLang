#!/bin/zsh
# Harness shake-down on Albert (hard2/albert_h4.py): one development lane of DeepSeek V4 Flash on the V4 build, cells
# one after the other with lucha/h4l_albert_cell.py, niced, resumable. Development questions only. The key
# ALBERT_API_KEY comes from the environment only. Its pid sits with the V4 lanes, so scancel and the memory watch of V4
# cover it.   nohup zsh lucha/h4l_albert_lane.sh NAME "n s" > /private/tmp/nl-hard2-logs/lane4_NAME.log 2>&1 &
B=/private/tmp/nl_hard2_m9939
PQ=$B/code/tools/biomedsql_benchmark/probquery
NAME=$1; ARMS=$2
mkdir -p $B/lanes; echo $$ > $B/lanes/$NAME.pid
trap 'rm -f $B/lanes/$NAME.pid' EXIT
cd $PQ
[[ -n $ALBERT_API_KEY ]] || { echo "no key in the environment"; exit 1; }
[[ $(cat $B/code/SHA) == $(head -1 hard2/ENGINE_V4) ]] || { echo "engine is not hard2/ENGINE_V4"; exit 1; }
shasum -a 256 -c --quiet FROZEN_HARD2_V4.sha256 || { echo "a frozen file differs"; exit 1; }
export PATH=$B/bin:$PATH USER=${USER:-bot} VECLIB_MAXIMUM_THREADS=1
echo "lane $NAME (albert, development) pid $$; engine $(cat $B/code/SHA); harness $(cat $B/code/HARNESS_SHA); arms $ARMS"
for arm in ${=ARMS}; do
  [[ -e $B/STOP ]] && { echo "STOP exists: lane $NAME ends"; exit 3; }
  echo "== $(date '+%F %T') cell $arm (albert, dev)"
  nice -n 10 $B/venv/bin/python -W ignore lucha/h4l_albert_cell.py $arm --dev
  rc=$?
  echo "== $(date '+%F %T') cell $arm exit $rc"
  [[ $rc == 3 || -e $B/STOP ]] && { echo "stop rule: lane $NAME ends"; exit 3; }
done
echo "lane $NAME DONE $(date '+%F %T')"
