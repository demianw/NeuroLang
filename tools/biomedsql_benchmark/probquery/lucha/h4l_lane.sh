#!/bin/zsh
# PROTOCOL_HARD2_V4.md: one lane on Lucha, cells one after the other, niced; resumable (a relaunched cell resumes at its
# first question without a record). As lucha/h2l_lane.sh of V2, on the V4 build (/private/tmp/nl_hard2_m9939,
# hard2/ENGINE_V4, FROZEN_HARD2_V4.sha256), for one model (qwen: arms n, nl, nb, s; deepseek: arms n and s, run 1),
# every cell through lucha/h4l_cell.py (one fresh process per question, the per-query limit of 16,000 MB and 300 s for
# both languages, one NeuroLang process at a time across the lanes). VECLIB_MAXIMUM_THREADS=1
# lets the agent's queries run in forked children on macOS (neurolang_apps.BLAS_FORK_SAFE), as they do on Linux. The
# key (ILAAS_API_KEY for qwen, OPENROUTER_API_KEY for deepseek) comes from the environment only.
#   nohup zsh lucha/h4l_lane.sh MODEL NAME DEV "arm:run arm:run ..." > /private/tmp/nl-hard2-logs/lane4_NAME.log 2>&1 &
# The stop rule: hard2/cell.py's guard writes $B/STOP and calls `scancel`, which here is $B/bin/scancel (h4l_scancel.py):
# it ends every V4 lane of this experiment and all their processes.
B=/private/tmp/nl_hard2_m9939
PQ=$B/code/tools/biomedsql_benchmark/probquery
MODEL=$1; NAME=$2; DEV=$3; CELLS=$4
mkdir -p $B/lanes; echo $$ > $B/lanes/$NAME.pid
trap 'rm -f $B/lanes/$NAME.pid' EXIT
cd $PQ
case $MODEL in qwen) KEY=$ILAAS_API_KEY;; deepseek) KEY=$OPENROUTER_API_KEY;; *) echo "model qwen or deepseek"; exit 1;; esac
[[ -n $KEY ]] || { echo "no key in the environment"; exit 1; }; unset KEY
[[ $(cat $B/code/SHA) == $(head -1 hard2/ENGINE_V4) ]] || { echo "engine $(cat $B/code/SHA) is not hard2/ENGINE_V4"; exit 1; }
[[ $DEV == 1 ]] || [[ -f PROTOCOL_HARD2_V4.at ]] || { echo "no scored call before PROTOCOL_HARD2_V4.at"; exit 1; }
shasum -a 256 -c --quiet FROZEN_HARD2_V4.sha256 || { echo "a frozen file differs"; exit 1; }
export PATH=$B/bin:$PATH USER=${USER:-bot} VECLIB_MAXIMUM_THREADS=1
echo "lane $NAME ($MODEL) pid $$ on $(hostname); engine $(cat $B/code/SHA); harness $(cat $B/code/HARNESS_SHA); dev $DEV; cells $CELLS"
for c in ${=CELLS}; do
  [[ -e $B/STOP ]] && { echo "STOP exists: lane $NAME ends"; exit 3; }
  arm=${c%%:*}; run=${c##*:}
  echo "== $(date '+%F %T') cell $arm run $run dev $DEV"
  nice -n 10 $B/venv/bin/python -W ignore lucha/h4l_cell.py $MODEL $arm $run ${${DEV:#0}:+--dev}
  rc=$?
  echo "== $(date '+%F %T') cell $arm run $run exit $rc"
  [[ $rc == 3 || -e $B/STOP ]] && { echo "stop rule: lane $NAME ends"; exit 3; }
  [[ $rc == 4 ]] && { echo "DeepSeek spending cap: lane $NAME ends"; exit 4; }
done
echo "lane $NAME DONE $(date '+%F %T')"
