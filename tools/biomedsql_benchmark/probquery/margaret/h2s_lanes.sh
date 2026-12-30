#!/bin/bash
# PROTOCOL_HARD2.md: submits cells in at most 4 lanes (4 ILAAS clients), each lane a chain of h2s_cell jobs
# (--dependency=afterany). Run ON MARGARET's login node (sbatch only); the key comes on stdin, never on a command line:
#   printf '%s\n' "$ILAAS_API_KEY" | ssh -F ~/ssh_config_dw margaret 'bash .../margaret/h2s_lanes.sh dev'
#   ... 'bash .../margaret/h2s_lanes.sh scored'
# dev: the 40 development questions once on n, nl, s, p (one lane each). scored: the 15 scored cells, interleaved so
# that each lane mixes arms: n1 nb1 p2 nl3 | s1 n2 nb2 p3 | nl1 s2 n3 nb3 | p1 nl2 s3.
# A third form relaunches given cells (resume): ... h2s_lanes.sh cells "n:1 s:2" "nl:3"   (one quoted lane each)
set -euo pipefail
B=/scratch/dwasserm/nl_hard2
PQ=$B/code/tools/biomedsql_benchmark/probquery
read -r ILAAS_API_KEY
export ILAAS_API_KEY
[ -n "$ILAAS_API_KEY" ] || { echo "no key on stdin"; exit 1; }
[ ! -e $B/STOP ] || { echo "$B/STOP exists"; exit 1; }
cd $PQ
mem() { case $1 in n|nl|nb) echo 160G ;; p) echo 32G ;; s) echo 16G ;; esac; }
lane() {   # lane DEV "arm:run arm:run ..."
  local dev=$1 prev="" id
  for c in $2; do
    local arm=${c%%:*} run=${c##*:}
    id=$(ARM=$arm RUN=$run DEV=$dev sbatch --parsable --export=ALL --mem=$(mem $arm) \
         ${prev:+--dependency=afterany:$prev} margaret/h2s_cell.sbatch)
    echo "job $id: arm $arm run $run dev $dev${prev:+ after $prev}"
    prev=$id
  done
}
case $1 in
  dev) for a in n nl s p; do lane 1 "$a:1"; done ;;
  scored) lane 0 "n:1 nb:1 p:2 nl:3"; lane 0 "s:1 n:2 nb:2 p:3"; lane 0 "nl:1 s:2 n:3 nb:3"; lane 0 "p:1 nl:2 s:3" ;;
  cells) shift; for l in "$@"; do lane 0 "$l"; done ;;
  devcells) shift; for l in "$@"; do lane 1 "$l"; done ;;
esac
unset ILAAS_API_KEY
