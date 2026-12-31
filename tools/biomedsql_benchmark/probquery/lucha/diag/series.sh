#!/bin/zsh
# series.sh BUILD_DIR: the real-table program of the memory diagnosis, then the toy series, one child at a time
# (24 GB footprint cap, 600 s), on the build in BUILD_DIR (code/ and venv/).
M=$1; PY=$M/venv/bin/python
free=$(vm_stat | awk '/Pages (free|inactive|speculative)/{gsub("\\.","",$NF); s+=$NF} END{printf "%d", s*4096/2^30}')
echo "build $(cat $M/code/SHA 2>/dev/null) free $free GB $(date '+%F %T')"
(( free >= 30 )) || { echo "less than 30 GB free: not run"; exit 1; }
cd $M/code/tools/biomedsql_benchmark/probquery
$PY /private/tmp/nl-hard2-diag/real.py 24 600
$PY /private/tmp/nl-hard2-diag/drive.py $PY 600 24 "5 10 4" "5 12 4" "5 13 4" "5 14 4" "5 25 4" "5 25 4 default 5979"
