#!/bin/zsh
# chain4.sh: after chain3.sh, the default solvers on the master forms records whose solver refusal was not counted as a
# refusal when they ran (hard2/forms_h2.py fill), in its own turn of the queue.
H=/private/tmp/nl-hard2/tools/biomedsql_benchmark/probquery/lucha/h2l_heavy.sh
while pgrep -f "nl-hard2-diag/chain3.sh" >/dev/null; do sleep 20; done
cd /private/tmp/nl_hard2_m3/code/tools/biomedsql_benchmark/probquery
VECLIB_MAXIMUM_THREADS=1 H2_CHILD_MB=9000 H2_MIN_FREE_GB=30 PQ_MESH=E zsh $H "forms fill on m3" \
  /private/tmp/nl_hard2_m3/venv/bin/python hard2/forms_h2.py fill results/hard2/forms_m3.jsonl > /private/tmp/nl-hard2-logs/fill_m3.log 2>&1
echo chain4 done
