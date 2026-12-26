#!/bin/bash
# PROTOCOL_HARD2.md, steps 1 to 3 with no model call, on a compute node: the build is the one of hard2/ENGINE, the
# installed packages are those of code/, the tables are those hashed; the default solvers of the engine; the prompts of
# the four arms (hard2/prompts_h2.py); the leak check (hard2/leaks_h2.py); the engine check (hard2/replay_h2.py) on the
# stored programs of $B/inputs.   sbatch margaret/h2s_prep.sbatch       (STEPS="prompts leaks replay" by default)
#SBATCH --job-name=h2s_prep
#SBATCH --partition=parietal
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/dwasserm/nl_hard2/logs/prep_%j.out
set -e
B=/scratch/dwasserm/nl_hard2
PQ=$B/code/tools/biomedsql_benchmark/probquery
PY=$B/venv/bin/python
cd $PQ
echo "node $(hostname); engine $(cat $B/code/SHA); harness $(cat $B/code/HARNESS_SHA)"
[ "$(cat $B/code/SHA)" = "$(head -1 hard2/ENGINE)" ] || { echo "engine $(cat $B/code/SHA) is not hard2/ENGINE"; exit 1; }
for p in nl_expr nl_core neurolang neurolang_apps; do
  diff -rq -x __pycache__ -x '*.pyc' -x tests $B/code/packages/$p/$p \
    "$($PY -c "import $p, os; print(os.path.dirname($p.__file__))")" || { echo "installed $p differs from code/"; exit 1; }
done
(cd $B/code/neurolang_data/probe/goldq/biomedsql/db && sha256sum -c --quiet $PQ/hard2/db.sha256) && echo "BiomedSQL tables: as hashed"
mkdir -p results/hard2
sha256sum data/*.parquet data/mesh_ontology.ttl > results/hard2/data.sha256
$PY - <<'EOF' 2>&1 | tee results/hard2/solvers.txt
from neurolang.frontend import NeurolangPDL
nl = NeurolangPDL()
for k in ("probabilistic_solvers", "probabilistic_marg_solvers"):
    print(k, "of NeurolangPDL() (arm N):", [f.__module__ + "." + f.__qualname__ for f in getattr(nl, k)])
EOF
export PQ_SET=hard2 PQ_MESH=E
for S in ${STEPS:-prompts leaks replay}; do
  case $S in
    prompts) $PY -W ignore hard2/prompts_h2.py ;;
    leaks) $PY -W ignore hard2/leaks_h2.py || echo "LEAK CHECK FAILED" ;;
    replay) $PY -W ignore hard2/replay_h2.py results/hard2/replay.jsonl $B/inputs/*/S2.jsonl
            $PY hard2/replay_h2.py report results/hard2/replay.jsonl ;;
  esac
done
