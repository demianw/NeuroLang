#!/bin/bash
# PROTOCOL_HARD2_V4.md: builds the run directory of V4 on Lucha (the shared Mac), as lucha/h2l_setup.sh did for V2 and
# margaret/h2s_setup.sh on Margaret.   bash lucha/h4l_setup.sh DATA_DIR DB_DIR
# - $B/code/: NeuroLang at hard2/ENGINE_V4 ( git archive, unmodified), with the biomedsql engine of this branch (its
#   folder and its block of engines.yaml) and this commit's tools/biomedsql_benchmark laid over it; code/SHA and
#   code/HARNESS_SHA name the two commits;
# - code/.../probquery/data/: the tables of build_tables.py and build_mesh.py, from DATA_DIR, checked against
#   results/hard2/data.sha256; code/neurolang_data/probe/goldq/biomedsql/db/: the five BiomedSQL tables from DB_DIR,
#   checked against hard2/db.sha256;
# - $B/venv/: Python 3.12 (uv), the lock of amendment 27 (hard2/requirements.txt), then the four NeuroLang packages of
#   code/ with the dependencies they add, duckdb, psutil and psycopg; hard2/venv_freeze_lucha_v4.txt records it.
set -euo pipefail
DATA=$1; DBD=$2
B=/private/tmp/nl_hard2_m9939
ROOT=$(git rev-parse --show-toplevel)
PQ=tools/biomedsql_benchmark/probquery
ENG=packages/neurolang_apps/neurolang_apps/utils/engines
ENGINE=$(head -1 "$ROOT/$PQ/hard2/ENGINE_V4")
HARNESS=$(git rev-parse HEAD)
[ -z "$(git status --porcelain -- tools/biomedsql_benchmark ':!tools/biomedsql_benchmark/probquery/results')" ] || { echo "commit first"; exit 1; }
mkdir -p $B/code $B/logs
if [ -f $B/code/SHA ] && [ "$(cat $B/code/SHA)" != "$ENGINE" ]; then echo "$B/code holds another engine"; exit 1; fi
git -C "$ROOT" archive "$ENGINE" | tar -x -C $B/code
git -C "$ROOT" archive "$HARNESS" "$ENG/biomedsql" | tar -x -C $B/code
grep -q '^  biomedsql:$' $B/code/$ENG/engines.yaml || \
  git -C "$ROOT" show "$HARNESS:$ENG/engines.yaml" | sed -n '/^  biomedsql:$/,$p' >> $B/code/$ENG/engines.yaml
git -C "$ROOT" archive "$HARNESS" tools/biomedsql_benchmark | tar -x -C $B/code --exclude "$PQ/results/hard2"
mkdir -p $B/code/$PQ/results/hard2
git -C "$ROOT" archive "$HARNESS" "$PQ/results/hard2" | tar -x -C $B/code   # committed files only; run outputs stay
echo "$ENGINE" > $B/code/SHA; echo "$HARNESS" > $B/code/HARNESS_SHA
mkdir -p $B/code/$PQ/data; cp "$DATA"/*.parquet "$DATA"/mesh_ontology.ttl $B/code/$PQ/data/
(cd $B/code/$PQ && shasum -a 256 -c --quiet results/hard2/data.sha256) && echo "tables: as hashed"
D=$B/code/neurolang_data/probe/goldq/biomedsql/db; mkdir -p $D; cp "$DBD"/*.parquet $D/
(cd $D && shasum -a 256 -c --quiet $B/code/$PQ/hard2/db.sha256) && echo "BiomedSQL tables: as hashed"
export UV_NO_CONFIG=1 UV_PYTHON_INSTALL_DIR=/private/tmp/nl_hard2_run/python SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+${ENGINE:0:9}
[ -x $B/venv/bin/python ] || uv venv -q --managed-python --python 3.12 $B/venv
uv pip install -q --python $B/venv/bin/python -r $B/code/$PQ/hard2/requirements.txt
uv pip install -q --python $B/venv/bin/python --reinstall-package nl_expr --reinstall-package nl_core \
  --reinstall-package neurolang --reinstall-package neurolang_apps \
  $B/code/packages/nl_expr $B/code/packages/nl_core $B/code/packages/neurolang $B/code/packages/neurolang_apps
uv pip install -q --python $B/venv/bin/python duckdb==2.0.1 psutil 'psycopg[binary]==3.3.9'
uv pip freeze --python $B/venv/bin/python > $B/code/$PQ/hard2/venv_freeze_lucha_v4.txt
echo "set up $B: engine $ENGINE, harness $HARNESS"
