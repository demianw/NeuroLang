#!/bin/bash
# The second set of harder templates (PROTOCOL_HARD2.md): builds the one scratch
# directory of this experiment on Margaret. Run on the Mac, from a committed
# worktree of feat/biomedsql-engine (no git clone on Margaret).
#   bash margaret/h2s_setup.sh DATA_DIR
# - code/: NeuroLang at ENGINE (hard2/ENGINE; git archive, unmodified), with
#   the biomedsql engine of this branch (its folder and its block of
#   engines.yaml, as amend22_engine.sh) and this commit's
#   tools/biomedsql_benchmark folder laid over it; code/SHA and
#   code/HARNESS_SHA name the two commits;
# - code/.../probquery/data/: the git-ignored tables of build_tables.py and
#   build_mesh.py (rsync from DATA_DIR, the probquery/data of a checkout);
# - code/neurolang_data/probe/goldq/biomedsql/db/: the five BiomedSQL tables,
#   copied from /scratch/dwasserm/nl_biomedsql_orig/db and checked against
#   hard2/db.sha256 (on a compute node);
# - venv/: Python 3.12 (in python/), the dependencies of the lock of amendment
#   27's engine (hard2/requirements.txt), the four NeuroLang packages of code/
#   (no dependencies), duckdb, psutil and psycopg; uv's cache in scratch.
#   The install runs on a compute node (srun); only mkdir, rsync and srun run
#   on the login node.
# PostgreSQL + ProvSQL (arm P) are read from /scratch/dwasserm/nl_provsql/opt
# and the template agentdb_a18, both read only.
set -euo pipefail
DATA=$1
B=/scratch/dwasserm/nl_hard2
SSH="ssh -F $HOME/ssh_config_dw margaret"
RSYNC_SSH="ssh -F $HOME/ssh_config_dw"
ROOT=$(git rev-parse --show-toplevel)
PQ=tools/biomedsql_benchmark/probquery
ENG=packages/neurolang_apps/neurolang_apps/utils/engines
ENGINE=$(head -1 "$ROOT/$PQ/hard2/ENGINE")
HARNESS=$(git rev-parse HEAD)
[ -z "$(git status --porcelain -- tools/biomedsql_benchmark ':!tools/biomedsql_benchmark/probquery/results')" ] || { echo "commit first"; exit 1; }
T=$(mktemp -d /private/tmp/nlh2.XXXX)
git -C "$ROOT" archive "$ENGINE" | tar -x -C "$T"
git -C "$ROOT" archive "$HARNESS" "$ENG/biomedsql" | tar -x -C "$T"
git -C "$ROOT" show "$HARNESS:$ENG/engines.yaml" | sed -n '/^  biomedsql:$/,$p' >> "$T/$ENG/engines.yaml"
git -C "$ROOT" archive "$HARNESS" tools/biomedsql_benchmark | tar -x -C "$T"
echo "$ENGINE" > "$T/SHA"; echo "$HARNESS" > "$T/HARNESS_SHA"
mkdir -p "$T/$PQ/data"
cp "$DATA"/*.parquet "$DATA"/mesh_ontology.ttl "$T/$PQ/data/"
$SSH "mkdir -p $B/code/$PQ/results/prompts/a18 $B/logs"
rsync -a --delete --exclude "$PQ/results/" --exclude neurolang_data/ -e "$RSYNC_SSH" "$T/" margaret:$B/code/
rsync -a -e "$RSYNC_SSH" "$ROOT/$PQ/results/prompts/a18/" margaret:$B/code/$PQ/results/prompts/a18/   # the first set's prompts, for prompts_h2.py
rm -rf "$T"
$SSH "srun -p parietal -c 4 --mem=16G -t 60 bash -c \"set -e; export UV_NO_CONFIG=1 UV_CACHE_DIR=$B/uv_cache UV_PYTHON_INSTALL_DIR=$B/python SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+${ENGINE:0:9}; UV=\\\$HOME/.guix-profile/bin/uv
  D=$B/code/neurolang_data/probe/goldq/biomedsql/db; mkdir -p \\\$D; cd \\\$D
  sha256sum -c --quiet $B/code/$PQ/hard2/db.sha256 2>/dev/null || { cp /scratch/dwasserm/nl_biomedsql_orig/db/*.parquet .; sha256sum -c $B/code/$PQ/hard2/db.sha256; }
  cd $B/code
  [ -x $B/venv/bin/python ] && $B/venv/bin/python -c 1 || { rm -rf $B/venv; \\\$UV python install 3.12 && \\\$UV venv --managed-python --python 3.12 $B/venv; }
  \\\$UV pip install -q --python $B/venv/bin/python -r $B/code/$PQ/hard2/requirements.txt
  \\\$UV pip install -q --python $B/venv/bin/python --no-deps ./packages/nl_expr ./packages/nl_core ./packages/neurolang ./packages/neurolang_apps
  \\\$UV pip install -q --python $B/venv/bin/python duckdb==2.0.1 psutil 'psycopg[binary]==3.3.9'
  \\\$UV pip freeze --python $B/venv/bin/python > $B/code/$PQ/hard2/venv_freeze.txt\""
echo "set up $B: engine $ENGINE, harness $HARNESS"
