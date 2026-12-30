#!/bin/bash
# PROTOCOL_HARD2.md: lays the committed tools/biomedsql_benchmark of HEAD over $B/code on Margaret (the engine, the
# tables, results/ and the venv are left as h2s_setup.sh built them) and records the harness commit. Run on the Mac from
# a clean worktree:   bash margaret/h2s_deploy.sh
set -euo pipefail
B=/scratch/dwasserm/nl_hard2
SSH="ssh -F $HOME/ssh_config_dw"
ROOT=$(git rev-parse --show-toplevel)
[ -z "$(git status --porcelain -- tools/biomedsql_benchmark ':!tools/biomedsql_benchmark/probquery/results')" ] || { echo "commit first"; exit 1; }
HARNESS=$(git rev-parse HEAD)
T=$(mktemp -d /private/tmp/nlh2d.XXXX)
git -C "$ROOT" archive "$HARNESS" tools/biomedsql_benchmark | tar -x -C "$T"
rsync -a --exclude tools/biomedsql_benchmark/probquery/results/ --exclude tools/biomedsql_benchmark/probquery/data/ \
  -e "$SSH" "$T/tools/" margaret:$B/code/tools/
rm -rf "$T"
$SSH margaret "echo $HARNESS > $B/code/HARNESS_SHA; cd $B/code/tools/biomedsql_benchmark/probquery && sha256sum -c --quiet FROZEN_HARD2.sha256 && echo 'frozen files: as hashed'; cat $B/code/SHA"
echo "deployed harness $HARNESS"
