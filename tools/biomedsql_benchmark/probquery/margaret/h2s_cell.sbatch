#!/bin/bash
# PROTOCOL_HARD2.md: one cell (ARM, RUN) per job, one ILAAS client (hard2/cell.py). The key ILAAS_API_KEY comes in the
# environment of the submitting shell (read from ssh stdin, then sbatch --export=ALL); never on a command line or in a
# file. All jobs of this experiment are named h2s_*, so that the stop rule cancels them together:
#   scancel -u dwasserm -n h2s_cell
#   ARM=n RUN=1 DEV=1 sbatch --export=ALL --mem=160G margaret/h2s_cell.sbatch    (n, nl, nb: 160G; p: 32G; s: 16G)
# Memory: an N, NL or NB client is its engine plus query children (30,000 MB each by datalog_agent.py), but the engine
# check of job 1090108 (requested 64G) peaked at 156 GB, so 160G is asked, as nlbo_agent does; P runs its
# own PostgreSQL server (provsql_agent.py, copy of the template agentdb_a18). Scored cells need ../PROTOCOL_HARD2.at.
#SBATCH --job-name=h2s_cell
#SBATCH --partition=parietal
#SBATCH --cpus-per-task=4
#SBATCH --time=72:00:00
#SBATCH --output=/scratch/dwasserm/nl_hard2/logs/cell_%j.out
set -e
B=/scratch/dwasserm/nl_hard2
PQ=$B/code/tools/biomedsql_benchmark/probquery
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt PQ_PROVSQL_TEMPLATE=/scratch/dwasserm/nl_provsql/agentdb_a18
[ -n "$ILAAS_API_KEY" ] || { echo "no key in the environment"; exit 1; }
cd $PQ
[ "$(cat $B/code/SHA)" = "$(head -1 hard2/ENGINE)" ] || { echo "engine $(cat $B/code/SHA) is not hard2/ENGINE"; exit 1; }
[ "$DEV" = 1 ] || [ -f PROTOCOL_HARD2.at ] || { echo "no scored call before PROTOCOL_HARD2.at"; exit 1; }
[ "$DEV" = 1 ] || sha256sum -c --quiet FROZEN_HARD2.sha256 || { echo "a frozen file differs"; exit 1; }
echo "node $(hostname); engine $(cat $B/code/SHA); harness $(cat $B/code/HARNESS_SHA); arm $ARM run $RUN dev ${DEV:-0} rerun ${RERUN:-0}"
$B/venv/bin/python -W ignore hard2/cell.py $ARM $RUN $([ "$DEV" = 1 ] && echo --dev) $([ "$RERUN" = 1 ] && echo --rerun)
