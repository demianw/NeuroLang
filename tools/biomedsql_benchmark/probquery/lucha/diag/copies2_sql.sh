cd /private/tmp/nl_hard2_m9939/code/tools/biomedsql_benchmark/probquery
export PQ_QUERY_LIMIT_MB=16000 PQ_MESH=E VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
S="results/qwen38-27b-ilaas-a18-s1e/S1.jsonl results/qwen38-27b-ilaas-a18-s1e-rep2/S1.jsonl results/qwen38-27b-ilaas-a18-s1e-rep3/S1.jsonl"
rm -f results/hard2/copies2/run_sql.jsonl
for d in data /private/tmp/nl-hard2-copies2/probabilities-1 /private/tmp/nl-hard2-copies2/probabilities-2 /private/tmp/nl-hard2-copies2/probabilities-3 /private/tmp/nl-hard2-copies2/rows-1 /private/tmp/nl-hard2-copies2/rows-2 /private/tmp/nl-hard2-copies2/rows-3; do
  nice -n 10 /private/tmp/nl_hard2_m9939/venv/bin/python -W ignore hard2/replay_copies_h2.py run results/hard2/copies2/run_sql.jsonl $d sql $S
done
echo copies2_sql done
