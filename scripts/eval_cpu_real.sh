#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root after ingesting the article. Ollama must be
# running on the host with qwen3:1.7b (or the model set in CPU_LLM_MODEL).
compose=(docker compose -f infra/docker-compose.yml --env-file .env)
"${compose[@]}" up -d --no-build --wait api
"${compose[@]}" exec -T -e CPU_LLM_MODEL="${CPU_LLM_MODEL:-qwen3:1.7b}" api sh -se <<'CONTAINER'
. /app/scripts/cpu_env.sh
test -s /app/data/chunks.jsonl
curl -fsS --max-time 10 "$OLLAMA_URL/api/version"

wait_for_http() {
    url=$1
    log_file=$2
    i=0
    until curl -fsS --max-time 5 "$url" >/dev/null 2>&1; do
        i=$((i + 1))
        if ! kill -0 "$child" 2>/dev/null || [ "$i" -ge 600 ]; then
            cat "$log_file"
            return 1
        fi
        sleep 2
    done
}

sh /app/scripts/serve_vllm_cpu.sh >/tmp/vllm-cpu.log 2>&1 &
child=$!
trap 'kill "$child" 2>/dev/null || true' EXIT
wait_for_http http://127.0.0.1:8002/health /tmp/vllm-cpu.log

if ! curl -fsS "$OPENSEARCH_URL/$OPENSEARCH_INDEX/_count" >/dev/null; then
    mkdir -p /tmp/real-retrieval/data
    cd /tmp/real-retrieval
    ln -sf /app/data/chunks.jsonl data/chunks.jsonl
    python -m retrieval.ingest embeddings
    python -m retrieval.ingest load
fi
python /app/scripts/prime_cpu_evaluation.py
kill "$child"
wait "$child" || true

uvicorn backend.main:app --host 127.0.0.1 --port 8004 >/tmp/ollama-eval-api.log 2>&1 &
child=$!
wait_for_http http://127.0.0.1:8004/healthz /tmp/ollama-eval-api.log
python /app/scripts/eval_answers.py --input /app/data/eval_questions.jsonl \
    --base http://127.0.0.1:8004 --out /app/data/eval_results_real_cpu.csv
CONTAINER
"${compose[@]}" cp api:/app/data/vllm_cpu_evidence.json docs/vllm_cpu_evidence.json
"${compose[@]}" cp api:/app/data/eval_results_real_cpu.csv data/eval_results_real_cpu.csv
