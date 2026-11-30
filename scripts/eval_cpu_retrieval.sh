#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root after ingesting the PDF with Docling.
compose=(docker compose -f infra/docker-compose.yml --env-file .env)
"${compose[@]}" up -d --no-build --wait api
"${compose[@]}" cp scripts/serve_cpu_retrieval.py api:/tmp/serve_cpu_retrieval.py
"${compose[@]}" exec -T api sh -se <<'CONTAINER'
export HF_HOME=/app/data/hf_cpu TOKENIZERS_PARALLELISM=false
export FAKE_MODELS=false USE_RERANKER=true EMBED_DIM=384 OPENSEARCH_INDEX=paper_chunks_cpu
export EMBED_URL=http://127.0.0.1:8001/v1 RERANK_URL=http://127.0.0.1:8001/v1
export EMBED_MODEL=intfloat/multilingual-e5-small
export RERANK_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1

python /tmp/serve_cpu_retrieval.py >/tmp/cpu-retrieval.log 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
echo "Loading CPU models..."
for attempt in $(seq 1 300); do
    if curl -fsS http://127.0.0.1:8001/healthz >/dev/null 2>&1; then break; fi
    if ! kill -0 "$server" 2>/dev/null || [ "$attempt" -eq 300 ]; then
        cat /tmp/cpu-retrieval.log
        exit 1
    fi
    sleep 2
done

mkdir -p /tmp/cpu-retrieval/data
cd /tmp/cpu-retrieval
ln -sf /app/data/chunks.jsonl data/chunks.jsonl
python -m retrieval.ingest embeddings
python -m retrieval.ingest load
python /app/scripts/eval_retrieval.py /app/data/eval_questions.jsonl -k 5
CONTAINER
