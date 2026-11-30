#!/usr/bin/env bash
set -eu

. /app/scripts/cpu_env.sh
export CPU_LIVE_DEMO=true
export HF_HOME=/app/data/hf_cpu TOKENIZERS_PARALLELISM=false
if ! curl -fsS --max-time 5 "$OLLAMA_URL/api/version"; then
    printf 'Ollama is not ready; the API will use available evidence until it responds.\n' >&2
fi

wait_for_embeddings() {
    i=0
    until curl -fsS --max-time 3 http://127.0.0.1:8002/healthz >/dev/null 2>&1 ||
          curl -fsS --max-time 3 http://127.0.0.1:8002/health >/dev/null 2>&1; do
        i=$((i + 1))
        if ! kill -0 "$embed_pid" 2>/dev/null || [ "$i" -ge 600 ]; then
            return 1
        fi
        sleep 2
    done
}

embed_pid=
api_pid=
cleanup() {
    for pid in "$api_pid" "$embed_pid"; do
        if [ -n "$pid" ]; then kill "$pid" 2>/dev/null || true; fi
    done
}
trap 'cleanup' EXIT
trap 'exit 143' TERM INT

index_status=
for attempt in $(seq 1 90); do
    index_status=$(curl -s --max-time 4 -o /dev/null -w '%{http_code}' \
        "$OPENSEARCH_URL/$OPENSEARCH_INDEX/_count" || true)
    case "$index_status" in
        200|404) break ;;
    esac
    sleep 2
done
case "$index_status" in
    200|404) ;;
    *) printf 'OpenSearch did not become ready (HTTP %s)\n' "$index_status" >&2; exit 1 ;;
esac

if [[ "$index_status" == 404 ]]; then
    if [ ! -s /app/data/chunks.jsonl ]; then
        python -m retrieval.ingest chunks
    fi
    sh /app/scripts/serve_vllm_cpu.sh &
    embed_pid=$!
    wait_for_embeddings
    mkdir -p /tmp/real-retrieval/data
    cd /tmp/real-retrieval
    ln -sf /app/data/chunks.jsonl data/chunks.jsonl
    python -m retrieval.ingest embeddings
    python -m retrieval.ingest load
    kill "$embed_pid"
    wait "$embed_pid" || true
    embed_pid=
    cd /app
fi

# The same E5 weights and mean pooling keep queries in the indexed vector space.
# Free the vLLM engine's memory before serving live answers with Ollama.
if [[ "${CPU_EMBED_SERVER:-transformers}" == lexical ]]; then
    exec uvicorn backend.main:app --host 0.0.0.0 --port 8000
fi
if [[ "${CPU_EMBED_SERVER:-transformers}" == vllm ]]; then
    sh /app/scripts/serve_vllm_cpu.sh &
else
    CPU_RETRIEVAL_THREADS=2 CPU_RETRIEVAL_RERANK=false CPU_RETRIEVAL_PORT=8002 \
        python /app/scripts/serve_cpu_retrieval.py &
fi
embed_pid=$!
wait_for_embeddings
uvicorn backend.main:app --host 0.0.0.0 --port 8000 &
api_pid=$!
wait -n "$api_pid" "$embed_pid"
