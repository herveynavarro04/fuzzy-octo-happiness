#!/usr/bin/env bash
set -euo pipefail

work=$(mktemp -d /tmp/rag-concurrent.XXXXXX)
evidence_dir=/tmp/rag-concurrent
mkdir -p "$evidence_dir"
cp .env.example "$work/demo.env"
printf '\nFAKE_MODELS=true\nADMIN_TOKEN=ci-demo-only\n' >>"$work/demo.env"
export RAG_ENV_FILE="$work/demo.env"
compose=(docker compose -f infra/docker-compose.yml --env-file "$work/demo.env")
gateway=$(docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}')
export CPU_LLM_MODEL=qwen2.5:1.5b

sudo apt-get update -qq
sudo apt-get install -y -qq libnuma1
python3 -m pip install --disable-pip-version-check --user uv
uv="$HOME/.local/bin/uv"
"$uv" venv --python 3.12 "$work/vllm"
wheel=https://github.com/vllm-project/vllm/releases/download/v0.19.1/vllm-0.19.1%2Bcpu-cp38-abi3-manylinux_2_35_x86_64.whl
"$uv" pip install --python "$work/vllm/bin/python" --torch-backend cpu "$wheel"

bash scripts/start_ollama_wsl_cpu.sh
OMP_NUM_THREADS=2 VLLM_CPU_KVCACHE_SPACE=1 "$work/vllm/bin/vllm" serve intfloat/multilingual-e5-small \
    --served-model-name intfloat/multilingual-e5-small --runner pooling \
    --pooler-config '{"seq_pooling_type":"MEAN"}' --dtype float32 \
    --max-model-len 512 --max-num-seqs 1 --max-num-batched-tokens 512 \
    --enforce-eager --host "$gateway" --port 8002 >"$evidence_dir/vllm.log" 2>&1 &
embed_pid=$!
trap 'kill "$embed_pid" 2>/dev/null || true' EXIT
for ((attempt=0; attempt<120; attempt++)); do
    if curl -fsS "http://$gateway:8002/health" >/dev/null; then break; fi
    if ! kill -0 "$embed_pid"; then cat "$evidence_dir/vllm.log"; exit 1; fi
    sleep 2
done
curl -fsS "http://$gateway:8002/health"

"${compose[@]}" up -d --build --wait api
"${compose[@]}" exec -T -e CPU_LLM_MODEL="$CPU_LLM_MODEL" api bash -se <<'CONTAINER'
. /app/scripts/cpu_env.sh
export EMBED_URL=http://host.docker.internal:8002/v1
export CPU_LIVE_DEMO=true
python -m retrieval.ingest chunks
python -m retrieval.ingest embeddings
python -m retrieval.ingest load
uvicorn backend.main:app --host 127.0.0.1 --port 8004 >/tmp/concurrent-api.log 2>&1 &
for ((attempt=0; attempt<60; attempt++)); do
    if curl -fsS http://127.0.0.1:8004/healthz >/dev/null; then exit 0; fi
    sleep 1
done
cat /tmp/concurrent-api.log
exit 1
CONTAINER

before=$(grep -c 'POST /v1/embeddings HTTP.*200 OK' "$evidence_dir/vllm.log" || true)
"${compose[@]}" exec -T -e CPU_LLM_MODEL="$CPU_LLM_MODEL" api python - >"$evidence_dir/evidence.json" <<'PYTHON'
import json
import os
import httpx

question = "According to the review, what does the IN3 benchmark test by asking clarifying questions?"
with httpx.Client(base_url="http://127.0.0.1:8004", timeout=175) as client:
    health = client.get("/healthz").raise_for_status().json()
    result = client.post("/ask", json={"question": question, "mode": "chat"}).raise_for_status().json()
    latest = client.get("/admin/runs?limit=1", headers={"x-admin-token": "ci-demo-only"})
    run = latest.raise_for_status().json()[0]
print(json.dumps({"health": health, "question": question, "answer": result, "run": run}, indent=2))
assert health == {"ok": True, "fake_models": False}
assert result["answer"]["found_in_paper"] and result["answer"]["citations"]
assert result["answer"]["answer"].strip()
assert not result["answer"]["answer"].startswith(("El artículo dice:", "Pasaje de "))
assert not result["cache_hit"] and run["id"] == result["run_id"]
assert run["model"] == os.environ["CPU_LLM_MODEL"] and run["output_tokens"] > 0
PYTHON
after=$(grep -c 'POST /v1/embeddings HTTP.*200 OK' "$evidence_dir/vllm.log" || true)
test "$after" -gt "$before"
python3 - "$before" "$after" "$evidence_dir/evidence.json" <<'PYTHON'
import json
import sys
from pathlib import Path

path = Path(sys.argv[3])
evidence = json.loads(path.read_text())
evidence["vllm_embedding_requests_during_answer"] = int(sys.argv[2]) - int(sys.argv[1])
path.write_text(json.dumps(evidence, indent=2) + "\n")
PYTHON
cat "$evidence_dir/evidence.json"
