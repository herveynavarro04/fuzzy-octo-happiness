#!/usr/bin/env bash
set -euo pipefail

# The WSL Docker Engine reaches this host through its bridge gateway.
data_root=${XDG_DATA_HOME:-"$HOME/.local/share"}
ollama_dir="$data_root/rag-ollama-legacy"
binary="$ollama_dir/bin/ollama"
if [[ ! -x "$binary" ]]; then
    mkdir -p "$ollama_dir"
    curl -fsSL --retry 2 https://github.com/ollama/ollama/releases/download/v0.11.11/ollama-linux-amd64.tgz |
        tar -xzf - -C "$ollama_dir" --exclude='*/cuda*' --exclude='*/rocm*' --exclude='*/vulkan*'
fi

gateway=$(docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}')
export OLLAMA_HOST="$gateway:11434" OLLAMA_MODELS="$data_root/rag-ollama/models"
export OLLAMA_CONTEXT_LENGTH=2048 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_FLASH_ATTENTION=false
if ! curl -fsS "http://$OLLAMA_HOST/api/version" >/dev/null 2>&1; then
    nohup "$binary" serve >"$ollama_dir/server.log" 2>&1 </dev/null &
    child=$!
    for attempt in $(seq 1 30); do
        if curl -fsS "http://$OLLAMA_HOST/api/version" 2>/dev/null; then break; fi
        if ! kill -0 "$child" 2>/dev/null || [[ "$attempt" -eq 30 ]]; then
            cat "$ollama_dir/server.log"
            exit 1
        fi
        sleep 1
    done
fi
"$binary" pull "${CPU_LLM_MODEL:-qwen3:0.6b}"
