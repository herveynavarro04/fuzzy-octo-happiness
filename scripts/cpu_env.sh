#!/bin/sh
# Source inside the API container for the real CPU configuration.
export FAKE_MODELS=false USE_RERANKER=false
export EMBED_URL=http://127.0.0.1:8002/v1 EMBED_MODEL=intfloat/multilingual-e5-small
export EMBED_DIM=384 EMBED_MAX_TOKENS=512 OPENSEARCH_INDEX=paper_chunks_cpu
export LLM_MODEL=${CPU_LLM_MODEL:-qwen3:1.7b}
export OLLAMA_PREFETCH=true
