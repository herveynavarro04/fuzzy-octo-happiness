#!/bin/sh
set -eu

# Run inside the API container. Its base image already contains PyTorch CPU.
venv=${VLLM_CPU_VENV:-/app/data/vllm-cpu}
wheel=https://github.com/vllm-project/vllm/releases/download/v0.19.1/vllm-0.19.1%2Bcpu-cp38-abi3-manylinux_2_35_x86_64.whl
if [ ! -x "$venv/bin/vllm" ]; then
    python -m venv --system-site-packages "$venv"
    "$venv/bin/pip" install --no-cache-dir "$wheel"
fi

export HF_HOME=${HF_HOME:-/app/data/hf_cpu}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export VLLM_CPU_KVCACHE_SPACE=${VLLM_CPU_KVCACHE_SPACE:-1}
exec "$venv/bin/python" "$venv/bin/vllm" serve intfloat/multilingual-e5-small \
    --served-model-name intfloat/multilingual-e5-small --runner pooling \
    --pooler-config '{"seq_pooling_type":"MEAN"}' --dtype float32 \
    --max-model-len 512 --max-num-seqs 2 --max-num-batched-tokens 512 \
    --enforce-eager --host 127.0.0.1 --port 8002
