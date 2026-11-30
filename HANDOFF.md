# Traspaso para Miguel

La demo del 25 de noviembre y sus resultados están documentados en el README.
Esta guía reproduce la prueba local y la evaluación con modelos reales.

## 1. Smoke test local

Desde la raíz del repo, crea `.env` con la plantilla si todavía no existe y
conserva `FAKE_MODELS=true`. Con Docker y Make disponibles, ejecuta `make smoke`.
Para levantar también React usa `make up`. El smoke reconstruye el índice con
embeddings simulados, así que ejecútalo en una instalación de prueba o antes
de indexar con modelos reales.

## 2. Servir los modelos

Los perfiles vLLM de este Compose requieren un host Docker con GPU NVIDIA y
CUDA disponibles para los contenedores. Para la Mac, el README documenta
los servidores alternativos usados en la demo.

```bash
# Opcional si se necesita autenticación en Hugging Face.
# export HF_TOKEN=...
docker compose -f infra/docker-compose.yml --env-file .env run --rm --no-deps --entrypoint python vllm-embed /app/scripts/download_models.py embed rerank vlm

# Ollama nativo en el host, accesible desde los contenedores.
ollama pull nemotron-3-nano:4b
ollama run nemotron-3-nano:4b "hola"
```

NVIDIA valida vLLM 0.25.0 para los embeddings y pide vLLM ≥ 0.14
con plantilla de puntuación para el reranker. El cliente usa
`/v1/embeddings` y `/v1/score`.

- [Model card de embeddings](https://huggingface.co/nvidia/Nemotron-3-Embed-1B-BF16)
- [Model card del reranker](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2)

## 3. Ingesta real en orden

En Bash, define el comando abreviado. Cambia `FAKE_MODELS=false` en `.env`
antes de crear el API para que la etapa de figuras use el VLM real.

```bash
dc() { docker compose -f infra/docker-compose.yml --env-file .env "$@"; }
dc up -d --build --wait api frontend
dc exec -T api python -m retrieval.ingest chunks
dc --profile ingest up -d vllm-vlm
# Antes de seguir, /v1/models en localhost:8003 debe responder.
dc exec -T api python -m retrieval.ingest figures
dc --profile ingest stop vllm-vlm
dc --profile models up -d vllm-embed vllm-rerank
# Antes de seguir, /v1/models en localhost:8001 y localhost:8002 deben responder.
dc exec -T api python -m retrieval.ingest embeddings
dc exec -T api python -m retrieval.ingest load
```

Si cambias `.env` después de crear el API, aplica la configuración con
`dc up -d --wait --force-recreate api`.

## 4. Evaluación

El archivo versionado `data/eval_questions.jsonl` tiene 28 preguntas.
Con `USE_RERANKER=true`, la evaluación de recuperación imprime BM25, kNN,
RRF y RRF con reranking en una sola tabla. Para medir el efecto sobre la
respuesta final, ejecuta el eval end-to-end en ambas configuraciones.

```bash
dc exec -T api python /app/scripts/eval_retrieval.py -k 5
dc exec -T api python /app/scripts/eval_answers.py --base http://api:8000 --out data/eval_results_with_rerank.csv
dc cp api:/app/data/eval_results_with_rerank.csv data/eval_results_with_rerank.csv

# Cambia USE_RERANKER=false en .env y recrea el API.
dc up -d --wait --force-recreate api
dc exec -T api python /app/scripts/eval_answers.py --base http://api:8000 --out data/eval_results_no_rerank.csv
dc cp api:/app/data/eval_results_no_rerank.csv data/eval_results_no_rerank.csv
```

Registra Hit@5, MRR@5, citas correctas y rechazos. Para medir la caché, deja
pasar una ventana de 60 segundos tras el eval y ejecuta
`dc exec -T api python /app/scripts/bench_cache.py --n 10 --base http://api:8000`.

Si solo tienes CPU, `bash scripts/eval_cpu_retrieval.sh` ejecuta la comparación
de recuperación con E5 y MiniLM. Antes de correrlo, construye el API con Docling
e ingiere el PDF. El script guarda los pesos en el volumen de datos y crea
`paper_chunks_cpu`, separado del índice usado por el chat local.

## 5. Evidencia de demo

- Capturas Q1, admin y ngrok ya versionadas en `docs/`.
- La evidencia de la figura 4 en CPU está en `docs/figure4_cpu.json` y
  `docs/figure4_cpu.png`. El resultado se puede reproducir con
  `scripts/describe_cpu_figure.py` en el API después de la ingesta.
- En la Mac, usa `system_profiler SPHardwareDataType` para identificar el chip
  y `docker stats --no-stream` para medir los contenedores durante la demo.
- Para publicar la demo, configura un `ADMIN_TOKEN` fuerte, un authtoken vigente
  y recrea el API. Con el stack ya sano, ejecuta
  `dc --profile tunnel up -d --no-deps ngrok` y verifica el
  enlace en `http://localhost:4040`. Para cerrar, usa
  `dc --profile tunnel stop ngrok`.

