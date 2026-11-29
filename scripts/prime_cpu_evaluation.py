"""Populate the retrieval cache with vLLM before starting Ollama on low-RAM PCs."""
import json
from pathlib import Path

import httpx

from retrieval.clients import EmbeddingsClient
from retrieval.retrieve import retrieve
from retrieval.settings import get_settings


def main() -> None:
    settings = get_settings()
    if settings.fake_models:
        raise RuntimeError("Source cpu_env.sh before running the benchmark.")
    version = httpx.get(settings.embed_url.removesuffix("/v1") + "/version", timeout=15)
    version.raise_for_status()
    version = version.json()["version"]
    vector, = EmbeddingsClient().embed(["¿Cuál es el tema del artículo?"], mode="query")
    if len(vector) != settings.embed_dim:
        raise RuntimeError("Unexpected vLLM embedding dimension.")
    questions = [
        json.loads(line)["question"]
        for line in Path("/app/data/eval_questions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    results = []
    for i, question in enumerate(questions, 1):
        results.append({
            "question": question,
            "citations": [chunk.model_dump(exclude={"text"}) for chunk in retrieve(question)],
        })
        print(f"Retrieved {i}/{len(questions)}", flush=True)
    evidence = {
        "server": "vLLM", "version": version, "device": "cpu",
        "model": settings.embed_model, "dimensions": len(vector),
        "index": settings.opensearch_index, "questions": results,
    }
    Path("/app/data/vllm_cpu_evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
