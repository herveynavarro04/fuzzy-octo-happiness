"""Populate the retrieval cache with vLLM before starting Ollama on low-RAM PCs."""
import json
import sys
from pathlib import Path

import httpx
import redis
from opensearchpy import OpenSearch

from retrieval.clients import EmbeddingsClient
from retrieval.retrieve import retrieval_cache_key, retrieve
from retrieval.settings import get_settings

EVIDENCE_PATH = Path("/app/data/vllm_cpu_evidence.json")


def restore() -> None:
    settings = get_settings()
    evidence = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    if settings.fake_models or (
        evidence["model"], evidence["dimensions"], evidence["index"]
    ) != (settings.embed_model, settings.embed_dim, settings.opensearch_index):
        raise RuntimeError("The evidence does not match this retrieval configuration.")
    with OpenSearch(hosts=[settings.opensearch_url], timeout=30) as index:
        questions = evidence["questions"]
        ids = {c["id"] for question in questions for c in question["citations"]}
        docs = index.mget(index=settings.opensearch_index, body={
            "docs": [{"_id": id_, "_source": ["text"]} for id_ in sorted(ids)],
        })["docs"]
        passages = {d["_id"]: d["_source"]["text"] for d in docs if d["found"]}
    if set(passages) != ids:
        raise RuntimeError("The index has changed. Run vLLM retrieval again.")
    with redis.Redis.from_url(settings.redis_url) as cache, cache.pipeline() as pipe:
        for question in questions:
            chunks = [c | {"text": passages[c["id"]]} for c in question["citations"]]
            pipe.setex(retrieval_cache_key(question["question"], 5), 3600, json.dumps(chunks))
        pipe.execute()
    print(f"Restored {len(questions)} vLLM retrieval results.")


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
    EVIDENCE_PATH.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--restore"]:
        restore()
    else:
        main()
