"""
retrieve(query, k) = BM25 ∥ kNN fusionados con RRF; rerank opcional; caché Redis.

Contrato:
    retrieve(query: str, k: int = 5) -> list[Chunk]
"""
from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import redis
from opensearchpy import OpenSearch

from contracts import Chunk
from retrieval.clients import EmbeddingsClient, RerankClient
from retrieval.settings import get_settings

log = logging.getLogger("retrieve")

_RRF_K = 60
_POOL = 20  # candidatos por lado antes de fusionar
_CLAIM_MARKERS = ("we observed", "our findings showed", "we found", "our analysis showed",
                  "results show")


def _os() -> OpenSearch:
    return OpenSearch(hosts=[get_settings().opensearch_url], timeout=30)


def _redis() -> redis.Redis:
    return redis.Redis.from_url(get_settings().redis_url, decode_responses=True)


def _bm25(
    cli: OpenSearch, index: str, query: str, size: int, *, timeout: int = 30,
) -> list[dict[str, Any]]:
    body = {
        "size": size,
        "query": {"multi_match": {"query": query, "fields": ["text", "section^2"]}},
    }
    res = cli.search(index=index, body=body, request_timeout=timeout)
    return res["hits"]["hits"]


def _knn(cli: OpenSearch, index: str, vector: list[float], size: int) -> list[dict[str, Any]]:
    body = {"size": size, "query": {"knn": {"vector": {"vector": vector, "k": size}}}}
    res = cli.search(index=index, body=body)
    return res["hits"]["hits"]


def _rrf(*rankings: list[dict[str, Any]], k: int = _RRF_K) -> list[tuple[str, float, dict]]:
    """Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    sources: dict[str, dict] = {}
    for hits in rankings:
        for rank, h in enumerate(hits):
            _id = h["_id"]
            scores[_id] = scores.get(_id, 0.0) + 1.0 / (k + rank + 1)
            sources.setdefault(_id, h["_source"] | {"_id": _id})
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(i, s, sources[i]) for i, s in ordered]


def _hit_to_chunk(hit_id: str, src: dict, score: float) -> Chunk:
    return Chunk(
        id=hit_id,
        text=src.get("text", ""),
        section=src.get("section", ""),
        page=int(src.get("page", 0)),
        kind=src.get("kind", "text"),
        score=float(score),
    )


@lru_cache(maxsize=2)
def _docling_chunks(path: Path, modified_ns: int) -> tuple[Chunk, ...]:
    with path.open(encoding="utf-8") as file:
        return tuple(Chunk.model_validate_json(line) for line in file if line.strip())


def _focus_claims(chunks: list[Chunk]) -> list[Chunk]:
    pattern = "|".join(_CLAIM_MARKERS)
    focused = []
    for chunk in chunks:
        claim = re.search(pattern, chunk.text, re.IGNORECASE)
        if claim and claim.start() < 550 and len(chunk.text) - claim.start() > 250:
            chunk = chunk.model_copy(update={"text": chunk.text[claim.start():]})
        focused.append(chunk)
    return focused


def article_section(headings: set[str]) -> list[Chunk]:
    if not headings:
        return []
    focus_claims = bool({"results", "findings", "conclusion"} & headings)
    corpus = Path("data/chunks.jsonl")
    if corpus.is_file():
        matching = [
            chunk for chunk in _docling_chunks(corpus, corpus.stat().st_mtime_ns)
            if chunk.kind == "text" and len(chunk.text) > 100
            and not chunk.section.startswith("Fig.")
            and not chunk.text.startswith("Keywords")
            and any(heading in chunk.section.casefold() for heading in headings)
        ]
        if matching:
            if focus_claims:
                matching.sort(key=lambda chunk: (
                    "conclusion" in chunk.section.casefold(),
                    sum(marker in chunk.text.casefold() for marker in _CLAIM_MARKERS),
                ), reverse=True)
            unique: dict[str, Chunk] = {}
            for chunk in matching:
                unique.setdefault(chunk.section, chunk)
            relevant = list(unique.values())[:3]
            return _focus_claims(relevant) if focus_claims else relevant
    heading_queries = [
        {"wildcard": {"section": {"value": f"*{heading}*", "case_insensitive": True}}}
        for heading in sorted(headings)
    ]
    query: dict[str, Any] = {
        "filter": [
            {"term": {"kind": "text"}},
            {"bool": {"should": heading_queries, "minimum_should_match": 1}},
        ],
        "must_not": [
            {"match_phrase_prefix": {"text": "Keywords"}},
            {"prefix": {"section": "Fig."}},
        ],
    }
    if focus_claims:
        query["should"] = [
            {"match_phrase": {"text": marker}}
            for marker in _CLAIM_MARKERS
        ]
        if {"results", "findings"} & headings:
            query["should"].append({"wildcard": {"section": {
                "value": "*conclusion*", "case_insensitive": True, "boost": 3,
            }}})
    result = _os().search(index=get_settings().opensearch_index, body={
        "size": 3,
        "_source": ["text", "section", "page", "kind"],
        "collapse": {"field": "section"},
        "query": {"bool": query},
        "sort": ["_score", {"page": "asc"}],
    }, request_timeout=5)
    chunks = [_hit_to_chunk(hit["_id"], hit["_source"], 0) for hit in result["hits"]["hits"]]
    return _focus_claims(chunks) if focus_claims else chunks


def first_page_chunks() -> list[Chunk]:
    result = _os().search(index=get_settings().opensearch_index, body={
        "size": 30, "query": {"term": {"page": 1}},
    }, request_timeout=5)
    return [_hit_to_chunk(hit["_id"], hit["_source"], 0) for hit in result["hits"]["hits"]]


def retrieve_lexical(query: str, k: int) -> list[Chunk]:
    hits = _bm25(_os(), get_settings().opensearch_index, query, k, timeout=4)
    return [_hit_to_chunk(hit["_id"], hit["_source"], hit["_score"]) for hit in hits]


def retrieval_cache_key(query: str, k: int, lexical_query: str | None = None) -> str:
    s = get_settings()

    config = json.dumps([
        s.fake_models, s.embed_model, s.embed_url, s.embed_max_tokens, s.opensearch_index,
        s.use_reranker, s.rerank_model, s.rerank_url,
    ], separators=(",", ":"))
    if lexical_query is not None:
        return f"retrieve:expanded:{config}:{k}:{json.dumps([query, lexical_query])}"
    return f"retrieve:{config}:{k}:{query}"


def retrieve(query: str, k: int = 5, *, lexical_query: str | None = None) -> list[Chunk]:
    s = get_settings()
    cache_key = retrieval_cache_key(query, k, lexical_query)
    r = _redis()
    try:
        cached = r.get(cache_key)
        if cached:
            data = json.loads(cached)
            return [Chunk.model_validate(c) for c in data]
    except Exception as e:  # cache nunca bloquea
        log.warning("redis get failed: %s", e)

    emb = EmbeddingsClient(s)
    qvec = emb.embed([query], mode="query")[0]

    cli = _os()
    bm25_hits = _bm25(cli, s.opensearch_index, lexical_query or query, _POOL)
    knn_hits  = _knn(cli, s.opensearch_index, qvec, _POOL)

    fused = _rrf(bm25_hits, knn_hits)
    pool = fused[: max(k * 4, 10)]

    if s.use_reranker and pool:
        texts = [src["text"] for _, _, src in pool]
        scores = RerankClient(s).score(query, texts)
        pool = sorted(
            [(i, sc, src) for (i, _, src), sc in zip(pool, scores)],
            key=lambda t: t[1],
            reverse=True,
        )

    chunks = [_hit_to_chunk(i, src, sc) for (i, sc, src) in pool[:k]]

    try:
        r.setex(cache_key, 3600, json.dumps([c.model_dump() for c in chunks]))
    except Exception as e:
        log.warning("redis set failed: %s", e)

    return chunks
