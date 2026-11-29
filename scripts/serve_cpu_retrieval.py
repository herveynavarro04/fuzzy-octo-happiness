"""Local CPU models for the retrieval benchmark. Binds to container loopback."""
from contextlib import asynccontextmanager
import os

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(int(os.getenv("CPU_RETRIEVAL_THREADS", "4")))
    app.state.embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    app.state.embed_model = AutoModel.from_pretrained(EMBED_MODEL, use_safetensors=True).eval()
    if os.getenv("CPU_RETRIEVAL_RERANK", "true") == "true":
        app.state.rerank_tokenizer = AutoTokenizer.from_pretrained(RERANK_MODEL)
        app.state.rerank_model = AutoModelForSequenceClassification.from_pretrained(
            RERANK_MODEL, use_safetensors=True,
        ).eval()
    yield


app = FastAPI(lifespan=lifespan)


class EmbeddingRequest(BaseModel):
    input: list[str]


class ScoreRequest(BaseModel):
    text_1: str
    text_2: list[str]


@app.get("/healthz")
def health():
    return {"ok": True}


@app.post("/v1/embeddings")
@torch.inference_mode()
def embeddings(request: EmbeddingRequest):
    vectors = []
    for start in range(0, len(request.input), 4):
        batch = app.state.embed_tokenizer(
            request.input[start:start + 4],
            padding=True, truncation=True, max_length=512, return_tensors="pt",
        )
        tokens = app.state.embed_model(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        vectors.extend(torch.nn.functional.normalize(pooled, dim=1).tolist())
    return {"data": [{"index": i, "embedding": vector} for i, vector in enumerate(vectors)]}


@app.post("/v1/score")
@torch.inference_mode()
def score(request: ScoreRequest):
    scores = []
    for start in range(0, len(request.text_2), 4):
        passages = request.text_2[start:start + 4]
        batch = app.state.rerank_tokenizer(
            [request.text_1] * len(passages), passages,
            padding=True, truncation=True, max_length=512, return_tensors="pt",
        )
        scores.extend(app.state.rerank_model(**batch).logits.flatten().tolist())
    return {"data": [{"index": i, "score": value} for i, value in enumerate(scores)]}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("CPU_RETRIEVAL_PORT", "8001")), access_log=False)
