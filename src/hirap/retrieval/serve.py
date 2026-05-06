"""
BGE Retrieval Server.

Serves BGE-large-en-v1.5 dense retrieval as a FastAPI service.
Used during RL training for real-time retrieval.
"""

import argparse
import json
import os
from typing import List, Optional

import numpy as np
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModel

app = FastAPI(title="HiRAP Retrieval Server")

# Global state
retriever = None


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 5
    source: str = "doc"  # "doc" or "web"


class RetrieveResponse(BaseModel):
    passages: List[str]
    scores: List[float]


class BGEServer:
    """BGE retrieval server with FAISS index."""

    def __init__(self, model_path: str, index_path: str, corpus_path: str, device: str = "cuda"):
        import faiss

        self.device = device
        print(f"[INFO] Loading BGE model from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(device).eval()

        print(f"[INFO] Loading FAISS index from {index_path}...")
        self.index = faiss.read_index(index_path)
        print(f"[INFO] Index loaded: {self.index.ntotal} vectors")

        print(f"[INFO] Loading corpus from {corpus_path}...")
        self.corpus = []
        with open(corpus_path, 'r') as f:
            for line in f:
                item = json.loads(line)
                self.corpus.append(item.get("text", item.get("contents", "")))
        print(f"[INFO] Corpus loaded: {len(self.corpus)} passages")

    @torch.no_grad()
    def encode(self, text: str) -> np.ndarray:
        """Encode a single query."""
        query_with_instruction = f"Represent this sentence for searching relevant passages: {text}"
        inputs = self.tokenizer(
            [query_with_instruction], padding=True, truncation=True,
            max_length=512, return_tensors="pt"
        ).to(self.device)
        outputs = self.model(**inputs)
        embeddings = outputs.last_hidden_state[:, 0, :]
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
        return embeddings.cpu().numpy()

    def retrieve(self, query: str, top_k: int = 5) -> tuple:
        """Retrieve top-k passages."""
        query_embedding = self.encode(query)
        scores, indices = self.index.search(query_embedding, top_k)

        passages = []
        valid_scores = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.corpus):
                passages.append(self.corpus[idx][:256])  # truncate to 256 tokens
                valid_scores.append(float(score))

        return passages, valid_scores


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(request: RetrieveRequest):
    """Retrieve passages for a query."""
    if retriever is None:
        return RetrieveResponse(passages=[], scores=[])

    passages, scores = retriever.retrieve(request.query, request.top_k)
    return RetrieveResponse(passages=passages, scores=scores)


@app.get("/health")
async def health():
    """Health check."""
    return {"status": "ok", "index_size": retriever.index.ntotal if retriever else 0}


def main():
    global retriever

    parser = argparse.ArgumentParser(description="BGE Retrieval Server")
    parser.add_argument("--model_path", type=str, default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--index_path", type=str, required=True)
    parser.add_argument("--corpus_path", type=str, required=True)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    retriever = BGEServer(
        model_path=args.model_path,
        index_path=args.index_path,
        corpus_path=args.corpus_path,
        device=args.device,
    )

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
