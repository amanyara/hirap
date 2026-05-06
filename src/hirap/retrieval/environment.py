"""
Retrieval Environment for HiRAP.

Provides:
- Dense retrieval via BGE-large-en-v1.5
- Web search via Bing/Serper API
- Unified interface for the RL environment
"""

import os
import json
import time
import requests
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel


class DenseRetriever:
    """BGE-large-en-v1.5 based dense retriever with FAISS index."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-en-v1.5",
        index_path: Optional[str] = None,
        corpus_path: Optional[str] = None,
        device: str = "cuda",
        batch_size: int = 64,
    ):
        self.device = device
        self.batch_size = batch_size
        self.index_path = index_path
        self.corpus_path = corpus_path

        # Load embedding model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()

        # Load index and corpus
        self._index = None
        self._corpus = None

    @property
    def index(self):
        """Lazy-load FAISS index."""
        if self._index is None and self.index_path:
            import faiss
            self._index = faiss.read_index(self.index_path)
        return self._index

    @property
    def corpus(self) -> List[str]:
        """Lazy-load corpus passages."""
        if self._corpus is None and self.corpus_path:
            self._corpus = []
            with open(self.corpus_path, 'r') as f:
                for line in f:
                    item = json.loads(line)
                    self._corpus.append(item.get("text", item.get("contents", "")))
        return self._corpus

    @torch.no_grad()
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts into dense vectors."""
        all_embeddings = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            inputs = self.tokenizer(
                batch, padding=True, truncation=True,
                max_length=512, return_tensors="pt"
            ).to(self.device)
            outputs = self.model(**inputs)
            # BGE uses CLS pooling
            embeddings = outputs.last_hidden_state[:, 0, :]
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
            all_embeddings.append(embeddings.cpu().numpy())
        return np.concatenate(all_embeddings, axis=0)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, any]]:
        """
        Retrieve top-k passages for a query.

        Returns:
            List of dicts with 'text', 'score', 'id' keys.
        """
        if self.index is None:
            return []

        # Encode query (BGE instruction prefix for retrieval)
        query_with_instruction = f"Represent this sentence for searching relevant passages: {query}"
        query_embedding = self.encode([query_with_instruction])

        # Search
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            text = self.corpus[idx] if self.corpus and idx < len(self.corpus) else ""
            results.append({
                "text": text,
                "score": float(score),
                "id": int(idx),
            })
        return results

    def build_index(self, corpus_path: str, output_path: str, batch_size: int = 256):
        """Build FAISS index from corpus file."""
        import faiss

        # Load corpus
        texts = []
        with open(corpus_path, 'r') as f:
            for line in f:
                item = json.loads(line)
                texts.append(item.get("text", item.get("contents", "")))

        print(f"Building index for {len(texts)} passages...")

        # Encode in batches
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self.encode(batch)
            all_embeddings.append(embeddings)
            if (i // batch_size) % 100 == 0:
                print(f"  Encoded {i + len(batch)}/{len(texts)} passages")

        all_embeddings = np.concatenate(all_embeddings, axis=0)

        # Build FAISS index
        dim = all_embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)  # Inner product (cosine sim since normalized)
        index.add(all_embeddings)

        # Save
        faiss.write_index(index, output_path)
        print(f"Index saved to {output_path} ({index.ntotal} vectors, dim={dim})")


class WebSearcher:
    """Web search interface (Bing API or Serper API)."""

    def __init__(
        self,
        provider: str = "serper",  # "bing" or "serper"
        api_key: Optional[str] = None,
        max_results: int = 5,
        max_snippet_length: int = 256,
    ):
        self.provider = provider
        self.api_key = api_key or os.environ.get(
            "BING_API_KEY" if provider == "bing" else "SERPER_API_KEY", ""
        )
        self.max_results = max_results
        self.max_snippet_length = max_snippet_length

    def search(self, query: str) -> List[Dict[str, str]]:
        """Search the web and return results."""
        if self.provider == "bing":
            return self._search_bing(query)
        elif self.provider == "serper":
            return self._search_serper(query)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    def _search_bing(self, query: str) -> List[Dict[str, str]]:
        """Search using Bing Web Search API."""
        url = "https://api.bing.microsoft.com/v7.0/search"
        headers = {"Ocp-Apim-Subscription-Key": self.api_key}
        params = {"q": query, "count": self.max_results, "textFormat": "Raw"}

        try:
            response = requests.get(url, headers=headers, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("webPages", {}).get("value", [])[:self.max_results]:
                text = item.get("snippet", "")[:self.max_snippet_length]
                results.append({
                    "text": text,
                    "title": item.get("name", ""),
                    "url": item.get("url", ""),
                    "score": 1.0,  # web results don't have similarity scores
                })
            return results
        except Exception as e:
            print(f"[WARN] Bing search failed: {e}")
            return []

    def _search_serper(self, query: str) -> List[Dict[str, str]]:
        """Search using Serper API (Google Search)."""
        url = "https://google.serper.dev/search"
        headers = {"X-API-KEY": self.api_key, "Content-Type": "application/json"}
        payload = {"q": query, "num": self.max_results}

        try:
            response = requests.post(url, json=payload, headers=headers, timeout=10)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("organic", [])[:self.max_results]:
                text = item.get("snippet", "")[:self.max_snippet_length]
                results.append({
                    "text": text,
                    "title": item.get("title", ""),
                    "url": item.get("link", ""),
                    "score": 1.0,
                })
            return results
        except Exception as e:
            print(f"[WARN] Serper search failed: {e}")
            return []


class RetrievalEnvironment:
    """
    Unified retrieval environment for HiRAP RL training.

    Handles both dense retrieval (doc) and web search (web),
    tracks retrieval costs and latency.
    """

    def __init__(
        self,
        dense_retriever: Optional[DenseRetriever] = None,
        web_searcher: Optional[WebSearcher] = None,
        passages_per_call: int = 5,
        max_passage_length: int = 256,
    ):
        self.dense_retriever = dense_retriever
        self.web_searcher = web_searcher
        self.passages_per_call = passages_per_call
        self.max_passage_length = max_passage_length

        # Episode tracking
        self.retrieval_count = 0
        self.total_latency = 0.0
        self.total_tokens = 0

    def reset(self):
        """Reset episode tracking."""
        self.retrieval_count = 0
        self.total_latency = 0.0
        self.total_tokens = 0

    def retrieve(self, query: str, source: str = "doc") -> List[str]:
        """
        Execute a retrieval action.

        Args:
            query: Search query.
            source: "doc" for dense retrieval, "web" for web search.

        Returns:
            List of passage texts.
        """
        start_time = time.time()

        if source == "doc" and self.dense_retriever:
            results = self.dense_retriever.retrieve(query, top_k=self.passages_per_call)
            passages = [r["text"][:self.max_passage_length] for r in results]
        elif source == "web" and self.web_searcher:
            results = self.web_searcher.search(query)
            passages = [r["text"][:self.max_passage_length] for r in results]
        else:
            passages = []

        elapsed = time.time() - start_time

        # Track costs
        self.retrieval_count += 1
        self.total_latency += elapsed
        self.total_tokens += sum(len(p.split()) for p in passages)

        return passages

    def get_costs(self) -> Dict[str, float]:
        """Get current episode costs for constraint computation."""
        return {
            "retrieval_count": self.retrieval_count,
            "latency": self.total_latency,
            "token_consumption": self.total_tokens,
        }
