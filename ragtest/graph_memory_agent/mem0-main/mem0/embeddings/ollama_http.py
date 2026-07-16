"""Direct HTTP Ollama embedder for local, proxy-free Mem0 deployments."""

from __future__ import annotations

from typing import Literal, Optional

import httpx

from mem0.configs.embeddings.base import BaseEmbedderConfig
from mem0.embeddings.base import EmbeddingBase


class OllamaHttpEmbedding(EmbeddingBase):
    """Call Ollama without environment proxies and with a larger physical batch."""

    def __init__(self, config: Optional[BaseEmbedderConfig] = None):
        super().__init__(config)
        self.config.model = self.config.model or "bge-m3"
        self.config.embedding_dims = self.config.embedding_dims or 1024
        self.base_url = (self.config.ollama_base_url or "http://127.0.0.1:11434").rstrip("/")

    def embed(
        self,
        text,
        memory_action: Optional[Literal["add", "search", "update"]] = None,
    ):
        """Embed one string through Ollama's current API with legacy fallback."""
        return self._request([text])[0]

    def embed_batch(self, texts, memory_action="add"):
        """Embed multiple strings in one local Ollama request."""
        if not texts:
            return []
        return self._request(list(texts))

    def _request(self, texts: list[str]) -> list[list[float]]:
        timeout = httpx.Timeout(120.0, connect=5.0)
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            response = client.post(
                f"{self.base_url}/api/embed",
                json={
                    "model": self.config.model,
                    "input": texts if len(texts) > 1 else texts[0],
                    "options": {"num_batch": 4096},
                },
            )
            if response.status_code == 404:
                if len(texts) > 1:
                    return [self._request_legacy(client, text) for text in texts]
                return [self._request_legacy(client, texts[0])]
            response.raise_for_status()
            payload = response.json()
        embeddings = payload.get("embeddings") or []
        if not embeddings and payload.get("embedding"):
            embeddings = [payload["embedding"]]
        return self._validate(embeddings, len(texts))

    def _request_legacy(self, client: httpx.Client, text: str) -> list[float]:
        response = client.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.config.model, "prompt": text},
        )
        response.raise_for_status()
        payload = response.json()
        embeddings = self._validate([payload.get("embedding")], 1)
        return embeddings[0]

    def _validate(self, embeddings, expected_count: int) -> list[list[float]]:
        if not isinstance(embeddings, list) or len(embeddings) != expected_count:
            raise RuntimeError(
                f"Ollama returned {len(embeddings) if isinstance(embeddings, list) else 0} "
                f"embeddings for {expected_count} inputs"
            )
        clean = []
        for vector in embeddings:
            if not isinstance(vector, list) or len(vector) != self.config.embedding_dims:
                actual = len(vector) if isinstance(vector, list) else None
                raise RuntimeError(
                    f"Expected {self.config.embedding_dims} embedding dimensions, got {actual}"
                )
            clean.append([float(value) for value in vector])
        return clean
