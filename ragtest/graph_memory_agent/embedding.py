"""Local Ollama embedding client used by Neo4j graph memory."""

from __future__ import annotations

from typing import Any

import httpx


class OllamaEmbedder:
    """Generate bge-m3 embeddings without sending memory to an external API."""

    def __init__(self, base_url: str, model: str, dimensions: int) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimensions = dimensions

    async def embed(self, text: str) -> list[float]:
        """Embed one text using Ollama's current API with a legacy fallback."""
        timeout = httpx.Timeout(120.0, connect=5.0)
        # Ollama is always local; bypass shell HTTP proxies that can turn
        # 127.0.0.1 requests into misleading 502 responses.
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            response = await client.post(
                f"{self.base_url}/api/embed",
                json={
                    "model": self.model,
                    "input": text,
                    "options": {"num_batch": 4096},
                },
            )
            if response.status_code == 404:
                response = await client.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            embeddings = payload.get("embeddings")
            vector = embeddings[0] if embeddings else payload.get("embedding")
            if not isinstance(vector, list):
                raise RuntimeError("Ollama did not return an embedding vector")
            if len(vector) != self.dimensions:
                raise RuntimeError(
                    f"Expected {self.dimensions} embedding dimensions, got {len(vector)}"
                )
            return [float(value) for value in vector]
