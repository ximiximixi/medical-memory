"""Mem0 orchestration configured to persist in the Agent Neo4j graph."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .settings import Settings


class Mem0GraphMemory:
    """Expose Mem0's memory lifecycle over the existing Neo4j graph schema."""

    def __init__(self, settings: Settings) -> None:
        mem0_dir = Path(settings.project_root) / "cache" / "mem0"
        mem0_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MEM0_DIR", str(mem0_dir))
        os.environ.setdefault("MEM0_TELEMETRY", "false")
        os.environ.setdefault("MEM0_DISABLE_NLP", "true")

        from mem0 import Memory
        from mem0.configs.base import MemoryConfig

        history_path = mem0_dir / "history.db"
        config = MemoryConfig(
            vector_store={
                "provider": "neo4j_graph",
                "config": {
                    "collection_name": settings.mem0_collection,
                    "embedding_model_dims": settings.embedding_dimensions,
                    "uri": settings.neo4j_uri,
                    "user": settings.neo4j_user,
                    "password": settings.neo4j_password,
                    "database": settings.neo4j_database,
                    "namespace": settings.agent_namespace,
                    "dataset": settings.dataset,
                },
            },
            embedder={
                "provider": "ollama_http",
                "config": {
                    "model": settings.embedding_model,
                    "embedding_dims": settings.embedding_dimensions,
                    "ollama_base_url": settings.ollama_url,
                },
            },
            # The Agent uses infer=False for medical safety, but Mem0 still
            # initializes an LLM provider. Keeping it local prevents a hidden
            # external request if infer is accidentally enabled later.
            llm={
                "provider": "ollama",
                "config": {
                    "model": settings.mem0_llm_model,
                    "ollama_base_url": settings.ollama_url,
                },
            },
            history_db_path=str(history_path),
            version="v1.1",
        )
        self.settings = settings
        self.memory = Memory(config)

    def search(self, query: str, conversation_id: str) -> list[dict[str, Any]]:
        """Search cross-conversation memories through Mem0's standard API."""
        response = self.memory.search(
            query,
            top_k=self.settings.memory_top_k,
            threshold=self.settings.mem0_search_threshold,
            filters={
                "user_id": self.settings.agent_user_id,
                "agent_id": self.settings.agent_namespace,
                "conversation_id": {"ne": conversation_id},
            },
        )
        hits = []
        for item in response.get("results", []):
            metadata = item.get("metadata") or {}
            hits.append({
                "key": str(item["id"]),
                "text": str(item.get("memory", "")),
                "conversation_id": str(metadata.get("conversation_id", "")),
                "conversation_title": str(
                    metadata.get("conversation_title", "已删除对话")
                ),
                "score": item.get("score"),
                "created_at": item.get("created_at"),
            })
        return hits

    def add_exchange(
        self,
        conversation_id: str,
        conversation_title: str,
        question: str,
        answer: str,
        knowledge_status: str,
        answer_mode: str,
    ) -> str:
        """Add one traceable exchange without LLM fact inference."""
        memory_text = f"问题：{question}\n回答：{answer}"
        response = self.memory.add(
            [{"role": "assistant", "content": memory_text}],
            user_id=self.settings.agent_user_id,
            agent_id=self.settings.agent_namespace,
            metadata={
                "kind": "exchange",
                "conversation_id": conversation_id,
                "conversation_title": conversation_title,
                "knowledge_status": knowledge_status,
                "answer_mode": answer_mode,
                "dataset": self.settings.dataset,
            },
            infer=False,
        )
        results = response.get("results", [])
        if len(results) != 1 or not results[0].get("id"):
            raise RuntimeError("Mem0 did not persist the exchange memory")
        return str(results[0]["id"])

    def delete(self, memory_id: str) -> None:
        """Delete one memory through Mem0 so history stays consistent."""
        self.memory.delete(memory_id)

    def reset(self) -> None:
        """Reset Mem0 vector/entity collections and its local history."""
        self.memory.reset()

    def close(self) -> None:
        """Close Mem0 history and Neo4j resources."""
        vector_store = getattr(self.memory, "vector_store", None)
        entity_store = getattr(self.memory, "_entity_store", None)
        self.memory.close()
        if vector_store is not None and hasattr(vector_store, "close"):
            vector_store.close()
        if entity_store is not None and hasattr(entity_store, "close"):
            entity_store.close()
