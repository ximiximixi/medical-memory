"""Orchestration for shared graph memory plus GraphRAG answering."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .embedding import OllamaEmbedder
from .graphrag_retriever import GraphRAGRetriever
from .memory_repository import MemoryRepository
from .models import ChatResponse, MemoryHit
from .settings import Settings


class GraphMemoryAgent:
    """One Agent identity serving many conversations with shared memory."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.memory = MemoryRepository(settings)
        self.embedder = OllamaEmbedder(
            settings.ollama_url,
            settings.embedding_model,
            settings.embedding_dimensions,
        )
        self.retriever = GraphRAGRetriever(settings)

    async def initialize(self) -> None:
        """Prepare Neo4j schema and load the existing GraphRAG index."""
        await asyncio.to_thread(self.memory.initialize)
        await self.retriever.initialize()

    async def close(self) -> None:
        """Release backend resources."""
        await asyncio.to_thread(self.memory.close)

    async def chat(self, conversation_id: str, message: str) -> ChatResponse:
        """Recall, answer, persist, and return traceable context."""
        started = time.perf_counter()
        exists = await asyncio.to_thread(
            self.memory.conversation_exists,
            conversation_id,
        )
        if not exists:
            raise KeyError("Conversation not found")

        embedding = await self.embedder.embed(message)
        recent_task = asyncio.to_thread(
            self.memory.get_recent_turns,
            conversation_id,
            self.settings.recent_turns,
        )
        shared_task = asyncio.to_thread(
            self.memory.retrieve_shared_memories,
            embedding,
            conversation_id,
            self.settings.memory_top_k,
        )
        recent_turns, memory_hits_raw = await asyncio.gather(recent_task, shared_task)
        answer, evidence, knowledge_status = await self.retriever.ask(
            message,
            recent_turns,
            memory_hits_raw,
        )
        if not answer.strip():
            raise RuntimeError("GraphRAG returned an empty answer")
        stored = await asyncio.to_thread(
            self.memory.store_exchange,
            conversation_id,
            message,
            answer,
            embedding,
            evidence,
            knowledge_status,
        )
        memory_hits = [MemoryHit(**hit) for hit in memory_hits_raw]
        return ChatResponse(
            answer=answer,
            conversation_id=conversation_id,
            assistant_turn_id=str(stored["assistant_turn_id"]),
            knowledge_status=knowledge_status,
            evidence=evidence,
            memory_hits=memory_hits,
            unresolved_question_id=(
                str(stored["unresolved_question_id"])
                if stored["unresolved_question_id"]
                else None
            ),
            elapsed_seconds=round(time.perf_counter() - started, 3),
        )

    async def health(self) -> dict[str, Any]:
        """Report dependencies without exposing secrets."""
        neo4j = await asyncio.to_thread(self.memory.health)
        return {
            "status": "ok",
            "neo4j": neo4j,
            "graphrag_tables": {
                key: 0 if value is None else len(value)
                for key, value in self.retriever.tables.items()
            },
            "shared_agent_user": self.settings.agent_user_id,
        }
