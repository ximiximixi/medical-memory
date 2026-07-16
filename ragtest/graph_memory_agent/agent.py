"""Orchestration for shared graph memory plus GraphRAG answering."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .graphrag_retriever import GraphRAGRetriever
from .mem0_memory import Mem0GraphMemory
from .memory_repository import MemoryRepository
from .models import AnswerMode, ChatResponse, MemoryHit
from .settings import Settings


class GraphMemoryAgent:
    """One Agent identity serving many conversations with shared memory."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.memory = MemoryRepository(settings)
        self.mem0 = Mem0GraphMemory(settings)
        self.retriever = GraphRAGRetriever(settings)

    async def initialize(self) -> None:
        """Prepare Neo4j schema and load the existing GraphRAG index."""
        await asyncio.to_thread(self.memory.initialize)
        await self.retriever.initialize()

    async def close(self) -> None:
        """Release backend resources."""
        await asyncio.gather(
            asyncio.to_thread(self.mem0.close),
            asyncio.to_thread(self.memory.close),
        )

    async def chat(
        self,
        conversation_id: str,
        message: str,
        mode: AnswerMode = AnswerMode.MemoryAugmented,
    ) -> ChatResponse:
        """Recall, answer, persist, and return traceable context."""
        started = time.perf_counter()
        exists = await asyncio.to_thread(
            self.memory.conversation_exists,
            conversation_id,
        )
        if not exists:
            raise KeyError("Conversation not found")

        recent_turns = []
        memory_hits_raw = []
        if mode == AnswerMode.MemoryAugmented:
            recent_task = asyncio.to_thread(
                self.memory.get_recent_turns,
                conversation_id,
                self.settings.recent_turns,
            )
            shared_task = asyncio.to_thread(
                self.mem0.search,
                message,
                conversation_id,
            )
            recent_turns, memory_hits_raw = await asyncio.gather(
                recent_task,
                shared_task,
            )
        answer, evidence, knowledge_status = await self.retriever.ask(
            message,
            recent_turns,
            memory_hits_raw,
            mode,
        )
        if not answer.strip():
            raise RuntimeError("GraphRAG returned an empty answer")
        conversation_title = await asyncio.to_thread(
            self.memory.get_conversation_title,
            conversation_id,
        )
        if conversation_title == "新对话":
            conversation_title = message.strip()[:28] or conversation_title
        memory_id = await asyncio.to_thread(
            self.mem0.add_exchange,
            conversation_id,
            conversation_title,
            message,
            answer,
            knowledge_status,
            mode.value,
        )
        try:
            stored = await asyncio.to_thread(
                self.memory.store_exchange,
                conversation_id,
                message,
                answer,
                memory_id,
                evidence,
                knowledge_status,
                mode.value,
            )
        except Exception:
            await asyncio.to_thread(self.mem0.delete, memory_id)
            raise
        memory_hits = [MemoryHit(**hit) for hit in memory_hits_raw]
        return ChatResponse(
            answer=answer,
            answer_mode=mode,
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

    async def delete_conversation(self, conversation_id: str) -> bool:
        """Delete Mem0 records and their owning conversation graph."""
        memory_ids = await asyncio.to_thread(
            self.memory.get_conversation_memory_ids,
            conversation_id,
        )
        for memory_id in memory_ids:
            await asyncio.to_thread(self.mem0.delete, memory_id)
        return await asyncio.to_thread(
            self.memory.delete_conversation,
            conversation_id,
        )

    async def reset_memory(self) -> int:
        """Reset Mem0 lifecycle state and every Agent-owned graph node."""
        await asyncio.to_thread(self.mem0.reset)
        return await asyncio.to_thread(self.memory.reset_memory)

    async def health(self) -> dict[str, Any]:
        """Report dependencies without exposing secrets."""
        neo4j, mem0_collection = await asyncio.gather(
            asyncio.to_thread(self.memory.health),
            asyncio.to_thread(self.mem0.memory.vector_store.col_info),
        )
        return {
            "status": "ok",
            "neo4j": neo4j,
            "graphrag_tables": {
                key: 0 if value is None else len(value)
                for key, value in self.retriever.tables.items()
            },
            "shared_agent_user": self.settings.agent_user_id,
            "memory_framework": "mem0",
            "memory_store": "neo4j_graph",
            "mem0_collection": mem0_collection,
        }
