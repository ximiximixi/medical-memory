"""HTTP and service data models."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class AnswerMode(StrEnum):
    """Explicit trust boundary for one Agent answer."""

    StrictKnowledge = "strict_knowledge"
    MemoryAugmented = "memory_augmented"


class ConversationCreate(BaseModel):
    """Create a new conversation owned by the same Agent user."""

    title: str | None = Field(default=None, max_length=80)


class ChatRequest(BaseModel):
    """A user message in one conversation."""

    conversation_id: str
    message: str = Field(min_length=1, max_length=8000)
    mode: AnswerMode = AnswerMode.MemoryAugmented


class MemoryResetRequest(BaseModel):
    """Require an explicit confirmation for destructive memory reset."""

    confirm: bool = False


class EvidenceItem(BaseModel):
    """A compact, frontend-friendly retrieved evidence row."""

    key: str
    kind: str
    title: str
    snippet: str
    source_id: str | None = None
    entity_title: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class MemoryHit(BaseModel):
    """A semantically related memory from any conversation."""

    key: str
    text: str
    conversation_id: str
    conversation_title: str
    score: float | None = None
    created_at: str | None = None


class ChatResponse(BaseModel):
    """Complete answer plus transparent retrieval metadata."""

    answer: str
    answer_mode: AnswerMode
    conversation_id: str
    assistant_turn_id: str
    knowledge_status: str
    evidence: list[EvidenceItem]
    memory_hits: list[MemoryHit]
    unresolved_question_id: str | None = None
    elapsed_seconds: float
