"""GraphRAG local-search adapter with evidence serialization."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import graphrag.api as graphrag_api
import pandas as pd
from graphrag.config.load_config import load_config
from graphrag.data_model.data_reader import DataReader
from graphrag_storage import create_storage
from graphrag_storage.tables.table_provider_factory import create_table_provider

from .models import AnswerMode, EvidenceItem
from .settings import Settings


class GraphRAGRetriever:
    """Load the existing index once and run serialized local searches."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.config = load_config(root_dir=settings.project_root)
        self.tables: dict[str, pd.DataFrame | None] = {}
        self._query_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Load immutable index tables into memory."""
        storage = create_storage(self.config.output_storage)
        provider = create_table_provider(self.config.table_provider, storage=storage)
        reader = DataReader(provider)
        for name in (
            "communities",
            "community_reports",
            "text_units",
            "relationships",
            "entities",
        ):
            self.tables[name] = await getattr(reader, name)()
        self.tables["covariates"] = (
            await reader.covariates() if await provider.has("covariates") else None
        )

    async def ask(
        self,
        question: str,
        recent_turns: list[dict[str, Any]],
        memory_hits: list[dict[str, Any]],
        mode: AnswerMode = AnswerMode.MemoryAugmented,
    ) -> tuple[str, list[EvidenceItem], str]:
        """Retrieve and answer with one GraphRAG completion call."""
        query = (
            question.strip()
            if mode == AnswerMode.StrictKnowledge
            else self._build_query(question, recent_turns, memory_hits)
        )
        query_config = self.config.model_copy(deep=True)
        prompt_name = (
            "strict_knowledge_search.txt"
            if mode == AnswerMode.StrictKnowledge
            else "memory_augmented_search.txt"
        )
        query_config.local_search.prompt = str(
            Path(__file__).resolve().parent / "prompts" / prompt_name
        )
        async with self._query_lock:
            answer, context_data = await graphrag_api.local_search(
                config=query_config,
                entities=self.tables["entities"],
                communities=self.tables["communities"],
                community_reports=self.tables["community_reports"],
                text_units=self.tables["text_units"],
                relationships=self.tables["relationships"],
                covariates=self.tables["covariates"],
                community_level=self.settings.community_level,
                response_type=(
                    "简洁、严格、有直接证据引用的中文回答"
                    if mode == AnswerMode.StrictKnowledge
                    else "简洁、清楚区分记忆依据与知识证据的中文回答"
                ),
                query=query,
                verbose=False,
            )
        evidence = serialize_evidence(context_data)
        status = classify_knowledge_status(evidence)
        return str(answer), evidence, status

    @staticmethod
    def _build_query(
        question: str,
        recent_turns: list[dict[str, Any]],
        memory_hits: list[dict[str, Any]],
    ) -> str:
        """Add bounded memory while distinguishing it from trusted evidence."""
        sections = [f"【当前问题】\n{question.strip()}"]
        if recent_turns:
            lines = [
                f"- {'用户原话' if turn['role'] == 'user' else '历史助手回答'}：{turn['content'][:600]}"
                for turn in recent_turns[-8:]
            ]
            sections.append("【当前会话记忆】\n" + "\n".join(lines))
        if memory_hits:
            lines = [
                f"- 来自对话《{hit['conversation_title']}》：\n{hit['text'][:1000]}"
                for hit in memory_hits[:6]
            ]
            sections.append("【跨对话长期记忆】\n" + "\n".join(lines))
        sections.append(
            "【回答要求】\n请只回答当前问题。个人信息和对话历史可依据用户原话与记忆；"
            "医疗事实必须依据 GraphRAG 数据。"
        )
        return "\n\n".join(sections)


def clean_value(value: Any, max_chars: int = 1200) -> Any:
    """Convert pandas values into JSON-safe primitives."""
    if value is None:
        return None
    try:
        missing = pd.isna(value)
        if isinstance(missing, bool) and missing:
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple, set)):
        value = [clean_value(item, max_chars) for item in value]
    elif isinstance(value, dict):
        value = {str(key): clean_value(item, max_chars) for key, item in value.items()}
    elif not isinstance(value, (str, int, float, bool)):
        value = str(value)
    if isinstance(value, str) and len(value) > max_chars:
        return value[:max_chars].rstrip() + "…"
    return value


def serialize_evidence(
    context_data: Any, per_kind_limit: int = 5
) -> list[EvidenceItem]:
    """Keep only rows that GraphRAG actually placed in the completion context."""
    if not isinstance(context_data, dict):
        return []
    items: list[EvidenceItem] = []
    for raw_kind, value in context_data.items():
        kind = str(raw_kind).lower()
        if not isinstance(value, pd.DataFrame):
            continue
        frame = value.copy()
        if "in_context" in frame.columns:
            frame = frame[frame["in_context"].fillna(False).astype(bool)]
        for row_index, (_, row) in enumerate(frame.head(per_kind_limit).iterrows()):
            payload = {
                str(column): clean_value(row[column])
                for column in frame.columns
                if column != "in_context" and clean_value(row[column]) is not None
            }
            source_id = (
                str(payload.get("id")) if payload.get("id") is not None else None
            )
            entity_title = None
            if kind == "entities":
                entity_title = (
                    str(payload.get("title") or payload.get("entity") or "") or None
                )
            if kind == "relationships":
                title = f"{payload.get('source', '?')} → {payload.get('target', '?')}"
            else:
                title = str(
                    payload.get("title")
                    or payload.get("entity")
                    or payload.get("subject")
                    or f"{kind} #{row_index + 1}"
                )
            snippet = str(
                payload.get("summary")
                or payload.get("description")
                or payload.get("text")
                or payload.get("content")
                or title
            )
            items.append(
                EvidenceItem(
                    key=f"{kind}:{source_id or row_index}",
                    kind=kind,
                    title=title[:240],
                    snippet=snippet[:1200],
                    source_id=source_id,
                    entity_title=entity_title,
                    payload=payload,
                )
            )
    return items


def classify_knowledge_status(evidence: list[EvidenceItem]) -> str:
    """Use a conservative status suitable for memory write policy."""
    kinds = {item.kind for item in evidence}
    if not evidence:
        return "unsupported"
    if kinds & {"sources", "reports", "community_reports"}:
        return "supported"
    return "partial"
