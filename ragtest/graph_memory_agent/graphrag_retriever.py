"""GraphRAG local-search adapter with evidence serialization."""

from __future__ import annotations

import asyncio
from typing import Any

import graphrag.api as graphrag_api
import pandas as pd
from graphrag.config.load_config import load_config
from graphrag.data_model.data_reader import DataReader
from graphrag_storage import create_storage
from graphrag_storage.tables.table_provider_factory import create_table_provider

from .models import EvidenceItem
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
    ) -> tuple[str, list[EvidenceItem], str]:
        """Retrieve and answer with one GraphRAG completion call."""
        augmented_query = self._build_query(question, recent_turns, memory_hits)
        async with self._query_lock:
            answer, context_data = await graphrag_api.local_search(
                config=self.config,
                entities=self.tables["entities"],
                communities=self.tables["communities"],
                community_reports=self.tables["community_reports"],
                text_units=self.tables["text_units"],
                relationships=self.tables["relationships"],
                covariates=self.tables["covariates"],
                community_level=self.settings.community_level,
                response_type="简洁、严谨的中文回答，结论后标注数据引用",
                query=augmented_query,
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
        sections = [f"当前问题：{question.strip()}"]
        if recent_turns:
            lines = [
                f"- {'用户' if turn['role'] == 'user' else '助手'}：{turn['content'][:600]}"
                for turn in recent_turns[-8:]
            ]
            sections.append(
                "当前会话上下文（用于理解指代，不属于知识证据）：\n" + "\n".join(lines)
            )
        if memory_hits:
            lines = [
                f"- 来自对话《{hit['conversation_title']}》：{hit['text'][:800]}"
                for hit in memory_hits[:6]
            ]
            sections.append(
                "跨对话图记忆（仅代表历史问答，若冲突必须以本次检索证据为准）：\n"
                + "\n".join(lines)
            )
        sections.append(
            "请直接回答当前问题。只能把 GraphRAG 检索数据作为医学事实依据；"
            "如果数据不足，请明确指出不足，不要用模型自身知识补全。"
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


def serialize_evidence(context_data: Any, per_kind_limit: int = 5) -> list[EvidenceItem]:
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
            source_id = str(payload.get("id")) if payload.get("id") is not None else None
            entity_title = None
            if kind == "entities":
                entity_title = str(payload.get("title") or payload.get("entity") or "") or None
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
            items.append(EvidenceItem(
                key=f"{kind}:{source_id or row_index}",
                kind=kind,
                title=title[:240],
                snippet=snippet[:1200],
                source_id=source_id,
                entity_title=entity_title,
                payload=payload,
            ))
    return items


def classify_knowledge_status(evidence: list[EvidenceItem]) -> str:
    """Use a conservative status suitable for memory write policy."""
    kinds = {item.kind for item in evidence}
    if not evidence:
        return "unsupported"
    if kinds & {"sources", "reports", "community_reports"}:
        return "supported"
    return "partial"
