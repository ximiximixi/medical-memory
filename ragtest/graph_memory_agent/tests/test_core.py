"""Focused tests for graph-memory Agent pure functions."""

from __future__ import annotations

import pandas as pd

from ragtest.graph_memory_agent.graphrag_retriever import (
    GraphRAGRetriever,
    classify_knowledge_status,
    serialize_evidence,
)
from ragtest.graph_memory_agent.memory_repository import json_safe


def test_serialize_evidence_keeps_only_in_context_rows() -> None:
    context = {
        "entities": pd.DataFrame([
            {"id": "1", "title": "百日咳", "description": "疾病", "in_context": True},
            {"id": "2", "title": "无关实体", "description": "无关", "in_context": False},
        ]),
        "sources": pd.DataFrame([
            {"id": "s1", "text": "通过飞沫传播", "in_context": True},
        ]),
    }
    evidence = serialize_evidence(context)
    assert [item.title for item in evidence if item.kind == "entities"] == ["百日咳"]
    assert classify_knowledge_status(evidence) == "supported"


def test_unsupported_when_no_context_evidence() -> None:
    assert classify_knowledge_status([]) == "unsupported"


def test_query_marks_memory_as_untrusted_context() -> None:
    query = GraphRAGRetriever._build_query(
        "它如何传播？",
        [{"role": "user", "content": "我们刚才在讨论百日咳"}],
        [{"conversation_title": "旧对话", "text": "历史回答"}],
    )
    assert "不属于知识证据" in query
    assert "若冲突必须以本次检索证据为准" in query
    assert "只能把 GraphRAG 检索数据作为医学事实依据" in query


def test_json_safe_converts_temporal_values() -> None:
    class Temporal:
        def iso_format(self) -> str:
            return "2026-07-16T17:00:00"

    assert json_safe({"created_at": Temporal()}) == {
        "created_at": "2026-07-16T17:00:00"
    }
