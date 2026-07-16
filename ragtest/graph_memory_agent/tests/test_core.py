"""Focused tests for graph-memory Agent pure functions."""

from __future__ import annotations

import pandas as pd
import pytest

from ragtest.graph_memory_agent.agent import GraphMemoryAgent
from ragtest.graph_memory_agent.graphrag_retriever import (
    GraphRAGRetriever,
    classify_knowledge_status,
    serialize_evidence,
)
from ragtest.graph_memory_agent.mem0_memory import Mem0GraphMemory
from ragtest.graph_memory_agent.memory_repository import json_safe
from ragtest.graph_memory_agent.models import AnswerMode, ChatRequest, EvidenceItem
from ragtest.graph_memory_agent.run import resolve_neo4j_password


def test_serialize_evidence_keeps_only_in_context_rows() -> None:
    context = {
        "entities": pd.DataFrame([
            {"id": "1", "title": "百日咳", "description": "疾病", "in_context": True},
            {
                "id": "2",
                "title": "无关实体",
                "description": "无关",
                "in_context": False,
            },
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


def test_chat_request_defaults_to_memory_augmented() -> None:
    request = ChatRequest(conversation_id="conversation", message="你好")
    assert request.mode == AnswerMode.MemoryAugmented


def test_memory_query_distinguishes_user_words_from_assistant_answers() -> None:
    query = GraphRAGRetriever._build_query(
        "它如何传播？",
        [{"role": "user", "content": "我们刚才在讨论百日咳"}],
        [{"conversation_title": "旧对话", "text": "历史回答"}],
    )
    assert "【当前问题】" in query
    assert "用户原话" in query
    assert "【跨对话长期记忆】" in query
    assert "个人信息和对话历史可依据用户原话与记忆" in query


def test_json_safe_converts_temporal_values() -> None:
    class Temporal:
        def iso_format(self) -> str:
            return "2026-07-16T17:00:00"

    assert json_safe({"created_at": Temporal()}) == {
        "created_at": "2026-07-16T17:00:00"
    }


def test_mem0_adapter_uses_standard_search_and_safe_raw_add() -> None:
    class FakeMemory:
        def __init__(self) -> None:
            self.search_call = None
            self.add_call = None

        def search(self, query, **kwargs):
            self.search_call = (query, kwargs)
            return {
                "results": [
                    {
                        "id": "m1",
                        "memory": "历史问答",
                        "score": 0.81,
                        "created_at": "2026-07-16T12:00:00Z",
                        "metadata": {
                            "conversation_id": "old",
                            "conversation_title": "旧对话",
                        },
                    }
                ]
            }

        def add(self, messages, **kwargs):
            self.add_call = (messages, kwargs)
            return {"results": [{"id": "m2", "event": "ADD"}]}

    settings = type(
        "Settings",
        (),
        {
            "memory_top_k": 6,
            "mem0_search_threshold": 0.2,
            "agent_user_id": "user-1",
            "agent_namespace": "medical-agent-v1",
            "dataset": "medical-pilot",
        },
    )()
    adapter = Mem0GraphMemory.__new__(Mem0GraphMemory)
    adapter.settings = settings
    adapter.memory = FakeMemory()

    hits = adapter.search("如何传播", "current")
    memory_id = adapter.add_exchange(
        "current",
        "百日咳",
        "如何传播？",
        "通过飞沫传播。",
        "supported",
        "memory_augmented",
    )

    assert hits[0]["key"] == "m1"
    assert adapter.memory.search_call[1]["filters"]["conversation_id"] == {
        "ne": "current"
    }
    assert memory_id == "m2"
    assert adapter.memory.add_call[1]["infer"] is False
    assert adapter.memory.add_call[1]["metadata"]["knowledge_status"] == "supported"
    assert adapter.memory.add_call[1]["metadata"]["answer_mode"] == "memory_augmented"


@pytest.mark.asyncio
async def test_agent_chat_uses_mem0_for_recall_and_persistence() -> None:
    class FakeRepository:
        def conversation_exists(self, conversation_id):
            return True

        def get_recent_turns(self, conversation_id, limit):
            return [{"role": "user", "content": "上一轮"}]

        def get_conversation_title(self, conversation_id):
            return "新对话"

        def store_exchange(self, *args):
            assert args[3] == "mem-new"
            return {
                "assistant_turn_id": "turn-a",
                "memory_id": "mem-new",
                "unresolved_question_id": None,
            }

    class FakeMem0:
        def __init__(self) -> None:
            self.added_title = None

        def search(self, query, conversation_id):
            return [
                {
                    "key": "mem-old",
                    "text": "历史问答",
                    "conversation_id": "old",
                    "conversation_title": "旧对话",
                    "score": 0.8,
                    "created_at": None,
                }
            ]

        def add_exchange(self, conversation_id, title, question, answer, status, mode):
            self.added_title = title
            return "mem-new"

        def delete(self, memory_id):
            raise AssertionError("rollback should not run")

    class FakeRetriever:
        async def ask(self, question, recent_turns, memory_hits, mode):
            assert memory_hits[0]["key"] == "mem-old"
            assert mode == AnswerMode.MemoryAugmented
            return (
                "通过飞沫传播。",
                [
                    EvidenceItem(
                        key="sources:s1",
                        kind="sources",
                        title="来源",
                        snippet="飞沫传播",
                        source_id="s1",
                    )
                ],
                "supported",
            )

    agent = GraphMemoryAgent.__new__(GraphMemoryAgent)
    agent.settings = type("Settings", (), {"recent_turns": 8})()
    agent.memory = FakeRepository()
    agent.mem0 = FakeMem0()
    agent.retriever = FakeRetriever()

    response = await agent.chat("current", "百日咳如何传播？")

    assert response.answer == "通过飞沫传播。"
    assert response.answer_mode == AnswerMode.MemoryAugmented
    assert response.memory_hits[0].key == "mem-old"
    assert agent.mem0.added_title == "百日咳如何传播？"


@pytest.mark.asyncio
async def test_strict_mode_does_not_recall_memories() -> None:
    class FakeRepository:
        def conversation_exists(self, conversation_id):
            return True

        def get_recent_turns(self, conversation_id, limit):
            raise AssertionError("strict mode must not load recent turns")

        def get_conversation_title(self, conversation_id):
            return "严格测试"

        def store_exchange(self, *args):
            return {
                "assistant_turn_id": "turn-strict",
                "memory_id": "mem-strict",
                "unresolved_question_id": None,
            }

    class FakeMem0:
        def search(self, query, conversation_id):
            raise AssertionError("strict mode must not search Mem0")

        def add_exchange(self, *args):
            assert args[-1] == AnswerMode.StrictKnowledge.value
            return "mem-strict"

        def delete(self, memory_id):
            raise AssertionError("rollback should not run")

    class FakeRetriever:
        async def ask(self, question, recent_turns, memory_hits, mode):
            assert recent_turns == []
            assert memory_hits == []
            assert mode == AnswerMode.StrictKnowledge
            return "当前知识库没有足够信息。", [], "unsupported"

    agent = GraphMemoryAgent.__new__(GraphMemoryAgent)
    agent.settings = type("Settings", (), {"recent_turns": 8})()
    agent.memory = FakeRepository()
    agent.mem0 = FakeMem0()
    agent.retriever = FakeRetriever()

    response = await agent.chat(
        "current",
        "我是谁？",
        AnswerMode.StrictKnowledge,
    )

    assert response.answer_mode == AnswerMode.StrictKnowledge
    assert response.memory_hits == []


def test_launcher_accepts_a_verified_configured_password(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("NEO4J_PASSWORD", "configured-secret")
    verified = []
    monkeypatch.setattr(
        "ragtest.graph_memory_agent.run.verify_neo4j",
        lambda uri, user, password: verified.append((uri, user, password)),
    )

    password = resolve_neo4j_password(tmp_path)

    assert password == "configured-secret"
    assert verified == [("bolt://127.0.0.1:7687", "neo4j", "configured-secret")]


def test_launcher_retries_after_authentication_failure(monkeypatch, tmp_path) -> None:
    from neo4j.exceptions import AuthError

    monkeypatch.delenv("NEO4J_PASSWORD", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    answers = iter(["wrong", "correct"])
    monkeypatch.setattr("getpass.getpass", lambda prompt: next(answers))

    def verify(uri, user, password):
        if password == "wrong":
            raise AuthError("unauthorized")

    monkeypatch.setattr("ragtest.graph_memory_agent.run.verify_neo4j", verify)

    assert resolve_neo4j_password(tmp_path) == "correct"
