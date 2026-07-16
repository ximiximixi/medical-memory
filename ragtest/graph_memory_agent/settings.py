"""Runtime settings for the graph-memory agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Settings:
    """Small, explicit runtime configuration surface."""

    project_root: Path
    static_dir: Path
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    neo4j_database: str
    dataset: str
    agent_namespace: str
    agent_user_id: str
    ollama_url: str
    embedding_model: str
    embedding_dimensions: int
    memory_top_k: int
    mem0_collection: str
    mem0_llm_model: str
    mem0_search_threshold: float
    recent_turns: int
    community_level: int

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings without placing credentials in source files."""
        project_root = Path(__file__).resolve().parents[1]
        return cls(
            project_root=project_root,
            static_dir=Path(__file__).resolve().parent / "static",
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", ""),
            neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
            dataset=os.getenv("GRAPHRAG_DATASET", "medical-pilot"),
            agent_namespace=os.getenv("AGENT_NAMESPACE", "medical-agent-v1"),
            agent_user_id=os.getenv("AGENT_USER_ID", "local-user"),
            ollama_url=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"),
            embedding_model=os.getenv("AGENT_EMBEDDING_MODEL", "bge-m3"),
            embedding_dimensions=int(os.getenv("AGENT_EMBEDDING_DIMENSIONS", "1024")),
            memory_top_k=int(os.getenv("AGENT_MEMORY_TOP_K", "6")),
            mem0_collection=os.getenv("MEM0_COLLECTION", "agent_memory"),
            mem0_llm_model=os.getenv("MEM0_LLM_MODEL", "qwen3:4b"),
            mem0_search_threshold=float(os.getenv("MEM0_SEARCH_THRESHOLD", "0.1")),
            recent_turns=int(os.getenv("AGENT_RECENT_TURNS", "8")),
            community_level=int(os.getenv("GRAPHRAG_COMMUNITY_LEVEL", "2")),
        )
