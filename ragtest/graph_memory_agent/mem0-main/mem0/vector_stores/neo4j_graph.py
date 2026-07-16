"""Neo4j graph-backed vector store for Mem0 memories."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Optional

from neo4j import GraphDatabase
from pydantic import BaseModel

from mem0.vector_stores.base import VectorStoreBase


class OutputData(BaseModel):
    """Mem0-compatible vector result."""

    id: str
    score: float | None = None
    payload: dict[str, Any]


class Neo4jGraphMemory(VectorStoreBase):
    """Persist Mem0 vectors as nodes in the existing Agent memory graph."""

    _IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

    def __init__(
        self,
        collection_name: str = "agent_memory",
        embedding_model_dims: int = 1024,
        uri: str = "bolt://127.0.0.1:7687",
        user: str = "neo4j",
        password: str = "",
        database: str = "neo4j",
        namespace: str = "medical-agent-v1",
        dataset: str = "medical-pilot",
        vector_index_name: str = "agent_memory_embedding",
        fulltext_index_name: str = "agent_memory_text",
    ) -> None:
        if not password:
            raise ValueError("Neo4j password is required")
        self.collection_name = collection_name
        self.embedding_model_dims = embedding_model_dims
        self.database = database
        self.namespace = namespace
        self.dataset = dataset
        self.vector_index_name = self._safe_identifier(vector_index_name)
        self.fulltext_index_name = self._safe_identifier(fulltext_index_name)
        self.is_entity_collection = collection_name.endswith("_entities")
        self.node_label = "AgentMemoryEntity" if self.is_entity_collection else "AgentMemory"
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.create_col(collection_name, embedding_model_dims, "cosine")

    @classmethod
    def _safe_identifier(cls, value: str) -> str:
        if not cls._IDENTIFIER.fullmatch(value):
            raise ValueError(f"Invalid Neo4j schema identifier: {value!r}")
        return value

    def create_col(self, name=None, vector_size=None, distance=None):
        """Create shared Agent constraints and search indexes idempotently."""
        dimensions = int(vector_size or self.embedding_model_dims)
        if distance not in (None, "cosine"):
            raise ValueError("Neo4jGraphMemory currently supports cosine similarity only")
        statements = (
            "CREATE CONSTRAINT agent_memory_key IF NOT EXISTS "
            "FOR (n:AgentMemory) REQUIRE n.key IS UNIQUE",
            "CREATE CONSTRAINT agent_memory_entity_key IF NOT EXISTS "
            "FOR (n:AgentMemoryEntity) REQUIRE n.key IS UNIQUE",
            "CREATE INDEX agent_memory_collection IF NOT EXISTS "
            "FOR (n:AgentMemoryItem) ON (n.collection_name)",
            "CREATE INDEX agent_memory_namespace IF NOT EXISTS "
            "FOR (n:AgentMemoryItem) ON (n.namespace)",
            f"CREATE VECTOR INDEX {self.vector_index_name} IF NOT EXISTS "
            "FOR (n:AgentMemoryItem) ON (n.embedding) "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dimensions}, "
            "`vector.similarity_function`: 'cosine'}}",
            f"CREATE FULLTEXT INDEX {self.fulltext_index_name} IF NOT EXISTS "
            "FOR (n:AgentMemoryItem) ON EACH [n.text, n.statement]",
        )
        for statement in statements:
            self.driver.execute_query(statement, database_=self.database)
        if not self.is_entity_collection:
            self.driver.execute_query(
                """
                MATCH (n:AgentMemory)
                WHERE n.collection_name IS NULL
                SET n.collection_name = $collection_name,
                    n.namespace = coalesce(n.namespace, $namespace),
                    n.agent_id = coalesce(n.agent_id, $namespace),
                    n.kind = coalesce(n.kind, 'exchange')
                """,
                collection_name=self.collection_name,
                namespace=self.namespace,
                database_=self.database,
            )

    def insert(self, vectors, payloads=None, ids=None):
        """Insert Mem0 records as graph nodes and maintain entity-to-memory edges."""
        payloads = payloads or [{} for _ in vectors]
        ids = ids or []
        if len(vectors) != len(payloads) or len(vectors) != len(ids):
            raise ValueError("vectors, payloads, and ids must have equal lengths")
        rows = []
        for vector, payload, memory_id in zip(vectors, payloads, ids, strict=True):
            self._validate_vector(vector)
            clean_payload = self._json_safe(payload or {})
            rows.append({
                "id": str(memory_id),
                "embedding": [float(value) for value in vector],
                "payload_json": json.dumps(clean_payload, ensure_ascii=False),
                "properties": self._node_properties(clean_payload),
            })
        query = f"""
        UNWIND $rows AS row
        MERGE (n:{self.node_label}:AgentMemoryItem:Mem0MemoryItem {{key: row.id}})
        SET n.embedding = row.embedding,
            n.payload_json = row.payload_json,
            n.collection_name = $collection_name,
            n.namespace = $namespace,
            n.dataset = $dataset,
            n += row.properties
        """
        self.driver.execute_query(
            query,
            rows=rows,
            collection_name=self.collection_name,
            namespace=self.namespace,
            dataset=self.dataset,
            database_=self.database,
        )
        if self.is_entity_collection:
            for row in rows:
                self._refresh_entity_links(row["id"], row["properties"].get("linked_memory_ids", []))

    def search(self, query, vectors, top_k=5, filters=None):
        """Return cosine-similar nodes with Mem0 metadata filtering."""
        self._validate_vector(vectors)
        candidate_k = max(int(top_k) * 10, 100)
        label = self.node_label
        cypher = f"""
        CALL db.index.vector.queryNodes($index_name, $candidate_k, $embedding)
        YIELD node, score
        WHERE node:{label}
          AND (node.namespace = $namespace
               OR ($include_legacy AND node.namespace IS NULL))
          AND (node.collection_name = $collection_name
               OR ($include_legacy AND node.collection_name IS NULL))
        RETURN node.key AS id, score, properties(node) AS properties
        ORDER BY score DESC
        """
        try:
            result = self.driver.execute_query(
                cypher,
                index_name=self.vector_index_name,
                candidate_k=candidate_k,
                embedding=[float(value) for value in vectors],
                namespace=self.namespace,
                collection_name=self.collection_name,
                include_legacy=not self.is_entity_collection,
                database_=self.database,
            )
            candidates = [
                OutputData(
                    id=str(record["id"]),
                    score=float(record["score"]),
                    payload=self._payload_from_properties(dict(record["properties"])),
                )
                for record in result.records
            ]
        except Exception:
            candidates = self._search_without_index(vectors)
        return [item for item in candidates if self._matches_filters(item.payload, filters)][:top_k]

    def keyword_search(self, query: str, top_k: int = 5, filters: dict = None):
        """Use Neo4j full-text search as Mem0's keyword signal."""
        escaped_query = self._lucene_query(query)
        if not escaped_query:
            return []
        label = self.node_label
        cypher = f"""
        CALL db.index.fulltext.queryNodes($index_name, $query, {{limit: $candidate_k}})
        YIELD node, score
        WHERE node:{label}
          AND (node.namespace = $namespace
               OR ($include_legacy AND node.namespace IS NULL))
          AND (node.collection_name = $collection_name
               OR ($include_legacy AND node.collection_name IS NULL))
        RETURN node.key AS id, score, properties(node) AS properties
        ORDER BY score DESC
        """
        try:
            result = self.driver.execute_query(
                cypher,
                index_name=self.fulltext_index_name,
                query=escaped_query,
                candidate_k=max(top_k * 10, 100),
                namespace=self.namespace,
                collection_name=self.collection_name,
                include_legacy=not self.is_entity_collection,
                database_=self.database,
            )
        except Exception:
            return None
        rows = [
            OutputData(
                id=str(record["id"]),
                score=float(record["score"]),
                payload=self._payload_from_properties(dict(record["properties"])),
            )
            for record in result.records
        ]
        return [item for item in rows if self._matches_filters(item.payload, filters)][:top_k]

    def delete(self, vector_id):
        """Delete one Mem0 memory node without touching GraphRAG knowledge nodes."""
        self.driver.execute_query(
            f"MATCH (n:{self.node_label} {{key: $id}}) "
            "WHERE n.namespace = $namespace DETACH DELETE n",
            id=str(vector_id),
            namespace=self.namespace,
            database_=self.database,
        )

    def update(self, vector_id, vector=None, payload=None):
        """Update vector and/or payload while preserving graph relationships."""
        existing = self.get(vector_id)
        if existing is None:
            raise ValueError(f"Memory with id {vector_id} not found")
        merged_payload = dict(existing.payload)
        if payload:
            merged_payload.update(self._json_safe(payload))
        embedding = vector
        if embedding is None:
            result = self.driver.execute_query(
                f"MATCH (n:{self.node_label} {{key: $id}}) RETURN n.embedding AS embedding",
                id=str(vector_id),
                database_=self.database,
            )
            embedding = result.records[0]["embedding"]
        self._validate_vector(embedding)
        props = self._node_properties(merged_payload)
        self.driver.execute_query(
            f"""
            MATCH (n:{self.node_label} {{key: $id}})
            SET n.embedding = $embedding,
                n.payload_json = $payload_json,
                n += $properties
            """,
            id=str(vector_id),
            embedding=[float(value) for value in embedding],
            payload_json=json.dumps(merged_payload, ensure_ascii=False),
            properties=props,
            database_=self.database,
        )
        if self.is_entity_collection:
            self._refresh_entity_links(str(vector_id), props.get("linked_memory_ids", []))

    def get(self, vector_id):
        """Retrieve one memory node."""
        result = self.driver.execute_query(
            f"""
            MATCH (n:{self.node_label} {{key: $id}})
            WHERE (n.namespace = $namespace
                   OR ($include_legacy AND n.namespace IS NULL))
            RETURN properties(n) AS properties
            LIMIT 1
            """,
            id=str(vector_id),
            namespace=self.namespace,
            include_legacy=not self.is_entity_collection,
            database_=self.database,
        )
        if not result.records:
            return None
        properties = dict(result.records[0]["properties"])
        return OutputData(
            id=str(vector_id),
            score=None,
            payload=self._payload_from_properties(properties),
        )

    def list_cols(self):
        """List this logical collection."""
        return [self.collection_name]

    def delete_col(self):
        """Delete only nodes owned by this Mem0 logical collection."""
        self.driver.execute_query(
            f"MATCH (n:{self.node_label} {{collection_name: $collection_name}}) "
            "WHERE n.namespace = $namespace DETACH DELETE n",
            collection_name=self.collection_name,
            namespace=self.namespace,
            database_=self.database,
        )

    def col_info(self):
        """Return collection metadata and node count."""
        result = self.driver.execute_query(
            f"MATCH (n:{self.node_label} {{collection_name: $collection_name}}) "
            "WHERE n.namespace = $namespace RETURN count(n) AS count",
            collection_name=self.collection_name,
            namespace=self.namespace,
            database_=self.database,
        )
        return {
            "name": self.collection_name,
            "count": int(result.records[0]["count"]),
            "embedding_model_dims": self.embedding_model_dims,
        }

    def list(self, filters=None, top_k=None):
        """List memories using the same metadata semantics as search."""
        limit = int(top_k or 1000)
        result = self.driver.execute_query(
            f"""
            MATCH (n:{self.node_label})
            WHERE (n.namespace = $namespace
                   OR ($include_legacy AND n.namespace IS NULL))
              AND (n.collection_name = $collection_name
                   OR ($include_legacy AND n.collection_name IS NULL))
            RETURN n.key AS id, properties(n) AS properties
            ORDER BY n.created_at DESC
            LIMIT $candidate_k
            """,
            namespace=self.namespace,
            collection_name=self.collection_name,
            include_legacy=not self.is_entity_collection,
            candidate_k=max(limit * 4, 100),
            database_=self.database,
        )
        rows = [
            OutputData(
                id=str(record["id"]),
                score=None,
                payload=self._payload_from_properties(dict(record["properties"])),
            )
            for record in result.records
        ]
        return [[item for item in rows if self._matches_filters(item.payload, filters)][:limit]]

    def reset(self):
        """Reset this collection without deleting conversations or GraphRAG nodes."""
        self.delete_col()
        return self

    def close(self) -> None:
        """Close the Neo4j driver."""
        self.driver.close()

    def _search_without_index(self, vector: list[float]) -> list[OutputData]:
        result = self.driver.execute_query(
            f"""
            MATCH (n:{self.node_label})
            WHERE (n.namespace = $namespace
                   OR ($include_legacy AND n.namespace IS NULL))
              AND n.embedding IS NOT NULL
              AND (n.collection_name = $collection_name
                   OR ($include_legacy AND n.collection_name IS NULL))
            RETURN n.key AS id, n.embedding AS embedding, properties(n) AS properties
            """,
            namespace=self.namespace,
            collection_name=self.collection_name,
            include_legacy=not self.is_entity_collection,
            database_=self.database,
        )
        rows = []
        for record in result.records:
            score = self._cosine_similarity(vector, record["embedding"])
            rows.append(OutputData(
                id=str(record["id"]),
                score=score,
                payload=self._payload_from_properties(dict(record["properties"])),
            ))
        return sorted(rows, key=lambda item: item.score or 0.0, reverse=True)

    def _refresh_entity_links(self, entity_id: str, memory_ids: list[str]) -> None:
        self.driver.execute_query(
            """
            MATCH (entity:AgentMemoryEntity {key: $entity_id})
            OPTIONAL MATCH (entity)-[old:LINKED_TO]->(:AgentMemory)
            DELETE old
            WITH entity
            UNWIND $memory_ids AS memory_id
            MATCH (memory:AgentMemory {key: memory_id})
            MERGE (entity)-[:LINKED_TO]->(memory)
            """,
            entity_id=entity_id,
            memory_ids=[str(value) for value in memory_ids],
            database_=self.database,
        )

    def _validate_vector(self, vector: list[float]) -> None:
        if not isinstance(vector, list) or len(vector) != self.embedding_model_dims:
            actual = len(vector) if isinstance(vector, list) else None
            raise ValueError(
                f"Expected {self.embedding_model_dims} embedding dimensions, got {actual}"
            )

    def _node_properties(self, payload: dict[str, Any]) -> dict[str, Any]:
        fields = (
            "user_id",
            "agent_id",
            "run_id",
            "actor_id",
            "role",
            "conversation_id",
            "conversation_title",
            "knowledge_status",
            "hash",
            "created_at",
            "updated_at",
            "expiration_date",
            "entity_type",
            "linked_memory_ids",
        )
        properties = {key: payload[key] for key in fields if payload.get(key) is not None}
        properties["text"] = str(payload.get("data", ""))
        properties["kind"] = payload.get("kind", "entity" if self.is_entity_collection else "exchange")
        return properties

    def _payload_from_properties(self, properties: dict[str, Any]) -> dict[str, Any]:
        raw = properties.get("payload_json")
        if isinstance(raw, str):
            try:
                payload = json.loads(raw)
                if isinstance(payload, dict):
                    return payload
            except json.JSONDecodeError:
                pass
        excluded = {"embedding", "payload_json", "collection_name", "key", "namespace", "dataset"}
        payload = {
            key: self._json_safe(value)
            for key, value in properties.items()
            if key not in excluded
        }
        payload["data"] = str(properties.get("text", ""))
        return payload

    @classmethod
    def _matches_filters(cls, payload: dict[str, Any], filters: Optional[dict]) -> bool:
        if not filters:
            return True
        for key, expected in filters.items():
            if key == "$or":
                if not any(cls._matches_filters(payload, condition) for condition in expected):
                    return False
                continue
            if key == "$not":
                if any(cls._matches_filters(payload, condition) for condition in expected):
                    return False
                continue
            actual = payload.get(key)
            if expected == "*":
                if actual is None:
                    return False
                continue
            if isinstance(expected, dict):
                if not cls._matches_condition(actual, expected):
                    return False
            elif actual != expected:
                return False
        return True

    @staticmethod
    def _matches_condition(actual: Any, expected: dict[str, Any]) -> bool:
        for operator, value in expected.items():
            if operator == "eq" and actual != value:
                return False
            if operator == "ne" and actual == value:
                return False
            if operator == "gt" and not (actual is not None and actual > value):
                return False
            if operator == "gte" and not (actual is not None and actual >= value):
                return False
            if operator == "lt" and not (actual is not None and actual < value):
                return False
            if operator == "lte" and not (actual is not None and actual <= value):
                return False
            if operator == "in" and actual not in value:
                return False
            if operator == "nin" and actual in value:
                return False
            if operator == "contains" and value not in (actual or ""):
                return False
            if operator == "icontains" and str(value).lower() not in str(actual or "").lower():
                return False
        return True

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {str(key): Neo4jGraphMemory._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [Neo4jGraphMemory._json_safe(item) for item in value]
        iso_format = getattr(value, "iso_format", None)
        if callable(iso_format):
            return iso_format()
        return str(value)

    @staticmethod
    def _cosine_similarity(left: list[float], right: list[float]) -> float:
        numerator = sum(a * b for a, b in zip(left, right, strict=True))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return max(0.0, min(1.0, numerator / (left_norm * right_norm)))

    @staticmethod
    def _lucene_query(query: str) -> str:
        special = re.compile(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)')
        terms = [special.sub(r"\\\1", term) for term in query.split() if term]
        return " OR ".join(terms)
