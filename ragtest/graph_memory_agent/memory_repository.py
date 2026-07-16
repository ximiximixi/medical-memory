"""Neo4j persistence for conversations and shared graph memory."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any
from uuid import uuid4

from neo4j import GraphDatabase

from .models import EvidenceItem
from .settings import Settings

SCHEMA_STATEMENTS = (
    "CREATE CONSTRAINT agent_user_key IF NOT EXISTS "
    "FOR (n:AgentUser) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT agent_conversation_key IF NOT EXISTS "
    "FOR (n:AgentConversation) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT agent_turn_key IF NOT EXISTS "
    "FOR (n:AgentTurn) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT agent_memory_key IF NOT EXISTS "
    "FOR (n:AgentMemory) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT agent_question_key IF NOT EXISTS "
    "FOR (n:AgentQuestion) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT agent_evidence_key IF NOT EXISTS "
    "FOR (n:AgentEvidence) REQUIRE n.key IS UNIQUE",
    "CREATE INDEX agent_turn_conversation IF NOT EXISTS "
    "FOR (n:AgentTurn) ON (n.conversation_id)",
    "CREATE INDEX agent_turn_order IF NOT EXISTS FOR (n:AgentTurn) ON (n.turn_index)",
    "CREATE INDEX agent_memory_user IF NOT EXISTS "
    "FOR (n:AgentMemoryItem) ON (n.user_id)",
    "CREATE INDEX agent_question_status IF NOT EXISTS "
    "FOR (n:AgentQuestion) ON (n.status)",
    "CREATE VECTOR INDEX agent_memory_embedding IF NOT EXISTS "
    "FOR (n:AgentMemoryItem) ON (n.embedding) "
    "OPTIONS {indexConfig: {`vector.dimensions`: 1024, "
    "`vector.similarity_function`: 'cosine'}}",
    "CREATE FULLTEXT INDEX agent_memory_text IF NOT EXISTS "
    "FOR (n:AgentMemoryItem) ON EACH [n.text, n.statement]",
)


def json_safe(value: Any) -> Any:
    """Convert Neo4j temporal and collection values for HTTP responses."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    iso_format = getattr(value, "iso_format", None)
    if callable(iso_format):
        return iso_format()
    return str(value)


class MemoryRepository:
    """Own all writes to the isolated Agent label namespace."""

    def __init__(self, settings: Settings) -> None:
        if not settings.neo4j_password:
            raise RuntimeError(
                "NEO4J_PASSWORD is required. Use run.py to enter it securely."
            )
        self.settings = settings
        self.driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )

    def close(self) -> None:
        """Close the Bolt connection pool."""
        self.driver.close()

    def initialize(self) -> None:
        """Verify Neo4j and create only Agent-owned schema objects."""
        self.driver.verify_connectivity()
        for statement in SCHEMA_STATEMENTS:
            self.driver.execute_query(
                statement,
                database_=self.settings.neo4j_database,
            )
        self.ensure_user()

    def ensure_user(self) -> None:
        """Create the single Agent identity shared by every conversation."""
        self.driver.execute_query(
            """
            MERGE (u:AgentUser {key: $key})
            ON CREATE SET u.created_at = datetime(), u.name = 'Medical Graph Agent'
            SET u.updated_at = datetime()
            """,
            key=self.settings.agent_user_id,
            database_=self.settings.neo4j_database,
        )

    def health(self) -> dict[str, Any]:
        """Return a safe connectivity summary."""
        result = self.driver.execute_query(
            "RETURN 1 AS ok",
            database_=self.settings.neo4j_database,
        )
        return {
            "connected": result.records[0]["ok"] == 1,
            "database": self.settings.neo4j_database,
        }

    def create_conversation(self, title: str | None = None) -> dict[str, Any]:
        """Create one conversation under the shared Agent user."""
        key = str(uuid4())
        clean_title = (title or "新对话").strip()[:80] or "新对话"
        result = self.driver.execute_query(
            """
            MATCH (u:AgentUser {key: $user_id})
            CREATE (c:AgentConversation {
              key: $key, title: $title, user_id: $user_id,
              created_at: datetime(), updated_at: datetime()
            })
            MERGE (u)-[:OWNS]->(c)
            RETURN c.key AS id, c.title AS title,
                   toString(c.created_at) AS created_at,
                   toString(c.updated_at) AS updated_at, 0 AS turn_count
            """,
            user_id=self.settings.agent_user_id,
            key=key,
            title=clean_title,
            database_=self.settings.neo4j_database,
        )
        return dict(result.records[0])

    def list_conversations(self) -> list[dict[str, Any]]:
        """List conversations newest first."""
        result = self.driver.execute_query(
            """
            MATCH (:AgentUser {key: $user_id})-[:OWNS]->(c:AgentConversation)
            OPTIONAL MATCH (c)-[:HAS_TURN]->(t:AgentTurn)
            RETURN c.key AS id, c.title AS title,
                   toString(c.created_at) AS created_at,
                   toString(c.updated_at) AS updated_at,
                   count(t) AS turn_count
            ORDER BY updated_at DESC
            """,
            user_id=self.settings.agent_user_id,
            database_=self.settings.neo4j_database,
        )
        return [dict(record) for record in result.records]

    def conversation_exists(self, conversation_id: str) -> bool:
        """Check that a conversation belongs to this Agent user."""
        result = self.driver.execute_query(
            """
            MATCH (:AgentUser {key: $user_id})-[:OWNS]->(c:AgentConversation {key: $id})
            RETURN count(c) = 1 AS exists
            """,
            user_id=self.settings.agent_user_id,
            id=conversation_id,
            database_=self.settings.neo4j_database,
        )
        return bool(result.records[0]["exists"])

    def get_conversation_title(self, conversation_id: str) -> str:
        """Return the display title for one owned conversation."""
        result = self.driver.execute_query(
            """
            MATCH (c:AgentConversation {key: $id, user_id: $user_id})
            RETURN c.title AS title
            LIMIT 1
            """,
            id=conversation_id,
            user_id=self.settings.agent_user_id,
            database_=self.settings.neo4j_database,
        )
        if not result.records:
            raise KeyError("Conversation not found")
        return str(result.records[0]["title"])

    def get_conversation_memory_ids(self, conversation_id: str) -> list[str]:
        """List Mem0 memory ids owned by a conversation before deletion."""
        result = self.driver.execute_query(
            """
            MATCH (c:AgentConversation {key: $id, user_id: $user_id})
                  -[:HAS_TURN]->(:AgentTurn)-[:CONSOLIDATED_AS]->(m:AgentMemory)
            RETURN DISTINCT m.key AS id
            """,
            id=conversation_id,
            user_id=self.settings.agent_user_id,
            database_=self.settings.neo4j_database,
        )
        return [str(record["id"]) for record in result.records]

    def get_turns(self, conversation_id: str, limit: int = 100) -> list[dict[str, Any]]:
        """Load display turns for one conversation."""
        result = self.driver.execute_query(
            """
            MATCH (c:AgentConversation {key: $id})-[:HAS_TURN]->(t:AgentTurn)
            WHERE c.user_id = $user_id
            OPTIONAL MATCH (t)-[:SUPPORTED_BY]->(e:AgentEvidence)
            WITH t, collect(CASE WHEN e IS NULL THEN null ELSE {
              key: e.key, kind: e.kind, title: e.title, snippet: e.snippet,
              source_id: e.source_id, entity_title: e.entity_title
            } END) AS raw_evidence
            RETURN t.key AS id, t.role AS role, t.content AS content,
                   t.answer_mode AS answer_mode,
                   t.knowledge_status AS knowledge_status,
                   toString(t.created_at) AS created_at,
                   [item IN raw_evidence WHERE item IS NOT NULL] AS evidence
            ORDER BY t.created_at ASC,
                     coalesce(t.turn_index, CASE t.role WHEN 'user' THEN 0 ELSE 1 END) ASC
            LIMIT $limit
            """,
            id=conversation_id,
            user_id=self.settings.agent_user_id,
            limit=limit,
            database_=self.settings.neo4j_database,
        )
        return [dict(record) for record in result.records]

    def get_recent_turns(
        self, conversation_id: str, limit: int
    ) -> list[dict[str, Any]]:
        """Load recent current-conversation context in chronological order."""
        result = self.driver.execute_query(
            """
            MATCH (c:AgentConversation {key: $id})-[:HAS_TURN]->(t:AgentTurn)
            WHERE c.user_id = $user_id
            WITH t
            ORDER BY t.created_at DESC,
                     coalesce(t.turn_index, CASE t.role WHEN 'user' THEN 0 ELSE 1 END) DESC
            LIMIT $limit
            RETURN t.role AS role, t.content AS content,
                   toString(t.created_at) AS created_at
            ORDER BY t.created_at ASC,
                     coalesce(t.turn_index, CASE t.role WHEN 'user' THEN 0 ELSE 1 END) ASC
            """,
            id=conversation_id,
            user_id=self.settings.agent_user_id,
            limit=limit,
            database_=self.settings.neo4j_database,
        )
        return [dict(record) for record in result.records]

    def retrieve_shared_memories(
        self,
        embedding: list[float] | None,
        conversation_id: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Recall relevant exchanges across all other conversations."""
        if embedding:
            try:
                result = self.driver.execute_query(
                    """
                    CALL db.index.vector.queryNodes('agent_memory_embedding', $candidate_k, $embedding)
                    YIELD node, score
                    WHERE node:AgentMemory
                      AND node.user_id = $user_id
                      AND node.conversation_id <> $conversation_id
                    OPTIONAL MATCH (c:AgentConversation {key: node.conversation_id})
                    RETURN node.key AS key, node.text AS text,
                           node.conversation_id AS conversation_id,
                           coalesce(c.title, '已删除对话') AS conversation_title,
                           score, toString(node.created_at) AS created_at
                    ORDER BY score DESC LIMIT $limit
                    """,
                    candidate_k=max(limit * 5, 20),
                    embedding=embedding,
                    user_id=self.settings.agent_user_id,
                    conversation_id=conversation_id,
                    limit=limit,
                    database_=self.settings.neo4j_database,
                )
                return [dict(record) for record in result.records]
            except Exception:
                # A newly created vector index can be POPULATING briefly.
                pass
        result = self.driver.execute_query(
            """
            MATCH (m:AgentMemory {user_id: $user_id})
            WHERE m.conversation_id <> $conversation_id
            OPTIONAL MATCH (c:AgentConversation {key: m.conversation_id})
            RETURN m.key AS key, m.text AS text,
                   m.conversation_id AS conversation_id,
                   coalesce(c.title, '已删除对话') AS conversation_title,
                   null AS score, toString(m.created_at) AS created_at
            ORDER BY m.created_at DESC LIMIT $limit
            """,
            user_id=self.settings.agent_user_id,
            conversation_id=conversation_id,
            limit=limit,
            database_=self.settings.neo4j_database,
        )
        return [dict(record) for record in result.records]

    def store_exchange(
        self,
        conversation_id: str,
        question: str,
        answer: str,
        memory_id: str,
        evidence: Iterable[EvidenceItem],
        knowledge_status: str,
        answer_mode: str,
    ) -> dict[str, str | None]:
        """Attach turns and evidence to a memory already persisted by Mem0."""
        user_turn_id = str(uuid4())
        assistant_turn_id = str(uuid4())
        unresolved_id = str(uuid4()) if knowledge_status == "unsupported" else None
        params = {
            "conversation_id": conversation_id,
            "user_id": self.settings.agent_user_id,
            "namespace": self.settings.agent_namespace,
            "user_turn_id": user_turn_id,
            "assistant_turn_id": assistant_turn_id,
            "memory_id": memory_id,
            "question": question,
            "answer": answer,
            "status": knowledge_status,
            "answer_mode": answer_mode,
        }
        self.driver.execute_query(
            """
            MATCH (c:AgentConversation {key: $conversation_id, user_id: $user_id})
            MATCH (m:AgentMemory {key: $memory_id, user_id: $user_id})
            OPTIONAL MATCH (c)-[:HAS_TURN]->(existing:AgentTurn)
            WITH c, m, count(existing) AS next_turn_index
            CREATE (q:AgentTurn {
              key: $user_turn_id, role: 'user', content: $question,
              conversation_id: $conversation_id, user_id: $user_id,
              namespace: $namespace, turn_index: next_turn_index,
              created_at: datetime()
            })
            CREATE (a:AgentTurn {
              key: $assistant_turn_id, role: 'assistant', content: $answer,
              knowledge_status: $status, conversation_id: $conversation_id,
              answer_mode: $answer_mode, user_id: $user_id,
              namespace: $namespace, turn_index: next_turn_index + 1,
              created_at: datetime()
            })
            MERGE (c)-[:HAS_TURN]->(q)
            MERGE (c)-[:HAS_TURN]->(a)
            MERGE (q)-[:ANSWERED_BY]->(a)
            MERGE (a)-[:CONSOLIDATED_AS]->(m)
            SET c.updated_at = datetime(),
                c.title = CASE WHEN c.title = '新对话'
                  THEN substring($question, 0, 28) ELSE c.title END,
                m.knowledge_status = $status,
                m.answer_mode = $answer_mode
            """,
            **params,
            database_=self.settings.neo4j_database,
        )

        evidence_rows = []
        entity_titles: set[str] = set()
        for item in evidence:
            evidence_id = str(uuid4())
            evidence_rows.append({
                "key": evidence_id,
                "kind": item.kind,
                "title": item.title,
                "snippet": item.snippet,
                "source_id": item.source_id,
                "entity_title": item.entity_title,
                "payload_json": json.dumps(item.payload, ensure_ascii=False),
            })
            if item.entity_title:
                entity_titles.add(item.entity_title)
        if evidence_rows:
            self.driver.execute_query(
                """
                MATCH (a:AgentTurn {key: $assistant_turn_id})
                MATCH (m:AgentMemory {key: $memory_id})
                UNWIND $rows AS row
                CREATE (e:AgentEvidence {
                  key: row.key, kind: row.kind, title: row.title,
                  snippet: row.snippet, source_id: row.source_id,
                  entity_title: row.entity_title, payload_json: row.payload_json,
                  namespace: $namespace, created_at: datetime()
                })
                MERGE (a)-[:SUPPORTED_BY]->(e)
                MERGE (m)-[:GROUNDED_IN]->(e)
                """,
                assistant_turn_id=assistant_turn_id,
                memory_id=memory_id,
                rows=evidence_rows,
                namespace=self.settings.agent_namespace,
                database_=self.settings.neo4j_database,
            )
        if entity_titles:
            self.driver.execute_query(
                """
                MATCH (m:AgentMemory {key: $memory_id})
                MATCH (entity:GraphRAGEntity {dataset: $dataset})
                WHERE entity.title IN $titles
                MERGE (m)-[:MENTIONS]->(entity)
                """,
                memory_id=memory_id,
                dataset=self.settings.dataset,
                titles=list(entity_titles),
                database_=self.settings.neo4j_database,
            )

        if unresolved_id:
            self.driver.execute_query(
                """
                MATCH (q:AgentTurn {key: $user_turn_id})
                MATCH (m:AgentMemory {key: $memory_id})
                CREATE (u:AgentQuestion:AgentMemoryItem {
                  key: $unresolved_id, text: $question, status: 'unresolved',
                  conversation_id: $conversation_id, user_id: $user_id,
                  namespace: $namespace, created_at: datetime()
                })
                MERGE (q)-[:RAISED]->(u)
                MERGE (m)-[:TRACKS]->(u)
                """,
                unresolved_id=unresolved_id,
                **params,
                database_=self.settings.neo4j_database,
            )
        return {
            "assistant_turn_id": assistant_turn_id,
            "memory_id": memory_id,
            "unresolved_question_id": unresolved_id,
        }

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete one conversation and only the memory it owns."""
        result = self.driver.execute_query(
            """
            MATCH (c:AgentConversation {key: $id, user_id: $user_id})
            OPTIONAL MATCH (c)-[:HAS_TURN]->(t:AgentTurn)
            OPTIONAL MATCH (t)-[:CONSOLIDATED_AS]->(m:AgentMemory)
            OPTIONAL MATCH (t)-[:SUPPORTED_BY]->(e:AgentEvidence)
            OPTIONAL MATCH (t)-[:RAISED]->(q:AgentQuestion)
            WITH c, collect(DISTINCT t) + collect(DISTINCT m) +
                 collect(DISTINCT e) + collect(DISTINCT q) AS owned
            FOREACH (node IN owned | DETACH DELETE node)
            DETACH DELETE c
            RETURN true AS deleted
            """,
            id=conversation_id,
            user_id=self.settings.agent_user_id,
            database_=self.settings.neo4j_database,
        )
        return bool(result.records and result.records[0]["deleted"])

    def reset_memory(self) -> int:
        """Delete all Agent nodes while preserving the imported GraphRAG graph."""
        result = self.driver.execute_query(
            """
            MATCH (n)
            WHERE any(label IN labels(n) WHERE label STARTS WITH 'Agent')
            WITH collect(n) AS nodes, count(n) AS deleted
            FOREACH (node IN nodes | DETACH DELETE node)
            RETURN deleted
            """,
            database_=self.settings.neo4j_database,
        )
        deleted = int(result.records[0]["deleted"])
        self.ensure_user()
        return deleted

    def stats(self) -> dict[str, int]:
        """Count knowledge and memory layers independently."""
        result = self.driver.execute_query(
            """
            CALL () {
              MATCH (e:GraphRAGEntity {dataset: $dataset}) RETURN count(e) AS knowledge_nodes
            }
            CALL () {
              MATCH ()-[r:GRAPHRAG_RELATIONSHIP {dataset: $dataset}]->() RETURN count(r) AS knowledge_edges
            }
            CALL () {
              MATCH (n) WHERE any(label IN labels(n) WHERE label STARTS WITH 'Agent')
              RETURN count(n) AS memory_nodes
            }
            CALL () {
              MATCH (a)-[r]->(b)
              WHERE any(label IN labels(a) WHERE label STARTS WITH 'Agent')
              RETURN count(r) AS memory_edges
            }
            RETURN knowledge_nodes, knowledge_edges, memory_nodes, memory_edges
            """,
            dataset=self.settings.dataset,
            database_=self.settings.neo4j_database,
        )
        return {key: int(value) for key, value in dict(result.records[0]).items()}

    def graph(self, limit: int = 300) -> dict[str, list[dict[str, Any]]]:
        """Return a bounded Agent graph plus directly linked knowledge entities."""
        node_result = self.driver.execute_query(
            """
            MATCH (n)
            WHERE any(label IN labels(n) WHERE label STARTS WITH 'Agent')
            RETURN elementId(n) AS id, labels(n) AS labels, properties(n) AS properties
            ORDER BY n.created_at DESC
            LIMIT $limit
            """,
            limit=limit,
            database_=self.settings.neo4j_database,
        )
        agent_ids = [record["id"] for record in node_result.records]
        if not agent_ids:
            return {"nodes": [], "edges": []}
        edge_result = self.driver.execute_query(
            """
            MATCH (a)-[r]->(b)
            WHERE elementId(a) IN $agent_ids
              AND (elementId(b) IN $agent_ids OR b:GraphRAGEntity)
            RETURN elementId(a) AS source, elementId(b) AS target,
                   type(r) AS type, properties(r) AS properties,
                   labels(b) AS target_labels, properties(b) AS target_properties
            LIMIT $edge_limit
            """,
            agent_ids=agent_ids,
            edge_limit=limit * 5,
            database_=self.settings.neo4j_database,
        )
        nodes: dict[str, dict[str, Any]] = {}
        for record in node_result.records:
            props = json_safe(dict(record["properties"]))
            props.pop("embedding", None)
            nodes[record["id"]] = {
                "id": record["id"],
                "labels": list(record["labels"]),
                "properties": props,
            }
        edges = []
        for record in edge_result.records:
            target = record["target"]
            if target not in nodes:
                props = json_safe(dict(record["target_properties"]))
                props.pop("embedding", None)
                nodes[target] = {
                    "id": target,
                    "labels": list(record["target_labels"]),
                    "properties": props,
                }
            edges.append({
                "source": record["source"],
                "target": target,
                "type": record["type"],
                "properties": json_safe(dict(record["properties"])),
            })
        return {"nodes": list(nodes.values()), "edges": edges}
