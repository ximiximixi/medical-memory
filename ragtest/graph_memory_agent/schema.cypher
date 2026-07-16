// Proposed schema for the graph-memory Agent.
// This file is documentation for the implementation phase and is not executed
// automatically by the current GraphRAG or Neo4j import scripts.

CREATE CONSTRAINT agent_user_key IF NOT EXISTS
FOR (n:AgentUser) REQUIRE n.key IS UNIQUE;

CREATE CONSTRAINT agent_conversation_key IF NOT EXISTS
FOR (n:AgentConversation) REQUIRE n.key IS UNIQUE;

CREATE CONSTRAINT agent_turn_key IF NOT EXISTS
FOR (n:AgentTurn) REQUIRE n.key IS UNIQUE;

CREATE CONSTRAINT agent_question_key IF NOT EXISTS
FOR (n:AgentQuestion) REQUIRE n.key IS UNIQUE;

CREATE CONSTRAINT agent_memory_key IF NOT EXISTS
FOR (n:AgentMemory) REQUIRE n.key IS UNIQUE;

CREATE CONSTRAINT agent_memory_entity_key IF NOT EXISTS
FOR (n:AgentMemoryEntity) REQUIRE n.key IS UNIQUE;

CREATE CONSTRAINT agent_claim_key IF NOT EXISTS
FOR (n:AgentClaim) REQUIRE n.key IS UNIQUE;

CREATE CONSTRAINT agent_evidence_key IF NOT EXISTS
FOR (n:AgentEvidence) REQUIRE n.key IS UNIQUE;

CREATE CONSTRAINT agent_feedback_key IF NOT EXISTS
FOR (n:AgentFeedback) REQUIRE n.key IS UNIQUE;

CREATE INDEX agent_turn_conversation IF NOT EXISTS
FOR (n:AgentTurn) ON (n.conversation_id);

CREATE INDEX agent_turn_order IF NOT EXISTS
FOR (n:AgentTurn) ON (n.turn_index);

CREATE INDEX agent_memory_user IF NOT EXISTS
FOR (n:AgentMemoryItem) ON (n.user_id);

CREATE INDEX agent_question_status IF NOT EXISTS
FOR (n:AgentQuestion) ON (n.status);

CREATE INDEX agent_claim_status IF NOT EXISTS
FOR (n:AgentClaim) ON (n.status);

CREATE VECTOR INDEX agent_memory_embedding IF NOT EXISTS
FOR (n:AgentMemoryItem) ON (n.embedding)
OPTIONS {indexConfig: {
  `vector.dimensions`: 1024,
  `vector.similarity_function`: 'cosine'
}};

CREATE FULLTEXT INDEX agent_memory_text IF NOT EXISTS
FOR (n:AgentMemoryItem)
ON EACH [n.text, n.canonical_name, n.statement];
