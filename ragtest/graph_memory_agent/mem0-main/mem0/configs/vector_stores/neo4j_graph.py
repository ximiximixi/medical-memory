from typing import Any, Dict

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Neo4jGraphConfig(BaseModel):
    """Configuration for the Neo4j-backed Mem0 vector store."""

    collection_name: str = Field("agent_memory", description="Logical Mem0 collection")
    embedding_model_dims: int = Field(1024, description="Embedding dimensions")
    uri: str = Field("bolt://127.0.0.1:7687", description="Neo4j Bolt URI")
    user: str = Field("neo4j", description="Neo4j user")
    password: str = Field(..., description="Neo4j password")
    database: str = Field("neo4j", description="Neo4j database")
    namespace: str = Field("medical-agent-v1", description="Agent memory namespace")
    dataset: str = Field("medical-pilot", description="Linked GraphRAG dataset")
    vector_index_name: str = Field("agent_memory_embedding", description="Neo4j vector index")
    fulltext_index_name: str = Field("agent_memory_text", description="Neo4j full-text index")

    @model_validator(mode="before")
    @classmethod
    def validate_extra_fields(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        allowed_fields = set(cls.model_fields)
        extra_fields = set(values) - allowed_fields
        if extra_fields:
            raise ValueError(f"Extra fields not allowed: {', '.join(sorted(extra_fields))}")
        return values

    model_config = ConfigDict(arbitrary_types_allowed=True)
