#!/usr/bin/env python3
# Copyright (c) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Import GraphRAG entity and relationship Parquet tables into Neo4j.

This integration is intentionally one-way: it only reads GraphRAG output and
writes an isolated set of Neo4j labels. GraphRAG continues to query its
existing Parquet and LanceDB stores.
"""

from __future__ import annotations

import argparse
import getpass
import math
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import pandas as pd
from neo4j import GraphDatabase

# This is a command-line import utility; status output is intentional.
# ruff: noqa: T201


ENTITY_LABEL = "GraphRAGEntity"
RELATIONSHIP_TYPE = "GRAPHRAG_RELATIONSHIP"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Import GraphRAG entities and relationships into isolated Neo4j labels."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=project_root / "output",
        help="Directory containing entities.parquet and relationships.parquet.",
    )
    parser.add_argument(
        "--uri",
        default=os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687"),
        help="Neo4j Bolt URI (default: NEO4J_URI or bolt://127.0.0.1:7687).",
    )
    parser.add_argument(
        "--user",
        default=os.getenv("NEO4J_USER", "neo4j"),
        help="Neo4j user (default: NEO4J_USER or neo4j).",
    )
    parser.add_argument(
        "--password",
        default=os.getenv("NEO4J_PASSWORD"),
        help="Neo4j password (prefer NEO4J_PASSWORD to avoid shell history).",
    )
    parser.add_argument(
        "--database",
        default=os.getenv("NEO4J_DATABASE", "neo4j"),
        help="Neo4j database (default: NEO4J_DATABASE or neo4j).",
    )
    parser.add_argument(
        "--dataset",
        default="medical-pilot",
        help="Namespace used to isolate this graph from future imports.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Rows per Neo4j transaction (default: 500).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and summarize Parquet data without connecting to Neo4j.",
    )
    return parser.parse_args()


def batched(rows: list[dict[str, Any]], size: int) -> Iterator[list[dict[str, Any]]]:
    """Yield fixed-size batches."""
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def clean_value(value: Any) -> Any:
    """Convert pandas/numpy values into Neo4j-supported property values."""
    if value is None:
        return None
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except ValueError:
            pass
    if isinstance(value, float) and math.isnan(value):
        return None
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, dict)):
        return [clean_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def clean_properties(row: pd.Series, columns: list[str]) -> dict[str, Any]:
    """Build a Neo4j property map while dropping null values."""
    properties = {column: clean_value(row[column]) for column in columns}
    return {key: value for key, value in properties.items() if value is not None}


def read_and_validate(
    input_dir: Path, dataset: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read Parquet tables and prepare validated import rows."""
    entities_path = input_dir / "entities.parquet"
    relationships_path = input_dir / "relationships.parquet"
    for path in (entities_path, relationships_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required GraphRAG table not found: {path}")

    entities = pd.read_parquet(entities_path)
    relationships = pd.read_parquet(relationships_path)

    required_entity_columns = {"id", "title", "type", "description"}
    required_relationship_columns = {
        "id",
        "source",
        "target",
        "description",
        "weight",
    }
    missing_entity_columns = required_entity_columns - set(entities.columns)
    missing_relationship_columns = required_relationship_columns - set(
        relationships.columns
    )
    if missing_entity_columns:
        raise ValueError(
            f"entities.parquet is missing columns: {sorted(missing_entity_columns)}"
        )
    if missing_relationship_columns:
        raise ValueError(
            "relationships.parquet is missing columns: "
            f"{sorted(missing_relationship_columns)}"
        )
    if entities["id"].duplicated().any():
        raise ValueError("entities.parquet contains duplicate ids")
    if entities["title"].duplicated().any():
        raise ValueError("entities.parquet contains duplicate titles")
    if relationships["id"].duplicated().any():
        raise ValueError("relationships.parquet contains duplicate ids")

    entity_id_by_title = dict(
        zip(entities["title"].astype(str), entities["id"].astype(str), strict=True)
    )
    unmatched_sources = sorted(
        set(relationships["source"].astype(str)) - set(entity_id_by_title)
    )
    unmatched_targets = sorted(
        set(relationships["target"].astype(str)) - set(entity_id_by_title)
    )
    if unmatched_sources or unmatched_targets:
        raise ValueError(
            "Relationship endpoints are missing from entities.parquet: "
            f"sources={unmatched_sources[:5]}, targets={unmatched_targets[:5]}"
        )

    entity_property_columns = [
        column
        for column in (
            "id",
            "human_readable_id",
            "title",
            "type",
            "description",
            "text_unit_ids",
            "frequency",
            "degree",
        )
        if column in entities.columns
    ]
    entity_rows: list[dict[str, Any]] = []
    for _, row in entities.iterrows():
        entity_id = str(row["id"])
        properties = clean_properties(row, entity_property_columns)
        properties.update({"key": f"{dataset}:{entity_id}", "dataset": dataset})
        entity_rows.append({"key": properties["key"], "properties": properties})

    relationship_property_columns = [
        column
        for column in (
            "id",
            "human_readable_id",
            "source",
            "target",
            "description",
            "weight",
            "combined_degree",
            "text_unit_ids",
        )
        if column in relationships.columns
    ]
    relationship_rows: list[dict[str, Any]] = []
    for _, row in relationships.iterrows():
        relationship_id = str(row["id"])
        source_id = entity_id_by_title[str(row["source"])]
        target_id = entity_id_by_title[str(row["target"])]
        properties = clean_properties(row, relationship_property_columns)
        properties.update(
            {"key": f"{dataset}:{relationship_id}", "dataset": dataset}
        )
        relationship_rows.append(
            {
                "key": properties["key"],
                "source_key": f"{dataset}:{source_id}",
                "target_key": f"{dataset}:{target_id}",
                "properties": properties,
            }
        )

    return entity_rows, relationship_rows


def create_schema(driver: Any, database: str) -> None:
    """Create only schema objects owned by this isolated integration."""
    driver.execute_query(
        "CREATE CONSTRAINT graphrag_entity_key IF NOT EXISTS "
        "FOR (entity:GraphRAGEntity) REQUIRE entity.key IS UNIQUE",
        database_=database,
    )
    driver.execute_query(
        "CREATE INDEX graphrag_entity_dataset IF NOT EXISTS "
        "FOR (entity:GraphRAGEntity) ON (entity.dataset)",
        database_=database,
    )


def import_entities(
    driver: Any, database: str, rows: list[dict[str, Any]], batch_size: int
) -> int:
    """Idempotently merge entity nodes."""
    imported = 0
    query = """
    UNWIND $rows AS row
    MERGE (entity:GraphRAGEntity {key: row.key})
    SET entity += row.properties,
        entity.imported_at = datetime()
    RETURN count(entity) AS imported
    """
    for batch in batched(rows, batch_size):
        result = driver.execute_query(query, rows=batch, database_=database)
        imported += int(result.records[0]["imported"])
    return imported


def import_relationships(
    driver: Any, database: str, rows: list[dict[str, Any]], batch_size: int
) -> int:
    """Idempotently merge relationships between imported entity nodes."""
    imported = 0
    query = """
    UNWIND $rows AS row
    MATCH (source:GraphRAGEntity {key: row.source_key})
    MATCH (target:GraphRAGEntity {key: row.target_key})
    MERGE (source)-[relationship:GRAPHRAG_RELATIONSHIP {key: row.key}]->(target)
    SET relationship += row.properties,
        relationship.imported_at = datetime()
    RETURN count(relationship) AS imported
    """
    for batch in batched(rows, batch_size):
        result = driver.execute_query(query, rows=batch, database_=database)
        imported += int(result.records[0]["imported"])
    return imported


def verify_import(driver: Any, database: str, dataset: str) -> dict[str, int]:
    """Count this dataset without touching other Neo4j data."""
    result = driver.execute_query(
        """
        MATCH (entity:GraphRAGEntity {dataset: $dataset})
        WITH count(entity) AS entities
        OPTIONAL MATCH ()-[relationship:GRAPHRAG_RELATIONSHIP {dataset: $dataset}]->()
        RETURN entities, count(relationship) AS relationships
        """,
        dataset=dataset,
        database_=database,
    )
    record = result.records[0]
    return {
        "entities": int(record["entities"]),
        "relationships": int(record["relationships"]),
    }


def main() -> None:
    """Validate, import, and verify the graph."""
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero")

    entity_rows, relationship_rows = read_and_validate(
        args.input_dir.expanduser().resolve(), args.dataset
    )
    print(
        f"Validated dataset={args.dataset!r}: "
        f"entities={len(entity_rows)}, relationships={len(relationship_rows)}"
    )
    if args.dry_run:
        print("Dry run complete; Neo4j was not contacted or modified.")
        return

    password = args.password or getpass.getpass("Neo4j password: ")
    with GraphDatabase.driver(args.uri, auth=(args.user, password)) as driver:
        driver.verify_connectivity()
        create_schema(driver, args.database)
        imported_entities = import_entities(
            driver, args.database, entity_rows, args.batch_size
        )
        imported_relationships = import_relationships(
            driver, args.database, relationship_rows, args.batch_size
        )
        counts = verify_import(driver, args.database, args.dataset)

    if counts["entities"] != len(entity_rows):
        raise RuntimeError(
            f"Entity verification failed: expected {len(entity_rows)}, "
            f"found {counts['entities']}"
        )
    if counts["relationships"] != len(relationship_rows):
        raise RuntimeError(
            f"Relationship verification failed: expected {len(relationship_rows)}, "
            f"found {counts['relationships']}"
        )
    print(
        "Import complete: "
        f"merged_entities={imported_entities}, "
        f"merged_relationships={imported_relationships}, "
        f"verified_entities={counts['entities']}, "
        f"verified_relationships={counts['relationships']}"
    )


if __name__ == "__main__":
    main()
