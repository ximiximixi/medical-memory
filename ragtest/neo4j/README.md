# GraphRAG → Neo4j

This directory contains an isolated, one-way import for the GraphRAG entity
and relationship tables.

It does not change GraphRAG's `settings.yaml`, Parquet output, LanceDB vector
indexes, cache, prompts, or query path. Existing GraphRAG searches continue to
use Parquet + LanceDB exactly as before.

## Graph model

- Entity nodes use the label `GraphRAGEntity`.
- Edges use the type `GRAPHRAG_RELATIONSHIP`.
- Every node and edge carries a `dataset` property.
- The unique node `key` is `<dataset>:<GraphRAG entity id>`.
- Imports use `MERGE`, so repeating the same command is idempotent.

The original GraphRAG IDs, titles, types, descriptions, weights, degrees, and
text-unit references are preserved as Neo4j properties.

## Validate without modifying Neo4j

Run from the repository root:

```bash
.venv/bin/python ragtest/neo4j/import_graph.py --dry-run
```

## Import

Pass the password through the environment so it is not stored in the script:

```bash
NEO4J_PASSWORD='your-password' \
  .venv/bin/python ragtest/neo4j/import_graph.py \
  --dataset medical-pilot
```

Connection defaults:

- URI: `bolt://127.0.0.1:7687`
- user: `neo4j`
- database: `neo4j`
- input: `ragtest/output`

These can be overridden with `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`,
`NEO4J_DATABASE`, or the corresponding command-line options.

## Inspect in Neo4j Browser

Count the isolated dataset:

```cypher
MATCH (n:GraphRAGEntity {dataset: 'medical-pilot'})
RETURN count(n) AS entities;
```

```cypher
MATCH ()-[r:GRAPHRAG_RELATIONSHIP {dataset: 'medical-pilot'}]->()
RETURN count(r) AS relationships;
```

Explore highly connected entities:

```cypher
MATCH (n:GraphRAGEntity {dataset: 'medical-pilot'})
RETURN n.title, n.type, n.degree
ORDER BY n.degree DESC
LIMIT 25;
```

Show a small neighborhood:

```cypher
MATCH path = (n:GraphRAGEntity {dataset: 'medical-pilot'})
             -[:GRAPHRAG_RELATIONSHIP]-(neighbor:GraphRAGEntity)
WHERE n.title = '百日咳'
RETURN path
LIMIT 50;
```

## Optional cleanup

This deletes only one imported namespace and does not touch unrelated Neo4j
data or GraphRAG files:

```cypher
MATCH (n:GraphRAGEntity {dataset: 'medical-pilot'})
DETACH DELETE n;
```
