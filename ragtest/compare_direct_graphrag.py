#!/usr/bin/env python3
# Copyright (c) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Compare a direct LLM answer with a GraphRAG local-search answer.

The same question is sent to the configured completion model twice:

1. directly, without retrieval or a completion cache;
2. through GraphRAG local search, which retrieves evidence first and then
   calls the configured completion model.

GraphRAG's actual in-context evidence is printed after both answers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import graphrag.api as graphrag_api
import pandas as pd
from graphrag.config.load_config import load_config
from graphrag.data_model.data_reader import DataReader
from graphrag_llm.completion import create_completion
from graphrag_storage import create_storage
from graphrag_storage.tables.table_provider_factory import create_table_provider

# This is a Chinese-language CLI, and printing is its intended output mechanism.
# ruff: noqa: RUF001, T201


DEFAULT_QUESTION = "百日咳的典型症状、传播方式和常用治疗药物是什么？"
DIRECT_SYSTEM_PROMPT = (
    "你是一名严谨的中文医疗知识助手。直接使用模型自身知识回答问题，"
    "不要假装使用了外部资料；如果不确定，请明确说明。回答仅供知识参考，"
    "不能替代医生诊断。"
)

EVIDENCE_COLUMNS: dict[str, list[str]] = {
    "reports": ["id", "title", "summary", "content", "rank", "weight"],
    "entities": ["id", "entity", "title", "type", "description", "number"],
    "relationships": [
        "id",
        "source",
        "target",
        "description",
        "weight",
        "rank",
    ],
    "sources": ["id", "text", "title", "document_ids"],
    "claims": ["id", "subject", "object", "type", "description", "status"],
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="使用真实 API 对比直接问答和 GraphRAG 检索增强问答。"
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=DEFAULT_QUESTION,
        help=f"要比较的问题（默认：{DEFAULT_QUESTION}）",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="GraphRAG 项目目录，默认是脚本所在的 ragtest 目录。",
    )
    parser.add_argument(
        "--community-level",
        type=int,
        default=2,
        help="GraphRAG local search 使用的社区层级（默认：2）。",
    )
    parser.add_argument(
        "--response-type",
        default="简洁的中文要点",
        help="GraphRAG 回答格式描述。",
    )
    parser.add_argument(
        "--evidence-limit",
        type=int,
        default=5,
        help="每类最多输出多少条实际检索证据；0 表示全部（默认：5）。",
    )
    parser.add_argument(
        "--evidence-chars",
        type=int,
        default=500,
        help="每个证据字段最多输出的字符数（默认：500）。",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="输出机器可读 JSON，而不是便于阅读的 Markdown。",
    )
    return parser.parse_args()


async def load_index(config: Any) -> dict[str, pd.DataFrame | None]:
    """Load the index tables needed by GraphRAG local search."""
    storage = create_storage(config.output_storage)
    table_provider = create_table_provider(config.table_provider, storage=storage)
    reader = DataReader(table_provider)

    tables: dict[str, pd.DataFrame | None] = {}
    for name in (
        "communities",
        "community_reports",
        "text_units",
        "relationships",
        "entities",
    ):
        tables[name] = await getattr(reader, name)()

    tables["covariates"] = (
        await reader.covariates() if await table_provider.has("covariates") else None
    )
    return tables


def usage_dict(response: Any) -> dict[str, int] | None:
    """Extract token usage from a completion response when the API provides it."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    return {
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
    }


async def ask_direct(config: Any, question: str) -> dict[str, Any]:
    """Call the configured completion API directly, with no retrieval or cache."""
    model_config = config.get_completion_model_config(
        config.local_search.completion_model_id
    )
    # Deliberately omit a cache: every script invocation performs a real API call.
    model = create_completion(model_config, cache=None)

    started = time.perf_counter()
    response = await model.completion_async(
        messages=[
            {"role": "system", "content": DIRECT_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        temperature=0,
        stream=False,
    )
    return {
        "answer": response.content,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "usage": usage_dict(response),
    }


async def ask_graphrag(
    config: Any,
    tables: dict[str, pd.DataFrame | None],
    question: str,
    community_level: int,
    response_type: str,
) -> tuple[dict[str, Any], Any]:
    """Run GraphRAG local search, including its real completion API call."""
    started = time.perf_counter()
    answer, context_data = await graphrag_api.local_search(
        config=config,
        entities=tables["entities"],
        communities=tables["communities"],
        community_reports=tables["community_reports"],
        text_units=tables["text_units"],
        relationships=tables["relationships"],
        covariates=tables["covariates"],
        community_level=community_level,
        response_type=response_type,
        query=question,
        verbose=False,
    )
    result = {
        "answer": str(answer),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    return result, context_data


def clean_value(value: Any, max_chars: int) -> Any:
    """Convert evidence values into readable, JSON-safe values."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple, set)):
        value = [clean_value(item, max_chars) for item in value]
    elif isinstance(value, dict):
        value = {str(k): clean_value(v, max_chars) for k, v in value.items()}
    elif not isinstance(value, (str, int, float, bool)):
        value = str(value)
    if isinstance(value, str) and max_chars > 0 and len(value) > max_chars:
        return value[:max_chars].rstrip() + "…"
    return value


def select_evidence_columns(name: str, frame: pd.DataFrame) -> list[str]:
    """Select concise, useful columns while preserving unknown table schemas."""
    preferred = EVIDENCE_COLUMNS.get(name.lower(), [])
    selected = [column for column in preferred if column in frame.columns]
    if not selected:
        selected = [column for column in frame.columns if column != "in_context"][:6]
    return selected


def serialize_evidence(
    context_data: Any, limit: int, max_chars: int
) -> dict[str, dict[str, Any]]:
    """Keep only evidence that GraphRAG actually placed in the model context."""
    if not isinstance(context_data, dict):
        return {
            "context": {
                "retrieved_count": 1,
                "in_context_count": 1,
                "rows": [{"content": clean_value(context_data, max_chars)}],
            }
        }

    evidence: dict[str, dict[str, Any]] = {}
    for raw_name, value in context_data.items():
        name = str(raw_name)
        if not isinstance(value, pd.DataFrame):
            evidence[name] = {
                "retrieved_count": 1,
                "in_context_count": 1,
                "rows": [{"content": clean_value(value, max_chars)}],
            }
            continue

        frame = value.copy()
        retrieved_count = len(frame)
        if "in_context" in frame.columns:
            in_context = frame[frame["in_context"].fillna(False).astype(bool)]
        else:
            in_context = frame
        in_context_count = len(in_context)
        shown = in_context if limit == 0 else in_context.head(limit)
        columns = select_evidence_columns(name, shown)
        rows = [
            {
                column: clean_value(row[column], max_chars)
                for column in columns
                if column in row
            }
            for _, row in shown.iterrows()
        ]
        evidence[name] = {
            "retrieved_count": retrieved_count,
            "in_context_count": in_context_count,
            "shown_count": len(rows),
            "rows": rows,
        }
    return evidence


def print_markdown(result: dict[str, Any]) -> None:
    """Print a human-readable comparison."""
    print(f"# 问题\n\n{result['question']}\n")

    direct = result["direct"]
    print("# 直接调用真实 API\n")
    print(direct["answer"])
    print(f"\n耗时：{direct['elapsed_seconds']:.3f} 秒")
    if direct.get("usage"):
        usage = direct["usage"]
        print(
            "Token："
            f"输入 {usage['prompt_tokens']} / 输出 {usage['completion_tokens']} / "
            f"合计 {usage['total_tokens']}"
        )

    graphrag = result["graphrag"]
    print("\n# GraphRAG + 真实 API\n")
    print(graphrag["answer"])
    print(f"\n耗时：{graphrag['elapsed_seconds']:.3f} 秒")

    print("\n# GraphRAG 实际检索证据")
    for name, table in result["evidence"].items():
        print(
            f"\n## {name} "
            f"（检索 {table['retrieved_count']}，进入上下文 "
            f"{table['in_context_count']}，展示 {len(table['rows'])}）"
        )
        if not table["rows"]:
            print("\n无进入模型上下文的证据。")
            continue
        for index, row in enumerate(table["rows"], start=1):
            print(f"\n### {index}")
            for key, value in row.items():
                rendered = json.dumps(value, ensure_ascii=False) if not isinstance(value, str) else value
                print(f"- {key}: {rendered}")


async def async_main(args: argparse.Namespace) -> dict[str, Any]:
    """Execute both real calls and collect the comparison."""
    root = args.root.expanduser().resolve()
    config = load_config(root_dir=root)
    tables = await load_index(config)

    direct = await ask_direct(config, args.question)
    graphrag, context_data = await ask_graphrag(
        config,
        tables,
        args.question,
        args.community_level,
        args.response_type,
    )
    evidence = serialize_evidence(
        context_data,
        limit=args.evidence_limit,
        max_chars=args.evidence_chars,
    )
    return {
        "question": args.question,
        "direct": direct,
        "graphrag": graphrag,
        "evidence": evidence,
    }


def main() -> None:
    """Run the comparison script."""
    args = parse_args()
    result = asyncio.run(async_main(args))
    if args.json_output:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_markdown(result)


if __name__ == "__main__":
    main()
