"""Secure local launcher that prompts for Neo4j credentials when needed."""

from __future__ import annotations

import getpass
import os
import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable


def verify_neo4j(uri: str, user: str, password: str) -> None:
    """Fail fast on invalid Neo4j connection details before Uvicorn starts."""
    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        driver.verify_connectivity()


def resolve_neo4j_password(project_root: Path) -> str:
    """Load or securely prompt for a verified Neo4j password."""
    load_dotenv(project_root / "ragtest" / ".env", override=False)
    load_dotenv(project_root / "ragtest" / "neo4j" / ".env", override=False)
    uri = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    configured = os.getenv("NEO4J_PASSWORD", "")

    if configured:
        try:
            verify_neo4j(uri, user, configured)
            return configured
        except AuthError:
            print("配置中的 Neo4j 密码无效，将改为安全交互输入。", file=sys.stderr)
            os.environ.pop("NEO4J_PASSWORD", None)
        except ServiceUnavailable as exc:
            raise SystemExit(f"无法连接 Neo4j：{uri}。请先确认服务已启动。") from exc

    if not sys.stdin.isatty():
        raise SystemExit("NEO4J_PASSWORD 未配置，且当前终端无法安全交互输入。")

    for attempt in range(1, 4):
        password = getpass.getpass(f"Neo4j password ({user}@{uri}): ")
        if not password:
            print("密码不能为空。", file=sys.stderr)
            continue
        try:
            verify_neo4j(uri, user, password)
            return password
        except AuthError:
            remaining = 3 - attempt
            suffix = f"，还可重试 {remaining} 次" if remaining else ""
            print(f"Neo4j 用户名或密码不正确{suffix}。", file=sys.stderr)
        except ServiceUnavailable as exc:
            raise SystemExit(f"无法连接 Neo4j：{uri}。请先确认服务已启动。") from exc

    raise SystemExit(
        "Neo4j 认证连续失败。请确认 Homebrew Neo4j 的用户和密码，"
        "或通过 NEO4J_USER/NEO4J_PASSWORD 提供正确凭据。"
    )


def main() -> None:
    """Launch the local web application."""
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    os.environ["NEO4J_PASSWORD"] = resolve_neo4j_password(project_root)
    uvicorn.run(
        "ragtest.graph_memory_agent.app:app",
        host=os.getenv("AGENT_HOST", "127.0.0.1"),
        port=int(os.getenv("AGENT_PORT", "8765")),
        reload=False,
    )


if __name__ == "__main__":
    main()
