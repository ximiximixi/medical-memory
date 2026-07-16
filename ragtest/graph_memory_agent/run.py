"""Secure local launcher that prompts for Neo4j credentials when needed."""

from __future__ import annotations

import getpass
import os
import sys
from pathlib import Path

import uvicorn


def main() -> None:
    """Launch the local web application."""
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    if not os.getenv("NEO4J_PASSWORD"):
        os.environ["NEO4J_PASSWORD"] = getpass.getpass("Neo4j password: ")
    uvicorn.run(
        "ragtest.graph_memory_agent.app:app",
        host=os.getenv("AGENT_HOST", "127.0.0.1"),
        port=int(os.getenv("AGENT_PORT", "8765")),
        reload=False,
    )


if __name__ == "__main__":
    main()
