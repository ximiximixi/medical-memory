"""FastAPI application for the graph-memory Agent."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .agent import GraphMemoryAgent
from .models import ChatRequest, ChatResponse, ConversationCreate, MemoryResetRequest
from .settings import Settings


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize the Agent once for the server process."""
    agent = GraphMemoryAgent(Settings.from_env())
    await agent.initialize()
    app.state.agent = agent
    try:
        yield
    finally:
        await agent.close()


app = FastAPI(
    title="Medical Graph Memory Agent",
    version="0.1.0",
    lifespan=lifespan,
)


def get_agent(request: Request) -> GraphMemoryAgent:
    """Retrieve the initialized application service."""
    return request.app.state.agent


@app.get("/api/health")
async def health(request: Request) -> dict:
    """Check Neo4j and loaded GraphRAG tables."""
    return await get_agent(request).health()


@app.get("/api/conversations")
async def list_conversations(request: Request) -> list[dict]:
    """List all conversations sharing the same Agent memory."""
    agent = get_agent(request)
    return await asyncio.to_thread(agent.memory.list_conversations)


@app.post("/api/conversations", status_code=201)
async def create_conversation(
    payload: ConversationCreate,
    request: Request,
) -> dict:
    """Create a conversation."""
    agent = get_agent(request)
    return await asyncio.to_thread(agent.memory.create_conversation, payload.title)


@app.get("/api/conversations/{conversation_id}/turns")
async def get_turns(conversation_id: str, request: Request) -> list[dict]:
    """Load one conversation."""
    agent = get_agent(request)
    if not await asyncio.to_thread(agent.memory.conversation_exists, conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return await asyncio.to_thread(agent.memory.get_turns, conversation_id)


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str, request: Request) -> dict:
    """Delete one conversation and its owned memories."""
    agent = get_agent(request)
    deleted = await agent.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": True}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    """Run one complete Agent turn."""
    try:
        return await get_agent(request).chat(
            payload.conversation_id,
            payload.message.strip(),
            payload.mode,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Agent request failed: {exc}"
        ) from exc


@app.get("/api/memory/stats")
async def memory_stats(request: Request) -> dict:
    """Count the read-only knowledge and writable memory layers."""
    agent = get_agent(request)
    return await asyncio.to_thread(agent.memory.stats)


@app.get("/api/memory/graph")
async def memory_graph(
    request: Request,
    limit: int = Query(default=300, ge=20, le=1000),
) -> dict:
    """Return graph data for the built-in visualizer."""
    agent = get_agent(request)
    return await asyncio.to_thread(agent.memory.graph, limit)


@app.post("/api/memory/reset")
async def reset_memory(payload: MemoryResetRequest, request: Request) -> dict:
    """Reset every conversation and Agent memory, never GraphRAG knowledge."""
    if not payload.confirm:
        raise HTTPException(status_code=400, detail="Explicit confirmation is required")
    agent = get_agent(request)
    deleted = await agent.reset_memory()
    return {"deleted_agent_nodes": deleted, "knowledge_graph_preserved": True}


settings_for_static = Settings.from_env()
app.mount(
    "/static", StaticFiles(directory=settings_for_static.static_dir), name="static"
)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """Serve the single-page UI."""
    return FileResponse(settings_for_static.static_dir / "index.html")
