"""MCP server for Claude conversation history search."""

from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP

from claude_history.db import (
    DEFAULT_DB_PATH,
    get_conversation,
    get_conversation_summary,
    get_db,
    list_conversations,
    list_topics,
    search_conversations,
)

mcp = FastMCP("claude-history")

_db = None


async def db():
    global _db
    if _db is None:
        _db = await get_db(DEFAULT_DB_PATH)
    return _db


@mcp.tool()
async def search_history(query: str, topic: str | None = None, limit: int = 10) -> str:
    """Search across all Claude conversation messages using full-text search.

    Args:
        query: Search query (supports FTS5 syntax: AND, OR, NOT, "phrases")
        topic: Optional topic filter (ERP/NAV, AI/ML, DevOps, Business/EVORA, Development, Hackathon, Personal, Other)
        limit: Max results (default 10)

    Returns matching conversations with text snippets showing where the match occurred.
    """
    conn = await db()
    results = await search_conversations(conn, query, topic, limit)
    if not results:
        return "No conversations found matching your query."
    return json.dumps(results, indent=2, ensure_ascii=False)


@mcp.tool()
async def get_conversation_messages(uuid: str, page: int = 1) -> str:
    """Get full conversation content with pagination (20 messages per page).

    Args:
        uuid: Conversation UUID
        page: Page number (default 1)

    Returns conversation metadata and messages for the requested page.
    """
    conn = await db()
    result = await get_conversation(conn, uuid, page)
    return json.dumps(result, indent=2, ensure_ascii=False)


@mcp.tool()
async def list_all_topics() -> str:
    """List all conversation topic categories with counts.

    Returns topic names, conversation counts, and total message counts.
    """
    conn = await db()
    results = await list_topics(conn)
    return json.dumps(results, indent=2, ensure_ascii=False)


@mcp.tool()
async def browse_conversations(
    topic: str | None = None, sort_by: str = "date", limit: int = 20
) -> str:
    """Browse conversations by topic and/or date.

    Args:
        topic: Optional topic filter
        sort_by: "date" (newest first) or "size" (largest first)
        limit: Max results (default 20)
    """
    conn = await db()
    results = await list_conversations(conn, topic, sort_by, limit)
    return json.dumps(results, indent=2, ensure_ascii=False)


@mcp.tool()
async def conversation_summary(uuid: str) -> str:
    """Get a quick overview of a conversation: stats, first and last human message.

    Args:
        uuid: Conversation UUID
    """
    conn = await db()
    result = await get_conversation_summary(conn, uuid)
    return json.dumps(result, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
