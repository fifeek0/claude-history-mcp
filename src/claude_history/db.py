"""SQLite + FTS5 access layer for conversation history."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import aiosqlite

DEFAULT_DB_PATH = Path(__file__).parent.parent.parent / "history.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    uuid TEXT PRIMARY KEY,
    name TEXT,
    topic TEXT,
    tags TEXT,
    language TEXT,
    message_count INTEGER,
    total_chars INTEGER,
    created_at TEXT,
    updated_at TEXT,
    project_name TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    uuid TEXT PRIMARY KEY,
    conversation_uuid TEXT REFERENCES conversations(uuid),
    sender TEXT,
    text TEXT,
    position INTEGER,
    created_at TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    text,
    content=messages,
    content_rowid=rowid,
    tokenize='unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS conversations_fts USING fts5(
    name,
    content=conversations,
    content_rowid=rowid,
    tokenize='unicode61'
);
"""

TRIGGERS = """
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, text) VALUES (new.rowid, new.text);
END;

CREATE TRIGGER IF NOT EXISTS conversations_ai AFTER INSERT ON conversations BEGIN
    INSERT INTO conversations_fts(rowid, name) VALUES (new.rowid, new.name);
END;
"""


async def get_db(db_path: Path = DEFAULT_DB_PATH) -> aiosqlite.Connection:
    db = await aiosqlite.connect(str(db_path))
    db.row_factory = aiosqlite.Row
    await db.execute("PRAGMA journal_mode=WAL")
    return db


async def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    db = await aiosqlite.connect(str(db_path))
    try:
        await db.executescript(SCHEMA)
        await db.executescript(TRIGGERS)
        await db.commit()
    finally:
        await db.close()


async def upsert_conversation(
    db: aiosqlite.Connection,
    *,
    uuid: str,
    name: str,
    topic: str,
    tags: list[str],
    language: str,
    message_count: int,
    total_chars: int,
    created_at: str,
    updated_at: str,
    project_name: str | None,
) -> None:
    await db.execute(
        """INSERT OR REPLACE INTO conversations
        (uuid, name, topic, tags, language, message_count, total_chars, created_at, updated_at, project_name)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (uuid, name, topic, json.dumps(tags), language, message_count,
         total_chars, created_at, updated_at, project_name),
    )


async def upsert_message(
    db: aiosqlite.Connection,
    *,
    uuid: str,
    conversation_uuid: str,
    sender: str,
    text: str,
    position: int,
    created_at: str,
) -> None:
    await db.execute(
        """INSERT OR REPLACE INTO messages
        (uuid, conversation_uuid, sender, text, position, created_at)
        VALUES (?, ?, ?, ?, ?, ?)""",
        (uuid, conversation_uuid, sender, text, position, created_at),
    )


async def search_conversations(
    db: aiosqlite.Connection,
    query: str,
    topic: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Full-text search across messages, returning matching conversations with snippets."""
    topic_filter = ""
    params: list[Any] = [query]
    if topic:
        topic_filter = "AND c.topic = ?"
        params.append(topic)
    params.append(limit)

    rows = await db.execute_fetchall(
        f"""
        SELECT DISTINCT
            c.uuid, c.name, c.topic, c.message_count, c.total_chars,
            c.created_at, c.language,
            snippet(messages_fts, 0, '>>>', '<<<', '...', 40) as snippet
        FROM messages_fts
        JOIN messages m ON m.rowid = messages_fts.rowid
        JOIN conversations c ON c.uuid = m.conversation_uuid
        WHERE messages_fts MATCH ?
        {topic_filter}
        ORDER BY rank
        LIMIT ?
        """,
        params,
    )
    return [dict(r) for r in rows]


async def get_conversation(
    db: aiosqlite.Connection,
    uuid: str,
    page: int = 1,
    page_size: int = 20,
) -> dict[str, Any]:
    """Get conversation metadata + paginated messages."""
    conv = await db.execute_fetchall(
        "SELECT * FROM conversations WHERE uuid = ?", (uuid,)
    )
    if not conv:
        return {"error": "Conversation not found"}

    conv_dict = dict(conv[0])
    offset = (page - 1) * page_size

    messages = await db.execute_fetchall(
        """SELECT uuid, sender, text, position, created_at
        FROM messages WHERE conversation_uuid = ?
        ORDER BY position
        LIMIT ? OFFSET ?""",
        (uuid, page_size, offset),
    )

    total_pages = (conv_dict["message_count"] + page_size - 1) // page_size
    conv_dict["messages"] = [dict(m) for m in messages]
    conv_dict["page"] = page
    conv_dict["total_pages"] = total_pages
    return conv_dict


async def list_topics(db: aiosqlite.Connection) -> list[dict[str, Any]]:
    rows = await db.execute_fetchall(
        """SELECT topic, COUNT(*) as count, SUM(message_count) as total_messages
        FROM conversations
        WHERE topic != 'Empty'
        GROUP BY topic
        ORDER BY count DESC"""
    )
    return [dict(r) for r in rows]


async def list_conversations(
    db: aiosqlite.Connection,
    topic: str | None = None,
    sort_by: str = "date",
    limit: int = 20,
) -> list[dict[str, Any]]:
    where = "WHERE topic != 'Empty'"
    params: list[Any] = []
    if topic:
        where += " AND topic = ?"
        params.append(topic)

    order = "updated_at DESC" if sort_by == "date" else "total_chars DESC"
    params.append(limit)

    rows = await db.execute_fetchall(
        f"""SELECT uuid, name, topic, message_count, total_chars,
            created_at, updated_at, language
        FROM conversations
        {where}
        ORDER BY {order}
        LIMIT ?""",
        params,
    )
    return [dict(r) for r in rows]


async def get_conversation_summary(
    db: aiosqlite.Connection, uuid: str
) -> dict[str, Any]:
    conv = await db.execute_fetchall(
        "SELECT * FROM conversations WHERE uuid = ?", (uuid,)
    )
    if not conv:
        return {"error": "Conversation not found"}

    conv_dict = dict(conv[0])

    first_human = await db.execute_fetchall(
        """SELECT text FROM messages
        WHERE conversation_uuid = ? AND sender = 'human'
        ORDER BY position LIMIT 1""",
        (uuid,),
    )
    last_human = await db.execute_fetchall(
        """SELECT text FROM messages
        WHERE conversation_uuid = ? AND sender = 'human'
        ORDER BY position DESC LIMIT 1""",
        (uuid,),
    )

    conv_dict["first_human_message"] = (
        dict(first_human[0])["text"][:500] if first_human else None
    )
    conv_dict["last_human_message"] = (
        dict(last_human[0])["text"][:500] if last_human else None
    )
    return conv_dict
