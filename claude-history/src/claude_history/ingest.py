"""Ingest conversations.json into SQLite database."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from claude_history.classify import auto_name, detect_language
from claude_history.db import DEFAULT_DB_PATH, get_db, init_db, upsert_conversation, upsert_message
from claude_history.topics import discover_topics


def extract_text(content_blocks: list[dict]) -> str:
    """Extract text from message content blocks."""
    parts = []
    for block in content_blocks:
        if block.get("type") == "text" and block.get("text"):
            parts.append(block["text"])
    return "\n".join(parts)


@dataclass
class ParsedConversation:
    uuid: str
    name: str
    language: str
    message_count: int
    total_chars: int
    created_at: str
    updated_at: str
    first_human_text: str
    chat_messages: list[dict]
    corpus_text: str  # for topic discovery
    is_empty: bool


async def ingest(data_dir: str, db_path: Path = DEFAULT_DB_PATH) -> None:
    data_path = Path(data_dir)
    conversations_file = data_path / "conversations.json"

    if not conversations_file.exists():
        print(f"Error: {conversations_file} not found")
        sys.exit(1)

    print(f"Loading {conversations_file}...")
    with open(conversations_file) as f:
        conversations = json.load(f)

    print(f"Found {len(conversations)} conversations")

    # --- Pass 1: Parse all conversations, build corpus ---
    parsed: list[ParsedConversation] = []
    corpus: list[str] = []  # only non-empty conversations
    corpus_indices: list[int] = []  # maps corpus index -> parsed index

    for conv in conversations:
        uuid = conv["uuid"]
        chat_messages = conv.get("chat_messages", [])

        all_texts = []
        first_human_text = ""
        for msg in chat_messages:
            text = extract_text(msg.get("content", []))
            if text:
                all_texts.append(text)
                if not first_human_text and msg.get("sender") == "human":
                    first_human_text = text

        combined_text = "\n".join(all_texts)
        total_chars = len(combined_text)
        is_empty = total_chars == 0

        if is_empty:
            language = "en"
            name = conv.get("name") or "Empty conversation"
        else:
            language = detect_language(combined_text)
            if conv.get("name"):
                name = conv["name"]
            elif first_human_text:
                name = auto_name(first_human_text)
            else:
                name = "Untitled"

        # Build corpus string for topic discovery
        corpus_text = " ".join(filter(None, [
            name,
            first_human_text[:500] if first_human_text else "",
        ]))

        pc = ParsedConversation(
            uuid=uuid,
            name=name,
            language=language,
            message_count=len(chat_messages),
            total_chars=total_chars,
            created_at=conv.get("created_at", ""),
            updated_at=conv.get("updated_at", ""),
            first_human_text=first_human_text,
            chat_messages=chat_messages,
            corpus_text=corpus_text,
            is_empty=is_empty,
        )
        parsed.append(pc)

        if not is_empty:
            corpus.append(corpus_text)
            corpus_indices.append(len(parsed) - 1)

    # --- Pass 2: Discover topics and write to DB ---
    print(f"Discovering topics from {len(corpus)} non-empty conversations...")
    topic_model = discover_topics(corpus)
    print(f"Found {len(topic_model.topic_names)} topics: {', '.join(topic_model.topic_names)}")

    # Map topic labels back to parsed conversations
    topic_by_index: dict[int, str] = {}
    for corpus_idx, parsed_idx in enumerate(corpus_indices):
        topic_by_index[parsed_idx] = topic_model.labels[corpus_idx]

    # Delete old DB for clean re-ingest
    if db_path.exists():
        db_path.unlink()

    await init_db(db_path)
    db = await get_db(db_path)

    try:
        empty_count = 0
        for i, pc in enumerate(parsed):
            if pc.is_empty:
                topic = "Empty"
                empty_count += 1
            else:
                topic = topic_by_index[i]

            await upsert_conversation(
                db,
                uuid=pc.uuid,
                name=pc.name,
                topic=topic,
                tags=[],
                language=pc.language,
                message_count=pc.message_count,
                total_chars=pc.total_chars,
                created_at=pc.created_at,
                updated_at=pc.updated_at,
                project_name=None,
            )

            # Insert messages
            for pos, msg in enumerate(pc.chat_messages):
                text = extract_text(msg.get("content", []))
                await upsert_message(
                    db,
                    uuid=msg["uuid"],
                    conversation_uuid=pc.uuid,
                    sender=msg.get("sender", "unknown"),
                    text=text,
                    position=pos,
                    created_at=msg.get("created_at", ""),
                )

        await db.commit()
        content_convs = len(parsed) - empty_count
        print(f"Ingested {len(parsed)} conversations ({content_convs} with content, {empty_count} empty)")

        # Print topic distribution
        rows = await db.execute_fetchall(
            "SELECT topic, COUNT(*) as cnt FROM conversations GROUP BY topic ORDER BY cnt DESC"
        )
        print("\nTopic distribution:")
        for row in rows:
            print(f"  {dict(row)['topic']}: {dict(row)['cnt']}")

        msg_count = await db.execute_fetchall("SELECT COUNT(*) as cnt FROM messages")
        print(f"\nTotal messages: {dict(msg_count[0])['cnt']}")

    finally:
        await db.close()


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m claude_history.ingest <data_directory>")
        sys.exit(1)
    asyncio.run(ingest(sys.argv[1]))


if __name__ == "__main__":
    main()
