"""Ingest conversations.json into SQLite database."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from claude_history.classify import auto_name, classify_topic, detect_language
from claude_history.db import DEFAULT_DB_PATH, get_db, init_db, upsert_conversation, upsert_message


def extract_text(content_blocks: list[dict]) -> str:
    """Extract text from message content blocks."""
    parts = []
    for block in content_blocks:
        if block.get("type") == "text" and block.get("text"):
            parts.append(block["text"])
    return "\n".join(parts)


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

    # Delete old DB for clean re-ingest
    if db_path.exists():
        db_path.unlink()

    await init_db(db_path)
    db = await get_db(db_path)

    try:
        empty_count = 0
        for conv in conversations:
            uuid = conv["uuid"]
            chat_messages = conv.get("chat_messages", [])

            # Extract all text for classification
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

            # Determine if empty
            if total_chars == 0:
                topic = "Empty"
                language = "en"
                name = conv.get("name") or "Empty conversation"
                empty_count += 1
            else:
                topic = classify_topic(combined_text)
                language = detect_language(combined_text)
                name = conv.get("name") or auto_name(first_human_text) if first_human_text else "Untitled"
                if not conv.get("name") and first_human_text:
                    name = auto_name(first_human_text)
                elif conv.get("name"):
                    name = conv["name"]
                else:
                    name = "Untitled"

            await upsert_conversation(
                db,
                uuid=uuid,
                name=name,
                topic=topic,
                tags=[],
                language=language,
                message_count=len(chat_messages),
                total_chars=total_chars,
                created_at=conv.get("created_at", ""),
                updated_at=conv.get("updated_at", ""),
                project_name=None,
            )

            # Insert messages
            for pos, msg in enumerate(chat_messages):
                text = extract_text(msg.get("content", []))
                await upsert_message(
                    db,
                    uuid=msg["uuid"],
                    conversation_uuid=uuid,
                    sender=msg.get("sender", "unknown"),
                    text=text,
                    position=pos,
                    created_at=msg.get("created_at", ""),
                )

        await db.commit()
        content_convs = len(conversations) - empty_count
        print(f"Ingested {len(conversations)} conversations ({content_convs} with content, {empty_count} empty)")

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
