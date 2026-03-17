"""Ingest conversations.json into SQLite database."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from claude_history.classify import auto_name, detect_language
from claude_history.db import (
    DEFAULT_DB_PATH,
    get_db,
    init_db,
    upsert_conversation,
    upsert_message,
    upsert_project,
    upsert_project_doc,
    upsert_user,
)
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


def _build_project_keywords(projects: list[dict]) -> dict[str, set[str]]:
    """Build keyword sets for each project from name, doc filenames, and doc content."""
    import re
    from collections import Counter

    result: dict[str, set[str]] = {}
    for proj in projects:
        keywords: set[str] = set()
        # Project name words (min 2 chars to catch short names)
        for word in re.split(r'\W+', proj["name"].lower()):
            if len(word) >= 2:
                keywords.add(word)

        for doc in proj.get("docs", []):
            # Doc filename words
            for word in re.split(r'[\W_]+', doc.get("filename", "").lower()):
                if len(word) >= 3:
                    keywords.add(word)
            # Top terms from doc content (first 3000 chars)
            content = doc.get("content", "")[:3000].lower()
            words = re.findall(r'[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{4,}', content)
            word_counts = Counter(words)
            for word, _ in word_counts.most_common(20):
                keywords.add(word)

        result[proj["uuid"]] = keywords
    return result


def match_conversation_to_project(
    corpus_text: str,
    project_keywords: dict[str, set[str]],
) -> str | None:
    """Match conversation to project by keyword overlap."""
    import re

    corpus_lower = corpus_text.lower()
    corpus_words = set(re.findall(r'[a-zA-ZąćęłńóśźżĄĆĘŁŃÓŚŹŻ]{2,}', corpus_lower))
    best_uuid: str | None = None
    best_overlap = 0

    for proj_uuid, keywords in project_keywords.items():
        overlap = len(corpus_words & keywords)
        if overlap >= 2 and overlap > best_overlap:
            best_overlap = overlap
            best_uuid = proj_uuid

    return best_uuid


async def ingest(data_dir: str, db_path: Path = DEFAULT_DB_PATH) -> None:
    data_path = Path(data_dir)
    conversations_file = data_path / "conversations.json"

    if not conversations_file.exists():
        print(f"Error: {conversations_file} not found")
        sys.exit(1)

    print(f"Loading {conversations_file}...")
    with open(conversations_file) as f:
        conversations = json.load(f)

    # Load users and projects if available
    users_file = data_path / "users.json"
    projects_file = data_path / "projects.json"

    users: list[dict] = []
    if users_file.exists():
        with open(users_file) as f:
            users = json.load(f)
        print(f"Found {len(users)} users")

    projects: list[dict] = []
    if projects_file.exists():
        with open(projects_file) as f:
            projects = json.load(f)
        print(f"Found {len(projects)} projects")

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

    # Build project keywords for matching
    project_keywords = _build_project_keywords(projects) if projects else {}

    # Delete old DB for clean re-ingest
    if db_path.exists():
        db_path.unlink()

    await init_db(db_path)
    db = await get_db(db_path)

    try:
        # Ingest users first (FK target for projects)
        for user in users:
            await upsert_user(
                db,
                uuid=user["uuid"],
                full_name=user.get("full_name"),
                email_address=user.get("email_address"),
            )

        # Ingest projects + docs (FK target for conversations)
        for proj in projects:
            creator_uuid = proj.get("creator", {}).get("uuid")
            await upsert_project(
                db,
                uuid=proj["uuid"],
                name=proj.get("name", ""),
                description=proj.get("description"),
                creator_uuid=creator_uuid,
                is_private=proj.get("is_private", False),
                prompt_template=proj.get("prompt_template"),
                created_at=proj.get("created_at", ""),
                updated_at=proj.get("updated_at", ""),
            )
            for doc in proj.get("docs", []):
                await upsert_project_doc(
                    db,
                    uuid=doc["uuid"],
                    project_uuid=proj["uuid"],
                    filename=doc.get("filename", ""),
                    content=doc.get("content", ""),
                    created_at=doc.get("created_at", ""),
                )

        if users:
            print(f"Ingested {len(users)} users")
        if projects:
            doc_total = sum(len(p.get("docs", [])) for p in projects)
            print(f"Ingested {len(projects)} projects with {doc_total} docs")

        # Ingest conversations
        empty_count = 0
        project_match_count = 0
        for i, pc in enumerate(parsed):
            if pc.is_empty:
                topic = "Empty"
                empty_count += 1
            else:
                topic = topic_by_index[i]

            # Heuristic project matching
            proj_uuid = match_conversation_to_project(pc.corpus_text, project_keywords) if project_keywords else None
            if proj_uuid:
                project_match_count += 1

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
                project_uuid=proj_uuid,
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
        if project_keywords:
            print(f"Matched {project_match_count} conversations to projects")

        # Print topic distribution
        rows = await db.execute_fetchall(
            "SELECT topic, COUNT(*) as cnt FROM conversations GROUP BY topic ORDER BY cnt DESC"
        )
        print("\nTopic distribution:")
        for row in rows:
            print(f"  {dict(row)['topic']}: {dict(row)['cnt']}")

        msg_count = await db.execute_fetchall("SELECT COUNT(*) as cnt FROM messages")
        print(f"\nTotal messages: {dict(msg_count[0])['cnt']}")

        # Print project assignment distribution
        if project_keywords:
            proj_rows = await db.execute_fetchall(
                """SELECT p.name, COUNT(c.uuid) as cnt
                FROM conversations c
                JOIN projects p ON p.uuid = c.project_uuid
                GROUP BY c.project_uuid
                ORDER BY cnt DESC"""
            )
            if proj_rows:
                print("\nProject assignments:")
                for row in proj_rows:
                    print(f"  {dict(row)['name']}: {dict(row)['cnt']}")

    finally:
        await db.close()


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m claude_history.ingest <data_directory>")
        sys.exit(1)
    asyncio.run(ingest(sys.argv[1]))


if __name__ == "__main__":
    main()
