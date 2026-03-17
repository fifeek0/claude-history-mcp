"""Shared fixtures for claude-history tests."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

import pytest
import pytest_asyncio

from claude_history.db import get_db, init_db
from claude_history.ingest import ingest


DATA_DIR = str(Path(__file__).parent.parent.parent / "data-2026-03-17-10-18-09-batch-0000")


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="session")
async def ingested_db(tmp_path_factory):
    """Run ingest once and return the DB path."""
    db_dir = tmp_path_factory.mktemp("db")
    db_path = db_dir / "test_history.db"
    await ingest(DATA_DIR, db_path=db_path)
    return db_path


async def get_topics_for_uuids(db_path: Path, uuids: list[str]) -> dict[str, str]:
    """Return {uuid: topic} for given conversation UUIDs."""
    db = await get_db(db_path)
    try:
        placeholders = ",".join("?" for _ in uuids)
        rows = await db.execute_fetchall(
            f"SELECT uuid, topic FROM conversations WHERE uuid IN ({placeholders})",
            uuids,
        )
        return {dict(r)["uuid"]: dict(r)["topic"] for r in rows}
    finally:
        await db.close()
