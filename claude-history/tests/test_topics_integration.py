"""Integration tests: verify topic coherence on synthetic ingested data."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from tests.conftest import (
    COHORT_A_UUIDS,
    COHORT_B_UUIDS,
    COHORT_C_UUIDS,
    COHORT_D_UUIDS,
    get_topics_for_uuids,
)


def _dominant_topic(topics: dict[str, str]) -> tuple[str, float]:
    """Return the most common topic and its share."""
    if not topics:
        return ("", 0.0)
    counter = Counter(topics.values())
    most_common_topic, count = counter.most_common(1)[0]
    return most_common_topic, count / len(topics)


@pytest.mark.asyncio
async def test_cohort_a_shares_topic(ingested_db: Path):
    topics = await get_topics_for_uuids(ingested_db, COHORT_A_UUIDS)
    dominant, share = _dominant_topic(topics)
    assert share >= 0.60, (
        f"Cohort A: only {share:.0%} share topic '{dominant}'. "
        f"Distribution: {dict(Counter(topics.values()))}"
    )


@pytest.mark.asyncio
async def test_cohort_b_shares_topic(ingested_db: Path):
    topics = await get_topics_for_uuids(ingested_db, COHORT_B_UUIDS)
    dominant, share = _dominant_topic(topics)
    assert share >= 0.60, (
        f"Cohort B: only {share:.0%} share topic '{dominant}'. "
        f"Distribution: {dict(Counter(topics.values()))}"
    )


@pytest.mark.asyncio
async def test_cohort_c_shares_topic(ingested_db: Path):
    topics = await get_topics_for_uuids(ingested_db, COHORT_C_UUIDS)
    dominant, share = _dominant_topic(topics)
    assert share >= 0.50, (
        f"Cohort C: only {share:.0%} share topic '{dominant}'. "
        f"Distribution: {dict(Counter(topics.values()))}"
    )


@pytest.mark.asyncio
async def test_cohort_d_shares_topic(ingested_db: Path):
    topics = await get_topics_for_uuids(ingested_db, COHORT_D_UUIDS)
    dominant, share = _dominant_topic(topics)
    assert share >= 0.60, (
        f"Cohort D: only {share:.0%} share topic '{dominant}'. "
        f"Distribution: {dict(Counter(topics.values()))}"
    )


@pytest.mark.asyncio
async def test_cohorts_a_and_c_have_different_topics(ingested_db: Path):
    topics_a = await get_topics_for_uuids(ingested_db, COHORT_A_UUIDS)
    topics_c = await get_topics_for_uuids(ingested_db, COHORT_C_UUIDS)

    dominant_a, _ = _dominant_topic(topics_a)
    dominant_c, _ = _dominant_topic(topics_c)

    assert dominant_a != dominant_c, (
        f"Cohorts A and C share the same dominant topic: '{dominant_a}'"
    )


@pytest.mark.asyncio
async def test_empty_conversations_get_empty_topic(ingested_db: Path):
    """Conversations with no messages should have topic 'Empty'."""
    from claude_history.db import get_db

    db = await get_db(ingested_db)
    try:
        rows = await db.execute_fetchall(
            "SELECT uuid, topic FROM conversations WHERE total_chars = 0"
        )
        for row in rows:
            r = dict(row)
            assert r["topic"] == "Empty", (
                f"Empty conversation {r['uuid']} has topic '{r['topic']}' instead of 'Empty'"
            )
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_topic_count_reasonable(ingested_db: Path):
    """Total number of topics should be between 3 and 8."""
    from claude_history.db import get_db

    db = await get_db(ingested_db)
    try:
        rows = await db.execute_fetchall(
            "SELECT DISTINCT topic FROM conversations WHERE topic != 'Empty'"
        )
        topic_count = len(rows)
        assert 3 <= topic_count <= 8, (
            f"Expected 3-8 topics, got {topic_count}: "
            f"{[dict(r)['topic'] for r in rows]}"
        )
    finally:
        await db.close()


# --- Project & user ingestion tests ---


@pytest.mark.asyncio
async def test_users_ingested(ingested_db: Path):
    """Users should be ingested from users.json."""
    from claude_history.db import get_db

    db = await get_db(ingested_db)
    try:
        rows = await db.execute_fetchall("SELECT * FROM users")
        assert len(rows) >= 1, "Expected at least 1 user"
        user = dict(rows[0])
        assert user["full_name"] is not None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_projects_ingested(ingested_db: Path):
    """All 4 projects should be ingested."""
    from claude_history.db import list_projects, get_db

    db = await get_db(ingested_db)
    try:
        projects = await list_projects(db)
        assert len(projects) == 4, f"Expected 4 projects, got {len(projects)}"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_project_docs_ingested(ingested_db: Path):
    """Project docs should be ingested and searchable."""
    from claude_history.db import search_project_docs, get_db

    db = await get_db(ingested_db)
    try:
        # Find a project with docs and search for a term from its filename
        rows = await db.execute_fetchall(
            "SELECT pd.filename FROM project_docs pd LIMIT 1"
        )
        assert rows, "Expected at least one project doc"
        filename = dict(rows[0])["filename"]
        term = filename.split(".")[0].split("_")[0]
        results = await search_project_docs(db, term)
        assert len(results) > 0, f"Expected project docs matching '{term}'"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_some_conversations_matched_to_projects(ingested_db: Path):
    """At least one project should have conversations matched to it."""
    from claude_history.db import get_db

    db = await get_db(ingested_db)
    try:
        rows = await db.execute_fetchall(
            "SELECT project_uuid, COUNT(*) as cnt "
            "FROM conversations WHERE project_uuid IS NOT NULL "
            "GROUP BY project_uuid"
        )
        assert len(rows) >= 1, "Expected at least one project with matched conversations"
        assert any(dict(r)["cnt"] >= 2 for r in rows), (
            "Expected at least one project with >= 2 matched conversations"
        )
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_project_doc_counts(ingested_db: Path):
    """Verify doc counts per project."""
    from claude_history.db import list_projects, get_db

    db = await get_db(ingested_db)
    try:
        projects = await list_projects(db)
        total_docs = sum(p["doc_count"] for p in projects)
        assert total_docs >= 1, "Expected at least some docs across projects"
        assert any(p["doc_count"] == 0 for p in projects), (
            "Expected at least one project with 0 docs"
        )
        assert any(p["doc_count"] > 1 for p in projects), (
            "Expected at least one project with >1 doc"
        )
    finally:
        await db.close()
