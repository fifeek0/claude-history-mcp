"""Integration tests: verify topic coherence on real ingested data."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from tests.conftest import get_topics_for_uuids

# --- Cohorts of real conversation UUIDs ---

AI_ML_UUIDS = [
    "2992ba26-eb70-48f8-914d-1e5d7dbe2c55",  # Benchmarki wydajności modeli LLM
    "f04e26c3-aad5-45bc-a684-ecbb6600cd8f",  # Benchmarking lokalnych modeli AI
    "88d15dd7-1dab-4a98-841d-5b8059dde3ce",  # Brak wsparcia GPU Blackwell w PyTorch
    "7ea93a99-1e1a-481c-a66f-1ef97724fb9f",  # Budżetowa stacja do trenowania modeli AI
    "7a9252b4-2627-4d2b-80d3-ad44a7c5c2cc",  # Unified API for multiple coding models
]

PDF_MD_UUIDS = [
    "dc14a4f9-5fac-4df6-999a-f5d264f8808b",  # Eksport pliku markdown do PDF
    "cfabb30a-23a0-47b6-8e79-f26f2d26fed6",  # Konwersja MD do PDF w jednym stylu
    "b5898089-b943-4e7b-a32e-945a663e7162",  # Konwersja PDF do Excela
]

ERP_NAV_UUIDS = [
    "2c38c66e-9864-4d56-85fa-971651bd26d0",  # Dodawanie nowych pól do widoku faktury
    "3510e50b-09d5-4b93-af42-9306015ef7e4",  # OData integration with Microsoft Navision
    "b929f5f4-9144-45a5-a3bd-23ce77bd5555",  # EDI invoice format corrections
    "0f408795-8099-4396-89ed-7347298eee1e",  # Sprawdzenie wersji JPK w NAV
    "4b3ddee7-e3ad-4167-95ab-cafc13b071cc",  # Zmiana nazwy codeunit w Nav2016
    "62c35738-371a-4cfd-8c96-89a8df867c85",  # Architektura middleware API NAV↔BC
]

PERSONAL_UUIDS = [
    "170b8e1b-cc91-4f2b-a04b-093c08e62e6e",  # Gameplan BJJ
    "b340a865-8600-4694-a580-ad8a3eaedda1",  # Plan treningowy do biegu 5km
    "6265a497-4fc1-4be0-8bdd-2e641058370c",  # Reklamacja odkurzacza
    "a99c3636-79ef-4193-8e3b-dd1e5b6aacc3",  # Reklamacja wezwania do zapłaty
]


def _dominant_topic(topics: dict[str, str]) -> tuple[str, float]:
    """Return the most common topic and its share."""
    if not topics:
        return ("", 0.0)
    counter = Counter(topics.values())
    most_common_topic, count = counter.most_common(1)[0]
    return most_common_topic, count / len(topics)


@pytest.mark.asyncio
async def test_ai_ml_cohort_shares_topic(ingested_db: Path):
    topics = await get_topics_for_uuids(ingested_db, AI_ML_UUIDS)
    dominant, share = _dominant_topic(topics)
    assert share >= 0.60, (
        f"AI/ML cohort: only {share:.0%} share topic '{dominant}'. "
        f"Distribution: {dict(Counter(topics.values()))}"
    )


@pytest.mark.asyncio
async def test_pdf_md_cohort_shares_topic(ingested_db: Path):
    topics = await get_topics_for_uuids(ingested_db, PDF_MD_UUIDS)
    dominant, share = _dominant_topic(topics)
    assert share >= 0.60, (
        f"PDF/MD cohort: only {share:.0%} share topic '{dominant}'. "
        f"Distribution: {dict(Counter(topics.values()))}"
    )


@pytest.mark.asyncio
async def test_erp_nav_cohort_shares_topic(ingested_db: Path):
    topics = await get_topics_for_uuids(ingested_db, ERP_NAV_UUIDS)
    dominant, share = _dominant_topic(topics)
    assert share >= 0.60, (
        f"ERP/NAV cohort: only {share:.0%} share topic '{dominant}'. "
        f"Distribution: {dict(Counter(topics.values()))}"
    )


@pytest.mark.asyncio
async def test_personal_cohort_shares_topic(ingested_db: Path):
    topics = await get_topics_for_uuids(ingested_db, PERSONAL_UUIDS)
    dominant, share = _dominant_topic(topics)
    assert share >= 0.60, (
        f"Personal cohort: only {share:.0%} share topic '{dominant}'. "
        f"Distribution: {dict(Counter(topics.values()))}"
    )


@pytest.mark.asyncio
async def test_ai_and_erp_have_different_topics(ingested_db: Path):
    ai_topics = await get_topics_for_uuids(ingested_db, AI_ML_UUIDS)
    erp_topics = await get_topics_for_uuids(ingested_db, ERP_NAV_UUIDS)

    ai_dominant, _ = _dominant_topic(ai_topics)
    erp_dominant, _ = _dominant_topic(erp_topics)

    assert ai_dominant != erp_dominant, (
        f"AI/ML and ERP/NAV share the same dominant topic: '{ai_dominant}'"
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
