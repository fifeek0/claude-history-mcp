"""Multi-factor reranker for search results."""

from __future__ import annotations

import re
from datetime import datetime, timezone


def _days_ago(date_str: str) -> float:
    """Return number of days since the given ISO date string."""
    if not date_str:
        return 365.0
    try:
        dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        return max(0, (now - dt).total_seconds() / 86400)
    except (ValueError, TypeError):
        return 365.0


def _recency_score(date_str: str) -> float:
    days = _days_ago(date_str)
    if days <= 7:
        return 1.0
    if days <= 30:
        return 0.5
    if days <= 90:
        return 0.2
    return 0.0


def _name_match_score(name: str, query: str) -> float:
    """Check if query terms appear in conversation name."""
    if not name or not query:
        return 0.0
    name_lower = name.lower()
    terms = re.split(r'\s+', query.lower().strip())
    # Filter out FTS operators
    terms = [t for t in terms if t not in ("and", "or", "not", "near")]
    if not terms:
        return 0.0
    matches = sum(1 for t in terms if t in name_lower)
    return matches / len(terms)


def _density_score(total_chars: int, message_count: int) -> float:
    """Message density as proxy for quality."""
    if not message_count or message_count == 0:
        return 0.0
    density = total_chars / message_count
    # Normalize: typical good conversations have 200-1000 chars/msg
    if density >= 500:
        return 1.0
    if density >= 200:
        return 0.7
    if density >= 50:
        return 0.3
    return 0.1


def _normalize_fts_rank(fts_rank: float, all_ranks: list[float]) -> float:
    """Normalize FTS5 rank to 0-1 range. FTS5 ranks are negative (closer to 0 = better)."""
    if not all_ranks:
        return 0.0
    min_r = min(all_ranks)
    max_r = max(all_ranks)
    if min_r == max_r:
        return 1.0
    # FTS5 rank: more negative = better match
    return (max_r - fts_rank) / (max_r - min_r)


def rerank(
    results: list[dict],
    query: str,
    project_doc_project_uuids: set[str] | None = None,
) -> list[dict]:
    """Re-rank FTS5 results using multiple signals.

    Args:
        results: Search results with fts_rank, name, created_at, etc.
        query: Original search query.
        project_doc_project_uuids: Set of project UUIDs whose docs matched the query.
    """
    if not results:
        return results

    all_ranks = [r.get("fts_rank", 0.0) for r in results]
    doc_projects = project_doc_project_uuids or set()

    for r in results:
        fts = _normalize_fts_rank(r.get("fts_rank", 0.0), all_ranks)
        recency = _recency_score(r.get("updated_at") or r.get("created_at", ""))
        name_match = _name_match_score(r.get("name", ""), query)
        density = _density_score(r.get("total_chars", 0), r.get("message_count", 0))
        project_doc = 1.0 if r.get("project_uuid") in doc_projects else 0.0

        r["_rerank_score"] = (
            fts * 0.5
            + recency * 0.2
            + name_match * 0.15
            + density * 0.05
            + project_doc * 0.1
        )

    results.sort(key=lambda r: r["_rerank_score"], reverse=True)

    # Clean up internal field
    for r in results:
        del r["_rerank_score"]

    return results
