"""Unit tests for the reranker."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta

from claude_history.rank import (
    _days_ago,
    _density_score,
    _name_match_score,
    _normalize_fts_rank,
    _recency_score,
    rerank,
)


class TestRecencyScore:
    def test_recent_gets_max(self):
        now = datetime.now(timezone.utc).isoformat()
        assert _recency_score(now) == 1.0

    def test_week_old(self):
        dt = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
        assert _recency_score(dt) == 1.0

    def test_month_old(self):
        dt = (datetime.now(timezone.utc) - timedelta(days=20)).isoformat()
        assert _recency_score(dt) == 0.5

    def test_old(self):
        dt = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
        assert _recency_score(dt) == 0.2

    def test_very_old(self):
        assert _recency_score("2020-01-01T00:00:00+00:00") == 0.0

    def test_empty_string(self):
        assert _recency_score("") == 0.0


class TestNameMatch:
    def test_exact_match(self):
        assert _name_match_score("API integration docs", "API") == 1.0

    def test_partial_match(self):
        score = _name_match_score("API integration docs", "API docs test")
        assert 0.5 <= score <= 0.8

    def test_no_match(self):
        assert _name_match_score("Python script", "API") == 0.0

    def test_fts_operators_ignored(self):
        assert _name_match_score("API integration", "API AND integration") == 1.0


class TestDensityScore:
    def test_high_density(self):
        assert _density_score(10000, 10) == 1.0

    def test_medium_density(self):
        assert _density_score(3000, 10) == 0.7

    def test_low_density(self):
        assert _density_score(1000, 10) == 0.3

    def test_zero_messages(self):
        assert _density_score(1000, 0) == 0.0


class TestNormalizeFtsRank:
    def test_best_rank(self):
        # Most negative = best
        assert _normalize_fts_rank(-10.0, [-10.0, -5.0, -1.0]) == 1.0

    def test_worst_rank(self):
        assert _normalize_fts_rank(-1.0, [-10.0, -5.0, -1.0]) == 0.0

    def test_single_result(self):
        assert _normalize_fts_rank(-5.0, [-5.0]) == 1.0


class TestRerank:
    def _make_result(self, name="test", fts_rank=-5.0, updated_at="2020-01-01T00:00:00Z",
                     total_chars=1000, message_count=10, project_uuid=None):
        return {
            "uuid": "test-uuid",
            "name": name,
            "fts_rank": fts_rank,
            "updated_at": updated_at,
            "created_at": updated_at,
            "total_chars": total_chars,
            "message_count": message_count,
            "project_uuid": project_uuid,
        }

    def test_empty_input(self):
        assert rerank([], "test") == []

    def test_name_match_boosted(self):
        now = "2020-01-01T00:00:00Z"
        results = [
            self._make_result(name="unrelated", fts_rank=-5.0, updated_at=now),
            self._make_result(name="API integration", fts_rank=-5.0, updated_at=now),
        ]
        ranked = rerank(results, "API")
        # With equal FTS ranks, name match should tip the balance
        assert ranked[0]["name"] == "API integration"

    def test_recency_boosted(self):
        recent = datetime.now(timezone.utc).isoformat()
        old = "2020-01-01T00:00:00Z"
        results = [
            self._make_result(name="old conv", fts_rank=-5.0, updated_at=old),
            self._make_result(name="new conv", fts_rank=-5.0, updated_at=recent),
        ]
        ranked = rerank(results, "test")
        assert ranked[0]["name"] == "new conv"

    def test_project_doc_boost(self):
        now = "2020-01-01T00:00:00Z"
        results = [
            self._make_result(name="no project", fts_rank=-5.0, updated_at=now, project_uuid=None),
            self._make_result(name="with project", fts_rank=-5.0, updated_at=now, project_uuid="proj-1"),
        ]
        ranked = rerank(results, "test", project_doc_project_uuids={"proj-1"})
        assert ranked[0]["name"] == "with project"

    def test_rerank_removes_internal_field(self):
        results = [self._make_result()]
        ranked = rerank(results, "test")
        assert "_rerank_score" not in ranked[0]
