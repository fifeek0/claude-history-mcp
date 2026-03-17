# claude-history

MCP server for searching and browsing Claude conversation history. Ingests exported conversations into SQLite with FTS5 full-text search and automatic topic clustering via TF-IDF + KMeans.

## Features

- **Full-text search** across all conversation messages (FTS5 with `AND`, `OR`, `NOT`, phrase support)
- **Dynamic topic discovery** — clusters conversations into topics using TF-IDF + KMeans
- **Language detection** — heuristic Polish/English detection
- **Paginated browsing** — by topic, date, or size
- **Conversation summaries** — quick overview with first/last human message

## MCP Tools

| Tool | Description |
|------|-------------|
| `search_history` | Full-text search with optional topic filter |
| `list_all_topics` | List topic categories with counts |
| `browse_conversations` | Browse by topic, date, or size |
| `get_conversation_messages` | Get full conversation with pagination |
| `conversation_summary` | Quick stats and first/last message |

## Setup

```bash
# Install
uv pip install -e .

# Ingest conversations
uv run python -m claude_history.ingest <path-to-data-directory>

# Run MCP server
uv run python -m claude_history
```

The data directory should contain a `conversations.json` file (Claude export format).

## Testing

```bash
# Install with test dependencies
uv pip install -e ".[test]"

# Run tests
uv run pytest tests/ -v
```

### Test structure

- `tests/test_classify.py` — language detection and auto-naming
- `tests/test_topics_unit.py` — topic clustering unit tests
- `tests/test_topics_integration.py` — cohort coherence tests on real data

### Known issues

- **ERP/NAV cohort splits across topics** — Polish stop words ("na", "mam", "nie") dominate TF-IDF features, causing ERP conversations to scatter. Adding Polish stop words to the vectorizer is a planned follow-up.

## Architecture

```
src/claude_history/
  __main__.py    # Entry point (MCP stdio transport)
  server.py      # MCP tool definitions
  db.py          # SQLite + FTS5 access layer
  ingest.py      # JSON → SQLite ingestion with topic discovery
  classify.py    # Language detection, auto-naming
  topics.py      # TF-IDF + KMeans topic clustering
```
