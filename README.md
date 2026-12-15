# chat-memory

Incremental SQLite FTS5 + trigram full-text and exact-substring search archive for every past AI coding conversation and markdown artifact.

Zero external dependencies (Python 3.11+ stdlib + built-in SQLite FTS5). Warm incremental syncs finish in under a second by tracking `(file_path, mtime_ns, size_bytes, byte_offset)`.

## Supported sources

- **Antigravity IDE & CLI**: `~/.gemini/antigravity` and `~/.gemini/antigravity-cli` (transcripts, markdown artifacts, and summary metadata).
- **Claude Code**: `~/.claude/projects/**/*.jsonl` session logs.
- **Goose**: `~/.local/share/goose/sessions/sessions.db` sessions and messages.
- **Any Markdown / JSONL directory**: Pass `--dir /path/to/notes` to index additional project logs or research notes.

## How indexing works

```mermaid
flowchart LR
  AG["Antigravity / Claude Code / Goose JSONL"] --> TAIL["Byte-Offset Tailer (only appended newlines)"]
  MD["Markdown Artifacts & Notes"] --> HASH["mtime + size Diff"]
  TAIL --> SQL["SQLite WAL Archive (events + FTS5)"]
  HASH --> SQL
  SQL --> FTS["prose_fts + all_fts (BM25 Word Search)"]
  SQL --> TRI["prose_trigram_fts (Exact Mid-Word Substrings)"]
```

- **Safe on live chats:** Partial trailing lines without a newline are left unindexed until the active turn flushes.
- **Zero false negatives:** `exact` uses the SQLite FTS5 `trigram` tokenizer for 3+ character substrings and falls back cleanly for 1-2 character needles.

## Quickstart

```bash
git clone https://github.com/shinnjr/chat-memory.git
cd chat-memory
pip install -e .
```

Run an incremental sync and search:

```bash
# Sync everything once
chat-memory sync

# Word / phrase BM25 search across prose and artifacts
chat-memory search "sqlite AND trigram"

# Exact character-for-character substring search (including inside tool logs)
chat-memory exact "ataWidget" --all

# List or search saved markdown artifacts
chat-memory audits

# Inspect one conversation by ID prefix
chat-memory show aaaa1111 --max-chars 0

# Show coverage and DB size
chat-memory stats
```

Override the default database path (`~/.local/share/chat-memory/chat_memory.sqlite`) with `--db` or `CHAT_MEMORY_DB`.

## Verification

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## License

All Rights Reserved (Source-Available, View-Only). See [LICENSE](LICENSE).
