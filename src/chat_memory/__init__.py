"""Incremental SQLite FTS5 + trigram archive of AI coding conversations."""

from .indexer import (
    DEFAULT_ANTIGRAVITY_DIRS,
    DEFAULT_CLAUDE_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_GOOSE_DB,
    SyncConfig,
    get_stats,
    list_audits,
    open_db,
    search_exact,
    search_fts,
    show_conversation,
    sync_all,
)

__all__ = [
    "DEFAULT_ANTIGRAVITY_DIRS",
    "DEFAULT_CLAUDE_DIR",
    "DEFAULT_DB_PATH",
    "DEFAULT_GOOSE_DB",
    "SyncConfig",
    "get_stats",
    "list_audits",
    "open_db",
    "search_exact",
    "search_fts",
    "show_conversation",
    "sync_all",
]
