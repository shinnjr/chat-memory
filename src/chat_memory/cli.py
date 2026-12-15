"""CLI entrypoint for chat-memory."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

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


def _print_hits(hits: list[dict[str, Any]], as_json: bool) -> None:
    if as_json:
        print(json.dumps(hits, indent=2, ensure_ascii=False))
        return
    if not hits:
        print("No matches.")
        return
    for h in hits:
        ts = (h.get("timestamp") or "")[:16]
        cid = h["conversation_id"][:8]
        title = (h.get("title") or "(untitled)")[:44]
        app = h["source_app"]
        role = h["role"]
        step = h["step_index"]
        print(f"{ts:16s} | {app:15s} | {cid} | {role:11s} | step={step:<4d} | {title}")
        print(f"  {h['snippet'][:220]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Incremental SQLite FTS5 + trigram AI chat memory search.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Path to chat_memory.sqlite")
    parser.add_argument("--no-sync", action="store_true", help="Skip automatic incremental sync before querying")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument("--dir", action="append", type=Path, default=[], help="Extra markdown/JSONL directory to index")
    parser.add_argument("--claude-dir", type=Path, default=DEFAULT_CLAUDE_DIR, help="Claude Code projects directory")
    parser.add_argument("--goose-db", type=Path, default=DEFAULT_GOOSE_DB, help="Goose sessions.db path")

    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sync", help="Incrementally index chats, artifacts, and sessions")
    sub.add_parser("stats", help="Show archive coverage and storage statistics")

    p_search = sub.add_parser("search", help="BM25 word/phrase search across chats")
    p_search.add_argument("query", help="FTS5 query (supports AND, OR, NOT, \"exact phrase\")")
    p_search.add_argument("--all", dest="include_all", action="store_true", help="Include tool calls, outputs & thinking")
    p_search.add_argument("--role", help="Filter by role (user, assistant, artifact, checkpoint, summary, thinking, tool_call, tool_result)")
    p_search.add_argument("--app", help="Filter by source_app")
    p_search.add_argument("--since", help="ISO timestamp lower bound")
    p_search.add_argument("--until", help="ISO timestamp upper bound")
    p_search.add_argument("--top-level-only", action="store_true", help="Exclude subagent conversations")
    p_search.add_argument("--group-by-chat", action="store_true", help="At most one hit per conversation")
    p_search.add_argument("--limit", type=int, default=20)

    p_exact = sub.add_parser("exact", aliases=["substring"], help="Exact letter-by-letter substring search")
    p_exact.add_argument("literal", help="Exact literal substring to match")
    p_exact.add_argument("--all", dest="include_all", action="store_true", help="Include tool calls, outputs & thinking")
    p_exact.add_argument("--case-sensitive", action="store_true")
    p_exact.add_argument("--role")
    p_exact.add_argument("--app")
    p_exact.add_argument("--since")
    p_exact.add_argument("--until")
    p_exact.add_argument("--top-level-only", action="store_true")
    p_exact.add_argument("--group-by-chat", action="store_true")
    p_exact.add_argument("--limit", type=int, default=20)

    p_audits = sub.add_parser("audits", help="List or search saved markdown artifacts")
    p_audits.add_argument("query", nargs="?", default=None)
    p_audits.add_argument("--limit", type=int, default=40)

    p_show = sub.add_parser("show", help="Display events from a conversation ID or prefix")
    p_show.add_argument("conversation_id")
    p_show.add_argument("--include-tools", action="store_true")
    p_show.add_argument("--role")
    p_show.add_argument("--from-step", type=int)
    p_show.add_argument("--to-step", type=int)
    p_show.add_argument("--max-chars", type=int, default=1200, help="Per-event char cap (0 = uncapped)")

    args = parser.parse_args(argv)
    cfg = SyncConfig(
        db_path=args.db,
        antigravity_dirs=DEFAULT_ANTIGRAVITY_DIRS,
        goose_db=args.goose_db,
        claude_dir=args.claude_dir,
        extra_dirs=tuple(args.dir or ()),
    )

    if args.cmd == "sync":
        res = sync_all(cfg)
        print(json.dumps(res, indent=2))
        return 0

    if not args.no_sync:
        sync_all(cfg)

    con = open_db(cfg.db_path)
    try:
        if args.cmd == "stats":
            print(json.dumps(get_stats(con, cfg.db_path), indent=2))
            return 0
        if args.cmd == "search":
            hits = search_fts(
                con,
                args.query,
                include_all=args.include_all,
                role=args.role,
                app=args.app,
                since=args.since,
                until=args.until,
                top_level_only=args.top_level_only,
                group_by_chat=args.group_by_chat,
                limit=args.limit,
            )
            _print_hits(hits, args.json)
            return 0
        if args.cmd in ("exact", "substring"):
            hits = search_exact(
                con,
                args.literal,
                include_all=args.include_all,
                case_sensitive=args.case_sensitive,
                role=args.role,
                app=args.app,
                since=args.since,
                until=args.until,
                top_level_only=args.top_level_only,
                group_by_chat=args.group_by_chat,
                limit=args.limit,
            )
            _print_hits(hits, args.json)
            return 0
        if args.cmd == "audits":
            rows = list_audits(con, args.query, limit=args.limit)
            if args.json:
                print(json.dumps(rows, indent=2, ensure_ascii=False))
            else:
                for r in rows:
                    ts = (r.get("timestamp") or "")[:16]
                    name = r.get("name") or os.path.basename(r.get("file_path") or "")
                    print(f"{ts:16s} | {r['conversation_id'][:8]} | {name:42s} | {(r.get('title') or '')[:40]}")
                    if r.get("snippet"):
                        print(f"  {r['snippet'][:200]}")
            return 0
        if args.cmd == "show":
            res = show_conversation(
                con,
                args.conversation_id,
                include_tools=args.include_tools,
                role=args.role,
                from_step=args.from_step,
                to_step=args.to_step,
                max_chars=args.max_chars,
            )
            if args.json or not res.get("ok"):
                print(json.dumps(res, indent=2, ensure_ascii=False))
                return 0 if res.get("ok") else 1
            c = res["conversation"]
            print(f"=== {c['source_app']} | {c['conversation_id']} | {c['title']} ===")
            for ev in res["events"]:
                print(f"\n[{ev['role']} step={ev['step_index']} {ev['created_at'][:19]}]")
                print(ev["body"])
                if ev["truncated"]:
                    print("... (truncated; pass --max-chars 0 for full)")
            return 0
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
