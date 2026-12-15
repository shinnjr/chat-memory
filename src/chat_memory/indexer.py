"""Incremental full-text and exact-substring archive across AI coding sessions."""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(
    os.environ.get(
        "CHAT_MEMORY_DB",
        Path.home() / ".local" / "share" / "chat-memory" / "chat_memory.sqlite",
    )
)
DEFAULT_ANTIGRAVITY_DIRS: tuple[tuple[str, Path], ...] = (
    ("antigravity", Path.home() / ".gemini" / "antigravity"),
    ("antigravity-cli", Path.home() / ".gemini" / "antigravity-cli"),
)
DEFAULT_GOOSE_DB = Path.home() / ".local" / "share" / "goose" / "sessions" / "sessions.db"
DEFAULT_CLAUDE_DIR = Path.home() / ".claude" / "projects"

SCHEMA_VERSION = 1

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA temp_store=MEMORY;
PRAGMA busy_timeout=15000;

CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    source_app TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    preview TEXT NOT NULL DEFAULT '',
    parent_id TEXT NOT NULL DEFAULT '',
    step_count INTEGER NOT NULL DEFAULT 0,
    last_modified_time TEXT NOT NULL DEFAULT '',
    workspace_uris TEXT NOT NULL DEFAULT '',
    has_full_transcript INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (source_app, conversation_id)
);

CREATE INDEX IF NOT EXISTS idx_conversations_mod
    ON conversations(last_modified_time DESC);

CREATE TABLE IF NOT EXISTS ingest_state (
    source_key TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    source_app TEXT NOT NULL,
    conversation_id TEXT NOT NULL DEFAULT '',
    mtime_ns INTEGER NOT NULL DEFAULT 0,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    byte_offset INTEGER NOT NULL DEFAULT 0,
    last_row_id INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_app TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    channel TEXT NOT NULL,
    role TEXT NOT NULL,
    step_index INTEGER NOT NULL DEFAULT -1,
    created_at TEXT NOT NULL DEFAULT '',
    file_path TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_conv_step
    ON events(source_app, conversation_id, step_index, id);
CREATE INDEX IF NOT EXISTS idx_events_file
    ON events(file_path);
CREATE INDEX IF NOT EXISTS idx_events_channel_role
    ON events(channel, role);

CREATE VIRTUAL TABLE IF NOT EXISTS all_fts USING fts5(
    body,
    content='events',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE VIRTUAL TABLE IF NOT EXISTS prose_fts USING fts5(
    body,
    tokenize='unicode61 remove_diacritics 2'
);

CREATE VIRTUAL TABLE IF NOT EXISTS prose_trigram_fts USING fts5(
    body,
    tokenize='trigram'
);

CREATE TRIGGER IF NOT EXISTS trg_events_ai AFTER INSERT ON events BEGIN
    INSERT INTO all_fts(rowid, body) VALUES (new.id, new.body);
END;

CREATE TRIGGER IF NOT EXISTS trg_events_ad AFTER DELETE ON events BEGIN
    INSERT INTO all_fts(all_fts, rowid, body) VALUES ('delete', old.id, old.body);
END;

CREATE TRIGGER IF NOT EXISTS trg_events_prose_ai AFTER INSERT ON events
WHEN new.channel = 'prose' BEGIN
    INSERT INTO prose_fts(rowid, body) VALUES (new.id, new.body);
    INSERT INTO prose_trigram_fts(rowid, body) VALUES (new.id, new.body);
END;

CREATE TRIGGER IF NOT EXISTS trg_events_prose_ad AFTER DELETE ON events
WHEN old.channel = 'prose' BEGIN
    DELETE FROM prose_fts WHERE rowid = old.id;
    DELETE FROM prose_trigram_fts WHERE rowid = old.id;
END;
"""


@dataclass
class SyncConfig:
    db_path: Path = DEFAULT_DB_PATH
    antigravity_dirs: tuple[tuple[str, Path], ...] = DEFAULT_ANTIGRAVITY_DIRS
    goose_db: Path | None = DEFAULT_GOOSE_DB
    claude_dir: Path | None = DEFAULT_CLAUDE_DIR
    extra_dirs: tuple[Path, ...] = ()


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def open_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=30.0)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA_SQL)
    con.execute(
        "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
        (str(SCHEMA_VERSION),),
    )
    con.commit()
    return con


def _parse_transcript_line(
    raw_line: str,
    source_app: str,
    cid: str,
    file_path_str: str,
) -> list[tuple[str, str, str, str, int, str, str, str]]:
    """Extract (source_app, cid, channel, role, step_idx, created_at, file_path, body) rows."""
    s = raw_line.strip()
    if not s:
        return []
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return [(source_app, cid, "tools", "raw_line", -1, "", file_path_str, s)]

    step_idx = obj.get("step_index")
    if not isinstance(step_idx, int):
        step_idx = -1
    created_at = str(obj.get("created_at") or obj.get("timestamp") or "")
    ev_type = str(obj.get("type") or "").upper()
    source = str(obj.get("source") or "").upper()
    content = obj.get("content")
    thinking = obj.get("thinking")
    tool_calls = obj.get("tool_calls")
    error_val = obj.get("error")

    rows: list[tuple[str, str, str, str, int, str, str, str]] = []

    if ev_type == "USER_INPUT" or source == "USER_EXPLICIT":
        if content:
            rows.append((source_app, cid, "prose", "user", step_idx, created_at, file_path_str, str(content)))
    elif ev_type == "PLANNER_RESPONSE":
        if content:
            rows.append((source_app, cid, "prose", "assistant", step_idx, created_at, file_path_str, str(content)))
        if thinking:
            rows.append((source_app, cid, "thinking", "thinking", step_idx, created_at, file_path_str, str(thinking)))
        if tool_calls:
            tc_str = json.dumps(tool_calls, ensure_ascii=False)
            rows.append((source_app, cid, "tools", "tool_call", step_idx, created_at, file_path_str, tc_str))
    elif ev_type == "CHECKPOINT":
        if content:
            rows.append((source_app, cid, "prose", "checkpoint", step_idx, created_at, file_path_str, str(content)))
    elif ev_type == "GENERIC":
        if content:
            rows.append((source_app, cid, "tools", "tool_result", step_idx, created_at, file_path_str, str(content)))
        if thinking:
            rows.append((source_app, cid, "thinking", "thinking", step_idx, created_at, file_path_str, str(thinking)))
    elif ev_type == "SYSTEM_MESSAGE":
        if content:
            rows.append((source_app, cid, "tools", "system", step_idx, created_at, file_path_str, str(content)))
    else:
        role = (ev_type or source or "unknown").lower()
        body = str(content) if content else s
        rows.append((source_app, cid, "tools", role, step_idx, created_at, file_path_str, body))

    if error_val:
        err_str = error_val if isinstance(error_val, str) else json.dumps(error_val, ensure_ascii=False)
        rows.append((source_app, cid, "tools", "error", step_idx, created_at, file_path_str, err_str))

    return rows


def _parse_claude_jsonl_line(
    raw_line: str,
    cid: str,
    file_path_str: str,
    step_hint: int,
) -> list[tuple[str, str, str, str, int, str, str, str]]:
    """Parse one line from a Claude Code ~/.claude/projects/<proj>/<session>.jsonl transcript."""
    s = raw_line.strip()
    if not s:
        return []
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return []

    ev_type = str(obj.get("type") or "").lower()
    created_at = str(obj.get("timestamp") or "")
    msg = obj.get("message")
    if not isinstance(msg, dict) or ev_type not in {"user", "assistant"}:
        return []

    raw_content = msg.get("content")
    rows: list[tuple[str, str, str, str, int, str, str, str]] = []
    if isinstance(raw_content, str):
        txt = raw_content.strip()
        if txt:
            rows.append(("claude-code", cid, "prose", ev_type, step_hint, created_at, file_path_str, txt))
        return rows

    if isinstance(raw_content, list):
        prose_parts: list[str] = []
        think_parts: list[str] = []
        tool_parts: list[str] = []
        for blk in raw_content:
            if not isinstance(blk, dict):
                continue
            btype = str(blk.get("type") or "")
            if btype == "text":
                t = str(blk.get("text") or "").strip()
                if t:
                    prose_parts.append(t)
            elif btype == "thinking":
                th = str(blk.get("thinking") or "").strip()
                if th:
                    think_parts.append(th)
            else:
                tool_parts.append(json.dumps(blk, ensure_ascii=False))
        if prose_parts:
            rows.append(("claude-code", cid, "prose", ev_type, step_hint, created_at, file_path_str, "\n".join(prose_parts)))
        if think_parts:
            rows.append(("claude-code", cid, "thinking", "thinking", step_hint, created_at, file_path_str, "\n".join(think_parts)))
        if tool_parts:
            trole = "tool_result" if ev_type == "user" else "tool_call"
            rows.append(("claude-code", cid, "tools", trole, step_hint, created_at, file_path_str, "\n".join(tool_parts)))
    return rows


def _sync_antigravity_summaries(con: sqlite3.Connection, source_app: str, root: Path) -> tuple[int, int]:
    """Sync conversation_summaries.db metadata and index summary-only chats."""
    sum_db = root / "conversation_summaries.db"
    if not sum_db.is_file():
        return 0, 0

    st = sum_db.stat()
    state_key = f"summaries:{source_app}:{sum_db}"
    prev = con.execute(
        "SELECT mtime_ns, size_bytes FROM ingest_state WHERE source_key = ?",
        (state_key,),
    ).fetchone()
    wal = Path(f"{sum_db}-wal")
    eff_mtime = max(st.st_mtime_ns, wal.stat().st_mtime_ns if wal.is_file() else 0)
    eff_size = st.st_size + (wal.stat().st_size if wal.is_file() else 0)
    if prev and prev["mtime_ns"] == eff_mtime and prev["size_bytes"] == eff_size:
        return 0, 0

    try:
        scon = sqlite3.connect(f"file:{sum_db}?mode=ro", uri=True, timeout=10.0)
        rows = scon.execute(
            """
            SELECT conversation_id, title, preview, parent_conversation_id,
                   step_count, last_modified_time, workspace_uris
            FROM conversation_summaries
            """
        ).fetchall()
        scon.close()
    except sqlite3.Error:
        return 0, 0

    existing_full = {
        r[0]
        for r in con.execute(
            "SELECT conversation_id FROM conversations WHERE source_app = ? AND has_full_transcript = 1",
            (source_app,),
        )
    }

    conv_upserts = []
    summary_events_added = 0
    for cid, title, preview, parent_id, step_count, last_mod, ws_uris in rows:
        title_s = title or ""
        prev_s = preview or ""
        last_mod_s = str(last_mod or "")
        if last_mod_s.startswith("0001-"):
            last_mod_s = ""
        conv_upserts.append(
            (
                source_app,
                cid,
                title_s,
                prev_s,
                parent_id or "",
                int(step_count or 0),
                last_mod_s,
                ws_uris or "",
                1 if cid in existing_full else 0,
            )
        )

    con.executemany(
        """
        INSERT INTO conversations(
            source_app, conversation_id, title, preview, parent_id,
            step_count, last_modified_time, workspace_uris, has_full_transcript
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_app, conversation_id) DO UPDATE SET
            title = excluded.title,
            preview = excluded.preview,
            parent_id = excluded.parent_id,
            step_count = excluded.step_count,
            last_modified_time = excluded.last_modified_time,
            workspace_uris = excluded.workspace_uris
        """,
        conv_upserts,
    )

    existing_summaries = {
        r[0]: r[1]
        for r in con.execute(
            "SELECT conversation_id, body FROM events WHERE source_app = ? AND role = 'summary'",
            (source_app,),
        )
    }
    to_delete_cids = []
    to_insert = []
    for cid, title, preview, _parent_id, _step_count, last_mod, _ws_uris in rows:
        if cid in existing_full:
            if cid in existing_summaries:
                to_delete_cids.append((source_app, cid))
            continue
        parts = [p.strip() for p in (title or "", preview or "") if p and p.strip()]
        if not parts:
            continue
        body = parts[0] if len(parts) == 1 or parts[0] == parts[1] else f"{parts[0]}\n{parts[1]}"
        if existing_summaries.get(cid) == body:
            continue
        if cid in existing_summaries:
            to_delete_cids.append((source_app, cid))
        last_mod_s = "" if str(last_mod or "").startswith("0001-") else str(last_mod or "")
        to_insert.append(
            (source_app, cid, "prose", "summary", -1, last_mod_s, f"summary://{source_app}/{cid}", body)
        )

    if to_delete_cids:
        con.executemany(
            "DELETE FROM events WHERE source_app = ? AND conversation_id = ? AND role = 'summary'",
            to_delete_cids,
        )
    if to_insert:
        con.executemany(
            """
            INSERT INTO events(source_app, conversation_id, channel, role, step_index, created_at, file_path, body)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            to_insert,
        )
        summary_events_added = len(to_insert)

    con.execute(
        """
        INSERT INTO ingest_state(source_key, kind, source_app, mtime_ns, size_bytes, updated_at)
        VALUES (?, 'summaries', ?, ?, ?, ?)
        ON CONFLICT(source_key) DO UPDATE SET
            mtime_ns = excluded.mtime_ns,
            size_bytes = excluded.size_bytes,
            updated_at = excluded.updated_at
        """,
        (state_key, source_app, eff_mtime, eff_size, utc_now()),
    )
    return len(conv_upserts), summary_events_added


def _sync_antigravity_brain(con: sqlite3.Connection, source_app: str, root: Path) -> dict[str, int]:
    """Incrementally tail transcripts and index top-level markdown artifacts."""
    stats = {"files_checked": 0, "files_synced": 0, "events_added": 0, "artifacts_synced": 0}
    brain = root / "brain"
    if not brain.is_dir():
        return stats

    prev_state = {
        r["source_key"]: (r["mtime_ns"], r["size_bytes"], r["byte_offset"])
        for r in con.execute(
            "SELECT source_key, mtime_ns, size_bytes, byte_offset FROM ingest_state WHERE source_app = ? AND kind IN ('transcript', 'artifact')",
            (source_app,),
        )
    }

    now_iso = utc_now()
    batch_events: list[tuple[str, str, str, str, int, str, str, str]] = []
    batch_state: list[tuple[str, str, str, str, int, int, int, str]] = []
    cids_with_full: set[str] = set()

    def flush_batches() -> None:
        nonlocal batch_events, batch_state, cids_with_full
        if batch_events:
            con.executemany(
                """
                INSERT INTO events(source_app, conversation_id, channel, role, step_index, created_at, file_path, body)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                batch_events,
            )
            stats["events_added"] += len(batch_events)
            batch_events = []
        if batch_state:
            con.executemany(
                """
                INSERT INTO ingest_state(source_key, kind, source_app, conversation_id, mtime_ns, size_bytes, byte_offset, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_key) DO UPDATE SET
                    mtime_ns = excluded.mtime_ns,
                    size_bytes = excluded.size_bytes,
                    byte_offset = excluded.byte_offset,
                    updated_at = excluded.updated_at
                """,
                batch_state,
            )
            batch_state = []
        if cids_with_full:
            con.executemany(
                """
                INSERT INTO conversations(source_app, conversation_id, has_full_transcript)
                VALUES (?, ?, 1)
                ON CONFLICT(source_app, conversation_id) DO UPDATE SET has_full_transcript = 1
                """,
                [(source_app, cid) for cid in cids_with_full],
            )
            con.executemany(
                "DELETE FROM events WHERE source_app = ? AND conversation_id = ? AND role = 'summary'",
                [(source_app, cid) for cid in cids_with_full],
            )
            cids_with_full = set()

    with os.scandir(brain) as entries:
        for entry in entries:
            if not entry.is_dir(follow_symlinks=False):
                continue
            cid = entry.name
            if cid.startswith("."):
                continue

            logs_dir = Path(entry.path) / ".system_generated" / "logs"
            tf = logs_dir / "transcript_full.jsonl"
            if not tf.is_file():
                tf = logs_dir / "transcript.jsonl"
            if tf.is_file():
                stats["files_checked"] += 1
                tf_str = str(tf)
                st = tf.stat()
                prev = prev_state.get(tf_str)
                if prev is None or prev[0] != st.st_mtime_ns or prev[1] != st.st_size:
                    prev_offset = prev[2] if prev is not None else 0
                    if st.st_size < prev_offset:
                        flush_batches()
                        con.execute("DELETE FROM events WHERE file_path = ?", (tf_str,))
                        prev_offset = 0

                    new_offset = prev_offset
                    with open(tf, "rb") as fh:
                        if prev_offset:
                            fh.seek(prev_offset)
                        while True:
                            pos_before = fh.tell()
                            raw = fh.readline()
                            if not raw:
                                break
                            if not raw.endswith(b"\n"):
                                new_offset = pos_before
                                break
                            new_offset = fh.tell()
                            line_str = raw.decode("utf-8", errors="replace")
                            batch_events.extend(_parse_transcript_line(line_str, source_app, cid, tf_str))

                    batch_state.append(
                        (tf_str, "transcript", source_app, cid, st.st_mtime_ns, st.st_size, new_offset, now_iso)
                    )
                    cids_with_full.add(cid)
                    stats["files_synced"] += 1

            try:
                with os.scandir(entry.path) as subentries:
                    for sub in subentries:
                        if not sub.is_file(follow_symlinks=False) or not sub.name.endswith(".md"):
                            continue
                        stats["files_checked"] += 1
                        art_path = sub.path
                        ast = sub.stat()
                        aprev = prev_state.get(art_path)
                        if aprev is not None and aprev[0] == ast.st_mtime_ns and aprev[1] == ast.st_size:
                            continue
                        flush_batches()
                        con.execute("DELETE FROM events WHERE file_path = ?", (art_path,))
                        text = Path(art_path).read_text(encoding="utf-8", errors="replace").strip()
                        created_iso = dt.datetime.fromtimestamp(ast.st_mtime, tz=dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                        if text:
                            body = f"[ARTIFACT: {sub.name}]\n{text}"
                            batch_events.append(
                                (source_app, cid, "prose", "artifact", -1, created_iso, art_path, body)
                            )
                        batch_state.append(
                            (art_path, "artifact", source_app, cid, ast.st_mtime_ns, ast.st_size, ast.st_size, now_iso)
                        )
                        stats["artifacts_synced"] += 1
            except OSError:
                pass

            if len(batch_events) >= 4000:
                flush_batches()
                con.commit()

    flush_batches()
    con.commit()
    return stats


def _sync_claude_code(con: sqlite3.Connection, claude_dir: Path | None) -> dict[str, int]:
    """Incrementally tail Claude Code session JSONL files under ~/.claude/projects."""
    stats = {"files_checked": 0, "files_synced": 0, "events_added": 0}
    if not claude_dir or not claude_dir.is_dir():
        return stats

    prev_state = {
        r["source_key"]: (r["mtime_ns"], r["size_bytes"], r["byte_offset"])
        for r in con.execute(
            "SELECT source_key, mtime_ns, size_bytes, byte_offset FROM ingest_state WHERE source_app = 'claude-code'"
        )
    }

    now_iso = utc_now()
    batch_events: list[tuple[str, str, str, str, int, str, str, str]] = []
    batch_state: list[tuple[str, str, str, str, int, int, int, str]] = []
    convs: dict[str, tuple[str, str]] = {}

    for jsonl in claude_dir.rglob("*.jsonl"):
        if not jsonl.is_file():
            continue
        stats["files_checked"] += 1
        path_str = str(jsonl)
        st = jsonl.stat()
        prev = prev_state.get("claude:" + path_str)
        if prev is not None and prev[0] == st.st_mtime_ns and prev[1] == st.st_size:
            continue

        cid = jsonl.stem
        proj_name = jsonl.parent.name
        prev_offset = prev[2] if prev is not None else 0
        if st.st_size < prev_offset:
            con.execute("DELETE FROM events WHERE file_path = ?", (path_str,))
            prev_offset = 0

        new_offset = prev_offset
        step_idx = 0
        with open(jsonl, "rb") as fh:
            if prev_offset:
                fh.seek(prev_offset)
            while True:
                pos_before = fh.tell()
                raw = fh.readline()
                if not raw:
                    break
                if not raw.endswith(b"\n"):
                    new_offset = pos_before
                    break
                new_offset = fh.tell()
                line_str = raw.decode("utf-8", errors="replace")
                parsed = _parse_claude_jsonl_line(line_str, cid, path_str, step_idx)
                if parsed:
                    batch_events.extend(parsed)
                    step_idx += 1

        mod_iso = dt.datetime.fromtimestamp(st.st_mtime, tz=dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        convs[cid] = (proj_name, mod_iso)
        batch_state.append(("claude:" + path_str, "transcript", "claude-code", cid, st.st_mtime_ns, st.st_size, new_offset, now_iso))
        stats["files_synced"] += 1

    if convs:
        con.executemany(
            """
            INSERT INTO conversations(source_app, conversation_id, title, last_modified_time, has_full_transcript)
            VALUES ('claude-code', ?, ?, ?, 1)
            ON CONFLICT(source_app, conversation_id) DO UPDATE SET
                last_modified_time = excluded.last_modified_time,
                has_full_transcript = 1
            """,
            [(cid, title, mod_iso) for cid, (title, mod_iso) in convs.items()],
        )
    if batch_events:
        con.executemany(
            """
            INSERT INTO events(source_app, conversation_id, channel, role, step_index, created_at, file_path, body)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            batch_events,
        )
        stats["events_added"] = len(batch_events)
    if batch_state:
        con.executemany(
            """
            INSERT INTO ingest_state(source_key, kind, source_app, conversation_id, mtime_ns, size_bytes, byte_offset, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_key) DO UPDATE SET
                mtime_ns = excluded.mtime_ns,
                size_bytes = excluded.size_bytes,
                byte_offset = excluded.byte_offset,
                updated_at = excluded.updated_at
            """,
            batch_state,
        )
    con.commit()
    return stats


def _sync_extra_dirs(con: sqlite3.Connection, extra_dirs: tuple[Path, ...]) -> dict[str, int]:
    """Index generic .md/.txt/.jsonl files from user-supplied directories."""
    stats = {"files_checked": 0, "files_synced": 0, "events_added": 0}
    if not extra_dirs:
        return stats

    prev_state = {
        r["source_key"]: (r["mtime_ns"], r["size_bytes"])
        for r in con.execute(
            "SELECT source_key, mtime_ns, size_bytes FROM ingest_state WHERE source_app = 'notes'"
        )
    }
    now_iso = utc_now()
    for base in extra_dirs:
        if not base.is_dir():
            continue
        for fpath in base.rglob("*"):
            if not fpath.is_file() or fpath.suffix.lower() not in {".md", ".txt", ".jsonl"}:
                continue
            stats["files_checked"] += 1
            p_str = str(fpath)
            st = fpath.stat()
            prev = prev_state.get(p_str)
            if prev is not None and prev[0] == st.st_mtime_ns and prev[1] == st.st_size:
                continue

            con.execute("DELETE FROM events WHERE file_path = ?", (p_str,))
            text = fpath.read_text(encoding="utf-8", errors="replace").strip()
            cid = fpath.stem
            mod_iso = dt.datetime.fromtimestamp(st.st_mtime, tz=dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            con.execute(
                """
                INSERT INTO conversations(source_app, conversation_id, title, last_modified_time, has_full_transcript)
                VALUES ('notes', ?, ?, ?, 1)
                ON CONFLICT(source_app, conversation_id) DO UPDATE SET
                    last_modified_time = excluded.last_modified_time
                """,
                (cid, fpath.name, mod_iso),
            )
            if text:
                con.execute(
                    """
                    INSERT INTO events(source_app, conversation_id, channel, role, step_index, created_at, file_path, body)
                    VALUES ('notes', ?, 'prose', 'artifact', 0, ?, ?, ?)
                    """,
                    (cid, mod_iso, p_str, text),
                )
                stats["events_added"] += 1
            con.execute(
                """
                INSERT INTO ingest_state(source_key, kind, source_app, conversation_id, mtime_ns, size_bytes, byte_offset, updated_at)
                VALUES (?, 'note', 'notes', ?, ?, ?, ?, ?)
                ON CONFLICT(source_key) DO UPDATE SET
                    mtime_ns = excluded.mtime_ns,
                    size_bytes = excluded.size_bytes,
                    byte_offset = excluded.byte_offset,
                    updated_at = excluded.updated_at
                """,
                (p_str, cid, st.st_mtime_ns, st.st_size, st.st_size, now_iso),
            )
            stats["files_synced"] += 1
    con.commit()
    return stats


def _sync_goose(con: sqlite3.Connection, goose_db: Path | None) -> dict[str, int]:
    """Incrementally sync Goose sessions & messages by monotonic message id."""
    stats = {"sessions_synced": 0, "events_added": 0}
    if not goose_db or not goose_db.is_file():
        return stats

    st = goose_db.stat()
    wal = Path(f"{goose_db}-wal")
    eff_mtime = max(st.st_mtime_ns, wal.stat().st_mtime_ns if wal.is_file() else 0)
    eff_size = st.st_size + (wal.stat().st_size if wal.is_file() else 0)
    state_key = f"goose:{goose_db}"
    prev = con.execute(
        "SELECT mtime_ns, size_bytes, last_row_id FROM ingest_state WHERE source_key = ?",
        (state_key,),
    ).fetchone()
    if prev and prev["mtime_ns"] == eff_mtime and prev["size_bytes"] == eff_size:
        return stats
    last_id = int(prev["last_row_id"]) if prev else 0

    try:
        gcon = sqlite3.connect(f"file:{goose_db}?mode=ro", uri=True, timeout=10.0)
        sessions = gcon.execute(
            "SELECT id, name, description, parent_session_id, updated_at, working_dir FROM sessions"
        ).fetchall()
        msgs = gcon.execute(
            "SELECT id, session_id, role, content_json, timestamp FROM messages WHERE id > ? ORDER BY id ASC",
            (last_id,),
        ).fetchall()
        gcon.close()
    except sqlite3.Error:
        return stats

    if sessions:
        con.executemany(
            """
            INSERT INTO conversations(
                source_app, conversation_id, title, preview, parent_id,
                last_modified_time, workspace_uris, has_full_transcript
            ) VALUES ('goose', ?, ?, ?, ?, ?, ?, 1)
            ON CONFLICT(source_app, conversation_id) DO UPDATE SET
                title = excluded.title,
                preview = excluded.preview,
                parent_id = excluded.parent_id,
                last_modified_time = excluded.last_modified_time,
                workspace_uris = excluded.workspace_uris,
                has_full_transcript = 1
            """,
            [
                (sid, name or "", desc or "", parent or "", str(upd or ""), wdir or "")
                for sid, name, desc, parent, upd, wdir in sessions
            ],
        )
        stats["sessions_synced"] = len(sessions)

    max_id = last_id
    batch: list[tuple[str, str, str, str, int, str, str, str]] = []
    db_str = str(goose_db)
    for mid, sid, role, content_json, ts in msgs:
        max_id = max(max_id, int(mid))
        ts_str = str(ts or "")
        role_s = (role or "unknown").lower()
        try:
            blocks = json.loads(content_json)
        except (json.JSONDecodeError, TypeError):
            blocks = [{"type": "text", "text": str(content_json)}]
        if not isinstance(blocks, list):
            blocks = [{"type": "text", "text": str(content_json)}]

        prose_parts: list[str] = []
        think_parts: list[str] = []
        tool_parts: list[str] = []
        for blk in blocks:
            if not isinstance(blk, dict):
                tool_parts.append(str(blk))
                continue
            btype = str(blk.get("type") or "")
            if btype == "text":
                txt = str(blk.get("text") or "").strip()
                if txt:
                    prose_parts.append(txt)
            elif btype == "thinking":
                th = str(blk.get("thinking") or "").strip()
                if th:
                    think_parts.append(th)
            else:
                tool_parts.append(json.dumps(blk, ensure_ascii=False))

        if prose_parts:
            ev_role = "user" if role_s == "user" else "assistant"
            batch.append(("goose", sid, "prose", ev_role, int(mid), ts_str, db_str, "\n".join(prose_parts)))
        if think_parts:
            batch.append(("goose", sid, "thinking", "thinking", int(mid), ts_str, db_str, "\n".join(think_parts)))
        if tool_parts:
            ev_role = "tool_result" if role_s == "user" else "tool_call"
            batch.append(("goose", sid, "tools", ev_role, int(mid), ts_str, db_str, "\n".join(tool_parts)))

    if batch:
        con.executemany(
            """
            INSERT INTO events(source_app, conversation_id, channel, role, step_index, created_at, file_path, body)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            batch,
        )
        stats["events_added"] = len(batch)

    con.execute(
        """
        INSERT INTO ingest_state(source_key, kind, source_app, mtime_ns, size_bytes, last_row_id, updated_at)
        VALUES (?, 'goose', 'goose', ?, ?, ?, ?)
        ON CONFLICT(source_key) DO UPDATE SET
            mtime_ns = excluded.mtime_ns,
            size_bytes = excluded.size_bytes,
            last_row_id = excluded.last_row_id,
            updated_at = excluded.updated_at
        """,
        (state_key, eff_mtime, eff_size, max_id, utc_now()),
    )
    con.commit()
    return stats


def sync_all(cfg: SyncConfig) -> dict[str, Any]:
    """Acquire exclusive file lock and incrementally sync all configured sources."""
    t0 = time.monotonic()
    cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cfg.db_path.with_suffix(".lock")
    result: dict[str, Any] = {
        "ok": True,
        "db_path": str(cfg.db_path),
        "sources": {},
        "total_events_added": 0,
        "elapsed_ms": 0.0,
    }

    with open(lock_path, "w") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            con = open_db(cfg.db_path)
            try:
                for source_app, root in cfg.antigravity_dirs:
                    if not root.is_dir():
                        continue
                    brain_stats = _sync_antigravity_brain(con, source_app, root)
                    sum_convs, sum_added = _sync_antigravity_summaries(con, source_app, root)
                    con.commit()
                    brain_stats["summaries_refreshed"] = sum_convs
                    brain_stats["summary_events_added"] = sum_added
                    result["sources"][source_app] = brain_stats
                    result["total_events_added"] += brain_stats["events_added"] + sum_added

                goose_stats = _sync_goose(con, cfg.goose_db)
                result["sources"]["goose"] = goose_stats
                result["total_events_added"] += goose_stats["events_added"]

                claude_stats = _sync_claude_code(con, cfg.claude_dir)
                if claude_stats["files_checked"]:
                    result["sources"]["claude-code"] = claude_stats
                    result["total_events_added"] += claude_stats["events_added"]

                notes_stats = _sync_extra_dirs(con, cfg.extra_dirs)
                if notes_stats["files_checked"]:
                    result["sources"]["notes"] = notes_stats
                    result["total_events_added"] += notes_stats["events_added"]

                con.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('last_sync_utc', ?)",
                    (utc_now(),),
                )
                con.commit()
            finally:
                con.close()
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    result["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
    return result


def _build_filters(
    *,
    role: str | None = None,
    app: str | None = None,
    since: str | None = None,
    until: str | None = None,
    top_level_only: bool = False,
) -> tuple[list[str], list[Any]]:
    where: list[str] = []
    params: list[Any] = []
    if role:
        where.append("e.role = ?")
        params.append(role)
    if app:
        where.append("e.source_app = ?")
        params.append(app)
    if since:
        where.append("COALESCE(NULLIF(e.created_at, ''), c.last_modified_time) >= ?")
        params.append(since)
    if until:
        where.append("COALESCE(NULLIF(e.created_at, ''), c.last_modified_time) <= ?")
        params.append(until + "Z" if len(until) == 10 else until)
    if top_level_only:
        where.append("COALESCE(c.parent_id, '') = ''")
    return where, params


def _snippet_around(text: str, needle: str, case_sensitive: bool, radius: int = 90) -> str:
    hay = text if case_sensitive else text.lower()
    sub = needle if case_sensitive else needle.lower()
    idx = hay.find(sub)
    if idx < 0:
        return text[: radius * 2].replace("\n", " ")
    start = max(0, idx - radius)
    end = min(len(text), idx + len(needle) + radius)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    matched = text[idx : idx + len(needle)]
    return f"{prefix}{text[start:idx]}[{matched}]{text[idx + len(needle) : end]}{suffix}".replace("\n", " ")


def _fallback_fts_query(query: str) -> str:
    out: list[str] = []
    for tok in query.strip().split():
        if tok in ("AND", "OR", "NOT"):
            out.append(tok)
        else:
            cleaned = tok.strip('"')
            if cleaned:
                out.append('"' + cleaned.replace('"', '""') + '"')
    return " ".join(out) if out else '""'


def search_fts(
    con: sqlite3.Connection,
    query: str,
    *,
    include_all: bool = False,
    role: str | None = None,
    app: str | None = None,
    since: str | None = None,
    until: str | None = None,
    top_level_only: bool = False,
    group_by_chat: bool = False,
    limit: int = 20,
) -> list[dict[str, Any]]:
    fts_table = "all_fts" if include_all or role in ("thinking", "tool_call", "tool_result", "system", "error") else "prose_fts"
    where, params = _build_filters(role=role, app=app, since=since, until=until, top_level_only=top_level_only)
    where_sql = (" AND " + " AND ".join(where)) if where else ""
    fetch_limit = limit * 6 if group_by_chat else limit

    sql = f"""
        SELECT
            e.id, e.source_app, e.conversation_id, e.channel, e.role,
            e.step_index, e.created_at, e.file_path,
            COALESCE(c.title, '') AS title,
            COALESCE(c.last_modified_time, '') AS conv_modified,
            COALESCE(c.parent_id, '') AS parent_id,
            snippet({fts_table}, 0, '[', ']', '...', 24) AS snip,
            bm25({fts_table}) AS rank
        FROM {fts_table}
        JOIN events e ON e.id = {fts_table}.rowid
        LEFT JOIN conversations c
            ON c.source_app = e.source_app AND c.conversation_id = e.conversation_id
        WHERE {fts_table} MATCH ? {where_sql}
        ORDER BY rank ASC
        LIMIT ?
    """
    try:
        rows = con.execute(sql, [query, *params, fetch_limit]).fetchall()
    except sqlite3.OperationalError:
        rows = con.execute(sql, [_fallback_fts_query(query), *params, fetch_limit]).fetchall()
    out: list[dict[str, Any]] = []
    seen_chats: set[tuple[str, str]] = set()
    for r in rows:
        key = (r["source_app"], r["conversation_id"])
        if group_by_chat and key in seen_chats:
            continue
        seen_chats.add(key)
        out.append(
            {
                "event_id": r["id"],
                "source_app": r["source_app"],
                "conversation_id": r["conversation_id"],
                "title": r["title"],
                "parent_id": r["parent_id"],
                "channel": r["channel"],
                "role": r["role"],
                "step_index": r["step_index"],
                "timestamp": r["created_at"] or r["conv_modified"],
                "file_path": r["file_path"],
                "snippet": (r["snip"] or "").replace("\n", " "),
                "rank": round(float(r["rank"]), 4),
            }
        )
        if len(out) >= limit:
            break
    return out


def search_exact(
    con: sqlite3.Connection,
    literal: str,
    *,
    include_all: bool = False,
    case_sensitive: bool = False,
    role: str | None = None,
    app: str | None = None,
    since: str | None = None,
    until: str | None = None,
    top_level_only: bool = False,
    group_by_chat: bool = False,
    limit: int = 20,
) -> list[dict[str, Any]]:
    where, params = _build_filters(role=role, app=app, since=since, until=until, top_level_only=top_level_only)
    instr_expr = "instr(e.body, ?) > 0" if case_sensitive else "instr(lower(e.body), lower(?)) > 0"
    fetch_limit = limit * 6 if group_by_chat else limit

    use_all = include_all or role in ("thinking", "tool_call", "tool_result", "system", "error")
    if not use_all and len(literal) >= 3:
        escaped = '"' + literal.replace('"', '""') + '"'
        where_sql = (" AND " + " AND ".join(where)) if where else ""
        sql = f"""
            SELECT
                e.id, e.source_app, e.conversation_id, e.channel, e.role,
                e.step_index, e.created_at, e.file_path, e.body,
                COALESCE(c.title, '') AS title,
                COALESCE(c.last_modified_time, '') AS conv_modified,
                COALESCE(c.parent_id, '') AS parent_id
            FROM prose_trigram_fts t
            JOIN events e ON e.id = t.rowid
            LEFT JOIN conversations c
                ON c.source_app = e.source_app AND c.conversation_id = e.conversation_id
            WHERE prose_trigram_fts MATCH ? AND {instr_expr} {where_sql}
            ORDER BY COALESCE(NULLIF(e.created_at, ''), c.last_modified_time) DESC, e.id DESC
            LIMIT ?
        """
        rows = con.execute(sql, [escaped, literal, *params, fetch_limit]).fetchall()
    elif use_all:
        tokens: list[str] = []
        for m in re.finditer(r"[A-Za-z0-9]{3,}", literal):
            left_ok = m.start() > 0 and not literal[m.start() - 1].isalnum()
            right_ok = m.end() < len(literal) and not literal[m.end()].isalnum()
            if left_ok and right_ok:
                tokens.append(m.group(0))
        if tokens:
            fts_query = " AND ".join(f'"{tok}"' for tok in tokens[:4])
            where_sql = (" AND " + " AND ".join(where)) if where else ""
            sql = f"""
                SELECT
                    e.id, e.source_app, e.conversation_id, e.channel, e.role,
                    e.step_index, e.created_at, e.file_path, e.body,
                    COALESCE(c.title, '') AS title,
                    COALESCE(c.last_modified_time, '') AS conv_modified,
                    COALESCE(c.parent_id, '') AS parent_id
                FROM all_fts
                JOIN events e ON e.id = all_fts.rowid
                LEFT JOIN conversations c
                    ON c.source_app = e.source_app AND c.conversation_id = e.conversation_id
                WHERE all_fts MATCH ? AND {instr_expr} {where_sql}
                ORDER BY COALESCE(NULLIF(e.created_at, ''), c.last_modified_time) DESC, e.id DESC
                LIMIT ?
            """
            rows = con.execute(sql, [fts_query, literal, *params, fetch_limit]).fetchall()
        else:
            where_sql = (" AND " + " AND ".join(where)) if where else ""
            sql = f"""
                SELECT
                    e.id, e.source_app, e.conversation_id, e.channel, e.role,
                    e.step_index, e.created_at, e.file_path, e.body,
                    COALESCE(c.title, '') AS title,
                    COALESCE(c.last_modified_time, '') AS conv_modified,
                    COALESCE(c.parent_id, '') AS parent_id
                FROM events e
                LEFT JOIN conversations c
                    ON c.source_app = e.source_app AND c.conversation_id = e.conversation_id
                WHERE {instr_expr} {where_sql}
                ORDER BY COALESCE(NULLIF(e.created_at, ''), c.last_modified_time) DESC, e.id DESC
                LIMIT ?
            """
            rows = con.execute(sql, [literal, *params, fetch_limit]).fetchall()
    else:
        where.append("e.channel = 'prose'")
        where_sql = " AND " + " AND ".join(where)
        sql = f"""
            SELECT
                e.id, e.source_app, e.conversation_id, e.channel, e.role,
                e.step_index, e.created_at, e.file_path, e.body,
                COALESCE(c.title, '') AS title,
                COALESCE(c.last_modified_time, '') AS conv_modified,
                COALESCE(c.parent_id, '') AS parent_id
            FROM events e
            LEFT JOIN conversations c
                ON c.source_app = e.source_app AND c.conversation_id = e.conversation_id
            WHERE {instr_expr} {where_sql}
            ORDER BY COALESCE(NULLIF(e.created_at, ''), c.last_modified_time) DESC, e.id DESC
            LIMIT ?
        """
        rows = con.execute(sql, [literal, *params, fetch_limit]).fetchall()

    out: list[dict[str, Any]] = []
    seen_chats: set[tuple[str, str]] = set()
    for r in rows:
        key = (r["source_app"], r["conversation_id"])
        if group_by_chat and key in seen_chats:
            continue
        seen_chats.add(key)
        out.append(
            {
                "event_id": r["id"],
                "source_app": r["source_app"],
                "conversation_id": r["conversation_id"],
                "title": r["title"],
                "parent_id": r["parent_id"],
                "channel": r["channel"],
                "role": r["role"],
                "step_index": r["step_index"],
                "timestamp": r["created_at"] or r["conv_modified"],
                "file_path": r["file_path"],
                "snippet": _snippet_around(r["body"], literal, case_sensitive),
            }
        )
        if len(out) >= limit:
            break
    return out


def list_audits(con: sqlite3.Connection, query: str | None = None, limit: int = 40) -> list[dict[str, Any]]:
    if query:
        return search_fts(con, query, role="artifact", limit=limit)
    rows = con.execute(
        """
        SELECT
            e.id, e.source_app, e.conversation_id, e.created_at, e.file_path,
            length(e.body) AS chars,
            COALESCE(c.title, '') AS title
        FROM events e
        LEFT JOIN conversations c
            ON c.source_app = e.source_app AND c.conversation_id = e.conversation_id
        WHERE e.role = 'artifact'
        ORDER BY e.created_at DESC, e.id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [
        {
            "event_id": r["id"],
            "source_app": r["source_app"],
            "conversation_id": r["conversation_id"],
            "title": r["title"],
            "timestamp": r["created_at"],
            "name": os.path.basename(r["file_path"]),
            "file_path": r["file_path"],
            "chars": r["chars"],
        }
        for r in rows
    ]


def show_conversation(
    con: sqlite3.Connection,
    cid_prefix: str,
    *,
    include_tools: bool = False,
    role: str | None = None,
    from_step: int | None = None,
    to_step: int | None = None,
    max_chars: int = 1200,
) -> dict[str, Any]:
    convs = con.execute(
        """
        SELECT source_app, conversation_id, title, parent_id, last_modified_time, step_count
        FROM conversations
        WHERE conversation_id LIKE ?
        ORDER BY last_modified_time DESC
        LIMIT 5
        """,
        (cid_prefix + "%",),
    ).fetchall()
    if not convs:
        return {"ok": False, "error": f"No conversation matching prefix {cid_prefix!r}"}

    conv = convs[0]
    where = ["source_app = ?", "conversation_id = ?"]
    params: list[Any] = [conv["source_app"], conv["conversation_id"]]
    if role:
        where.append("role = ?")
        params.append(role)
    elif not include_tools:
        where.append("channel = 'prose'")
    if from_step is not None:
        where.append("step_index >= ?")
        params.append(from_step)
    if to_step is not None:
        where.append("step_index <= ?")
        params.append(to_step)

    rows = con.execute(
        f"""
        SELECT id, channel, role, step_index, created_at, file_path, body
        FROM events
        WHERE {' AND '.join(where)}
        ORDER BY step_index ASC, id ASC
        """,
        params,
    ).fetchall()

    return {
        "ok": True,
        "conversation": dict(conv),
        "events": [
            {
                "event_id": r["id"],
                "channel": r["channel"],
                "role": r["role"],
                "step_index": r["step_index"],
                "created_at": r["created_at"],
                "file_path": r["file_path"],
                "body": r["body"][:max_chars] if max_chars > 0 else r["body"],
                "truncated": max_chars > 0 and len(r["body"]) > max_chars,
            }
            for r in rows
        ],
    }


def get_stats(con: sqlite3.Connection, db_path: Path) -> dict[str, Any]:
    by_app = [
        dict(r)
        for r in con.execute(
            """
            SELECT source_app,
                   COUNT(*) AS conversations,
                   SUM(has_full_transcript) AS with_full_transcript,
                   SUM(CASE WHEN parent_id = '' THEN 1 ELSE 0 END) AS top_level,
                   MIN(NULLIF(last_modified_time, '')) AS earliest,
                   MAX(NULLIF(last_modified_time, '')) AS latest
            FROM conversations
            GROUP BY source_app
            ORDER BY conversations DESC
            """
        )
    ]
    by_channel = [
        dict(r)
        for r in con.execute(
            """
            SELECT channel, COUNT(*) AS events, SUM(length(body)) AS chars
            FROM events
            GROUP BY channel
            ORDER BY chars DESC
            """
        )
    ]
    by_role = [
        dict(r)
        for r in con.execute(
            """
            SELECT role, COUNT(*) AS events, SUM(length(body)) AS chars
            FROM events
            GROUP BY role
            ORDER BY events DESC
            """
        )
    ]
    meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
    size_bytes = db_path.stat().st_size if db_path.is_file() else 0
    for suffix in ("-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.is_file():
            size_bytes += p.stat().st_size
    return {
        "db_path": str(db_path),
        "db_size_mb": round(size_bytes / 1e6, 2),
        "last_sync_utc": meta.get("last_sync_utc", ""),
        "by_app": by_app,
        "by_channel": by_channel,
        "by_role": by_role,
    }
