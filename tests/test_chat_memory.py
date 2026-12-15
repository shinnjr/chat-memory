"""Unit and hygiene tests for chat-memory."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import chat_memory as cm


def _make_summaries_db(path: Path, rows: list[tuple]) -> None:
    con = sqlite3.connect(str(path))
    con.execute(
        """
        CREATE TABLE conversation_summaries (
            conversation_id TEXT PRIMARY KEY,
            title TEXT NOT NULL DEFAULT '',
            preview TEXT NOT NULL DEFAULT '',
            parent_conversation_id TEXT NOT NULL DEFAULT '',
            step_count INTEGER NOT NULL DEFAULT 0,
            last_modified_time TEXT NOT NULL DEFAULT '',
            workspace_uris TEXT NOT NULL DEFAULT ''
        )
        """
    )
    con.executemany("INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.commit()
    con.close()


def _make_goose_db(path: Path, sessions: list[tuple], messages: list[tuple]) -> None:
    con = sqlite3.connect(str(path))
    con.execute(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            name TEXT,
            description TEXT,
            parent_session_id TEXT,
            updated_at TEXT,
            working_dir TEXT
        )
        """
    )
    con.execute(
        """
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY,
            session_id TEXT,
            role TEXT,
            content_json TEXT,
            timestamp TEXT
        )
        """
    )
    con.executemany("INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?)", sessions)
    con.executemany("INSERT INTO messages VALUES (?, ?, ?, ?, ?)", messages)
    con.commit()
    con.close()


class TestChatMemory(unittest.TestCase):
    def test_incremental_sync_exact_substring_and_adapters(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            ag_root = tmp_path / "antigravity"
            cid1 = "aaaa1111-0000-0000-0000-000000000001"
            cid_old = "bbbb2222-0000-0000-0000-000000000002"
            logs = ag_root / "brain" / cid1 / ".system_generated" / "logs"
            logs.mkdir(parents=True)

            tf = logs / "transcript_full.jsonl"
            lines = [
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "created_at": "2026-12-01T10:00:00Z",
                    "content": "How many AcmeWidgets connectors exist in ZXQ-9918?",
                },
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-01T10:00:05Z",
                    "content": "We verified 366 curated trackers live.",
                    "thinking": "Internal check of secret-thought-token-42.",
                    "tool_calls": [{"name": "run_command", "args": {"CommandLine": "echo tool-arg-77"}}],
                },
                {
                    "step_index": 2,
                    "source": "MODEL",
                    "type": "GENERIC",
                    "created_at": "2026-12-01T10:00:08Z",
                    "content": "raw stdout: midwordneedleXYZ123 inside tool log",
                },
            ]
            tf.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

            art = ag_root / "brain" / cid1 / "audit_report.md"
            art.write_text("# Audit\nUniqueArtifactPhrase alpha-beta-gamma\n", encoding="utf-8")

            _make_summaries_db(
                ag_root / "conversation_summaries.db",
                [
                    (cid1, "Connector Count Audit", "Connector Count Audit", "", 3, "2026-12-01T10:00:08Z", ""),
                    (cid_old, "Nov 3 Migration", "Migrated 278k public APIs", "", 99, "2026-11-03T08:00:00Z", ""),
                ],
            )

            goose_db = tmp_path / "sessions.db"
            _make_goose_db(
                goose_db,
                [("g-1", "Nightly Worker Run", "Backfill run", "", "2026-12-02T03:00:00Z", "/tmp")],
                [
                    (1, "g-1", "user", json.dumps([{"type": "text", "text": "Verify goose-signal-omega"}]), "2026-12-02T03:00:01Z"),
                    (2, "g-1", "assistant", json.dumps([{"type": "text", "text": "Confirmed goose-signal-omega ok"}]), "2026-12-02T03:00:05Z"),
                ],
            )

            claude_dir = tmp_path / "claude" / "demo-project"
            claude_dir.mkdir(parents=True)
            (claude_dir / "sess-99.jsonl").write_text(
                json.dumps({"type": "user", "timestamp": "2026-12-03T12:00:00Z", "message": {"content": "Check claude-token-alpha"}})
                + "\n"
                + json.dumps({"type": "assistant", "timestamp": "2026-12-03T12:00:04Z", "message": {"content": [{"type": "text", "text": "Claude confirmed claude-token-alpha."}]}})
                + "\n",
                encoding="utf-8",
            )

            notes_dir = tmp_path / "notes"
            notes_dir.mkdir()
            (notes_dir / "architecture.md").write_text("SQLite ZSTD shard decision note", encoding="utf-8")

            db_path = tmp_path / "chat_memory.sqlite"
            cfg = cm.SyncConfig(
                db_path=db_path,
                antigravity_dirs=(("antigravity", ag_root),),
                goose_db=goose_db,
                claude_dir=claude_dir.parent,
                extra_dirs=(notes_dir,),
            )

            res1 = cm.sync_all(cfg)
            self.assertTrue(res1["ok"])
            self.assertGreaterEqual(res1["total_events_added"], 10)

            res2 = cm.sync_all(cfg)
            self.assertEqual(res2["total_events_added"], 0)

            con = cm.open_db(db_path)
            try:
                hits = cm.search_fts(con, "366 curated")
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["conversation_id"], cid1)

                old_hits = cm.search_fts(con, "278k public")
                self.assertEqual(len(old_hits), 1)
                self.assertEqual(old_hits[0]["role"], "summary")

                g_hits = cm.search_fts(con, "goose-signal-omega", app="goose")
                self.assertEqual(len(g_hits), 2)

                c_hits = cm.search_fts(con, "claude-token-alpha", app="claude-code")
                self.assertEqual(len(c_hits), 2)

                n_hits = cm.search_fts(con, "ZSTD shard", app="notes")
                self.assertEqual(len(n_hits), 1)

                mid = cm.search_exact(con, "meWidget")
                self.assertEqual(len(mid), 1)
                self.assertEqual(mid[0]["conversation_id"], cid1)

                tool_mid = cm.search_exact(con, "needleXYZ", include_all=True)
                self.assertEqual(len(tool_mid), 1)
                self.assertEqual(tool_mid[0]["role"], "tool_result")

                short_hits = cm.search_exact(con, "ZX")
                self.assertEqual(len(short_hits), 1)

                arts = cm.list_audits(con, "UniqueArtifactPhrase")
                self.assertEqual(len(arts), 1)
                self.assertEqual(arts[0]["role"], "artifact")

                con.execute("INSERT INTO all_fts(all_fts) VALUES ('integrity-check')")
                con.execute("INSERT INTO prose_fts(prose_fts) VALUES ('integrity-check')")
                con.execute("INSERT INTO prose_trigram_fts(prose_trigram_fts) VALUES ('integrity-check')")
            finally:
                con.close()

            with open(tf, "a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "step_index": 3,
                            "source": "USER_EXPLICIT",
                            "type": "USER_INPUT",
                            "created_at": "2026-12-01T10:05:00Z",
                            "content": "AppendedFollowUpPhrase-888",
                        }
                    )
                    + "\n"
                )
                fh.write('{"step_index": 4, "type": "USER_INPUT", "content": "PartialInFlight')

            res3 = cm.sync_all(cfg)
            self.assertEqual(res3["total_events_added"], 1)

            with open(tf, "a", encoding="utf-8") as fh:
                fh.write('CompleteNow-999"}\n')
            art.write_text("# Audit v2\nReplacedArtifactToken-777\n", encoding="utf-8")

            res4 = cm.sync_all(cfg)
            self.assertEqual(res4["total_events_added"], 2)

            con = cm.open_db(db_path)
            try:
                self.assertEqual(len(cm.search_exact(con, "AppendedFollowUpPhrase-888")), 1)
                self.assertEqual(len(cm.search_exact(con, "PartialInFlightCompleteNow-999")), 1)
                self.assertEqual(len(cm.search_exact(con, "UniqueArtifactPhrase")), 0)
                self.assertEqual(len(cm.search_exact(con, "ReplacedArtifactToken-777")), 1)
                con.execute("INSERT INTO all_fts(all_fts) VALUES ('integrity-check')")
                con.execute("INSERT INTO prose_fts(prose_fts) VALUES ('integrity-check')")
                con.execute("INSERT INTO prose_trigram_fts(prose_trigram_fts) VALUES ('integrity-check')")
            finally:
                con.close()

    def test_repo_hygiene(self) -> None:
        secret_patterns = (
            re.compile(r"\x2fUsers\x2f[A-Za-z0-9._-]+"),
            re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"),
            re.compile(r"\b(?:sk_live|sk_test|gho_|ghp_|xoxb-|AKIA)[A-Za-z0-9_-]{8,}\b"),
        )
        for path in ROOT.rglob("*"):
            if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            self.assertNotIn("\u2014", text, f"Em-dash found in {path}")
            self.assertNotIn("\u2013", text, f"En-dash found in {path}")
            for pat in secret_patterns:
                m = pat.search(text)
                if m is not None:
                    self.fail(f"Disallowed literal {m.group(0)!r} found in {path}")


if __name__ == "__main__":
    unittest.main()
