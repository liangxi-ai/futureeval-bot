"""SQLite (WAL) audit trail and forecast deduplication."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from metaculus_client import QuestionSpec

SCHEMA_VERSION = "1"
MAX_COMMENT_ATTEMPTS = 10

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS questions (
    question_id INTEGER PRIMARY KEY,
    post_id INTEGER NOT NULL,
    tournament TEXT NOT NULL,
    title TEXT NOT NULL,
    question_type TEXT NOT NULL,
    close_time TEXT,
    first_seen_at REAL NOT NULL,
    last_seen_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    command TEXT NOT NULL,
    dry_run INTEGER NOT NULL,
    started_at REAL NOT NULL,
    finished_at REAL,
    status TEXT NOT NULL DEFAULT 'running',
    scanned INTEGER NOT NULL DEFAULT 0,
    forecasted INTEGER NOT NULL DEFAULT 0,
    skipped INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    errors TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE IF NOT EXISTS forecasts (
    forecast_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(run_id),
    question_id INTEGER NOT NULL REFERENCES questions(question_id),
    post_id INTEGER NOT NULL,
    created_at REAL NOT NULL,
    dry_run INTEGER NOT NULL,
    research_hash TEXT NOT NULL DEFAULT '',
    research_brief TEXT NOT NULL DEFAULT '',
    members TEXT NOT NULL DEFAULT '[]',
    forecast TEXT,
    comment_text TEXT NOT NULL DEFAULT '',
    submitted INTEGER NOT NULL DEFAULT 0,
    comment_posted INTEGER NOT NULL DEFAULT 0,
    comment_attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS forecasts_by_question ON forecasts(question_id, created_at);
CREATE TABLE IF NOT EXISTS reforecast_checks (
    question_id INTEGER PRIMARY KEY,
    checked_at REAL NOT NULL,
    last_shift REAL NOT NULL DEFAULT 0.0,
    reason TEXT NOT NULL DEFAULT ''
);
"""


class Storage:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
            path = str(Path(path).expanduser())
        self._db = sqlite3.connect(path, timeout=30, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(_SCHEMA)
        self.set_meta("schema_version", SCHEMA_VERSION)

    def __enter__(self) -> Storage:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    @property
    def journal_mode(self) -> str:
        return self._db.execute("PRAGMA journal_mode").fetchone()[0]

    def set_meta(self, key: str, value: str) -> None:
        self._db.execute(
            "INSERT INTO meta VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def get_meta(self, key: str) -> str | None:
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    # ---------------------------------------------------------------------- questions

    def upsert_question(self, spec: QuestionSpec) -> None:
        now = time.time()
        self._db.execute(
            """INSERT INTO questions VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(question_id) DO UPDATE SET
                title = excluded.title,
                close_time = excluded.close_time,
                last_seen_at = excluded.last_seen_at,
                tournament = CASE excluded.tournament
                    WHEN '' THEN tournament ELSE excluded.tournament END""",
            (
                spec["question_id"],
                spec["post_id"],
                spec["tournament"],
                spec["title"],
                spec["question_type"],
                spec["close_time"],
                now,
                now,
            ),
        )

    # --------------------------------------------------------------------------- runs

    def start_run(self, command: str, dry_run: bool) -> int:
        cursor = self._db.execute(
            "INSERT INTO runs (command, dry_run, started_at) VALUES (?, ?, ?)",
            (command, dry_run, time.time()),
        )
        return cursor.lastrowid

    def finish_run(
        self,
        run_id: int,
        status: str,
        *,
        scanned: int = 0,
        forecasted: int = 0,
        skipped: int = 0,
        failed: int = 0,
        errors: Iterable[str] = (),
    ) -> None:
        self._db.execute(
            """UPDATE runs SET finished_at = ?, status = ?, scanned = ?, forecasted = ?,
            skipped = ?, failed = ?, errors = ? WHERE run_id = ?""",
            (
                time.time(),
                status,
                scanned,
                forecasted,
                skipped,
                failed,
                json.dumps(list(errors)),
                run_id,
            ),
        )

    def last_finished_run(self, command: str = "tick") -> dict | None:
        row = self._db.execute(
            """SELECT * FROM runs WHERE command = ? AND finished_at IS NOT NULL
            ORDER BY run_id DESC LIMIT 1""",
            (command,),
        ).fetchone()
        if row is None:
            return None
        return {**dict(row), "dry_run": bool(row["dry_run"]), "errors": json.loads(row["errors"])}

    # ---------------------------------------------------------------------- forecasts

    def add_forecast(
        self,
        run_id: int,
        spec: QuestionSpec,
        *,
        dry_run: bool,
        research_hash: str = "",
        research_brief: str = "",
        members: list[dict] | None = None,
        forecast: dict[str, Any] | None = None,
        comment_text: str = "",
        error: str = "",
    ) -> int:
        cursor = self._db.execute(
            """INSERT INTO forecasts (run_id, question_id, post_id, created_at, dry_run,
            research_hash, research_brief, members, forecast, comment_text, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                spec["question_id"],
                spec["post_id"],
                time.time(),
                dry_run,
                research_hash,
                research_brief,
                json.dumps(members or []),
                None if forecast is None else json.dumps(forecast),
                comment_text,
                error,
            ),
        )
        return cursor.lastrowid

    def mark_submitted(self, forecast_id: int) -> None:
        self._db.execute(
            "UPDATE forecasts SET submitted = 1, error = '' WHERE forecast_id = ?", (forecast_id,)
        )

    def record_comment(self, forecast_id: int, error: str = "") -> None:
        self._db.execute(
            """UPDATE forecasts SET comment_attempts = comment_attempts + 1,
            comment_posted = ?, error = ? WHERE forecast_id = ?""",
            (not error, error, forecast_id),
        )

    def record_error(self, forecast_id: int, error: str) -> None:
        self._db.execute(
            "UPDATE forecasts SET error = ? WHERE forecast_id = ?", (error, forecast_id)
        )

    def last_forecast_at(self, question_id: int, include_dry_runs: bool = False) -> float | None:
        """Time of the newest submitted forecast, optionally counting dry runs too."""
        return self._db.execute(
            """SELECT MAX(created_at) FROM forecasts WHERE question_id = ?
            AND (submitted = 1 OR (? AND dry_run = 1 AND forecast IS NOT NULL))""",
            (question_id, include_dry_runs),
        ).fetchone()[0]

    def latest_forecast(self, question_id: int) -> dict[str, Any] | None:
        """Newest live submitted forecast row with parsed forecast payload."""
        row = self._db.execute(
            """SELECT forecast_id, run_id, question_id, post_id, created_at, forecast,
            research_hash, submitted, comment_posted FROM forecasts
            WHERE question_id = ? AND submitted = 1 AND dry_run = 0 AND forecast IS NOT NULL
            ORDER BY created_at DESC, forecast_id DESC LIMIT 1""",
            (question_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            **dict(row),
            "forecast": json.loads(row["forecast"]) if row["forecast"] else None,
            "submitted": bool(row["submitted"]),
            "comment_posted": bool(row["comment_posted"]),
        }

    def record_reforecast_check(
        self,
        question_id: int,
        checked_at: float | None = None,
        shift: float = 0.0,
        reason: str = "",
    ) -> None:
        """Persist the latest reforecast check timestamp to prevent repeated 30-min re-burns."""
        ts = time.time() if checked_at is None else float(checked_at)
        self._db.execute(
            """INSERT INTO reforecast_checks (question_id, checked_at, last_shift, reason)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(question_id) DO UPDATE SET
                checked_at = excluded.checked_at,
                last_shift = excluded.last_shift,
                reason = excluded.reason""",
            (question_id, ts, float(shift), str(reason or "")),
        )

    def last_reforecast_check_at(self, question_id: int) -> float | None:
        row = self._db.execute(
            "SELECT checked_at FROM reforecast_checks WHERE question_id = ?",
            (question_id,),
        ).fetchone()
        return float(row["checked_at"]) if row else None

    def recent_failures(self, question_id: int, dry_run: bool, hours: float = 24) -> int:
        return self._db.execute(
            """SELECT COUNT(*) FROM forecasts WHERE question_id = ? AND error != ''
            AND submitted = 0 AND dry_run = ? AND created_at > ?""",
            (question_id, dry_run, time.time() - hours * 3600),
        ).fetchone()[0]

    def reconcile_submission(self, question_id: int, server_forecast_at: float | None) -> None:
        """Mark a live forecast submitted when Metaculus has it but the reply was lost."""
        if server_forecast_at is None:
            return
        row = self._db.execute(
            """SELECT forecast_id, submitted, created_at FROM forecasts
            WHERE question_id = ? AND dry_run = 0 AND forecast IS NOT NULL
            ORDER BY forecast_id DESC LIMIT 1""",
            (question_id,),
        ).fetchone()
        # The allowance covers clock skew between this host and Metaculus.
        if row and not row["submitted"] and server_forecast_at >= row["created_at"] - 60:
            self.mark_submitted(row["forecast_id"])

    def pending_comments(self) -> list[dict]:
        """Submitted forecasts whose mandatory private comment is still missing."""
        rows = self._db.execute(
            """SELECT forecast_id, question_id, post_id, comment_text FROM forecasts
            WHERE submitted = 1 AND comment_posted = 0 AND comment_attempts < ?
            ORDER BY forecast_id""",
            (MAX_COMMENT_ATTEMPTS,),
        )
        return [dict(row) for row in rows]

    def missing_comment_count(self) -> int:
        return self._db.execute(
            "SELECT COUNT(*) FROM forecasts WHERE submitted = 1 AND comment_posted = 0"
        ).fetchone()[0]

    def list_forecasts(self, limit: int = 10) -> list[dict]:
        rows = self._db.execute(
            """SELECT f.*, q.title, q.question_type, q.tournament FROM forecasts f
            JOIN questions q USING (question_id) ORDER BY f.forecast_id DESC LIMIT ?""",
            (limit,),
        )
        return [
            {
                **dict(row),
                "members": json.loads(row["members"]),
                "forecast": json.loads(row["forecast"]) if row["forecast"] else None,
                "dry_run": bool(row["dry_run"]),
                "submitted": bool(row["submitted"]),
                "comment_posted": bool(row["comment_posted"]),
            }
            for row in rows
        ]

    def counts(self) -> dict[str, int]:
        row = self._db.execute(
            """SELECT (SELECT COUNT(*) FROM questions) AS questions,
            (SELECT COUNT(*) FROM forecasts WHERE submitted = 1) AS submitted,
            (SELECT COUNT(*) FROM forecasts WHERE dry_run = 1 AND forecast IS NOT NULL) AS dry_runs,
            (SELECT COUNT(*) FROM forecasts WHERE submitted = 0 AND error != '') AS failed,
            (SELECT COUNT(*) FROM runs) AS runs"""
        ).fetchone()
        return dict(row)
