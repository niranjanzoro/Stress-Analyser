"""
storage.py
----------
Local-only SQLite persistence for optional assessment history and consent.
All queries use parameterized SQL. No external network calls, no telemetry,
and no logging of assessment answers or free-text notes.
"""

import csv
import io
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .config import ROOT, ensure_directories

CONSENT_VERSION = "1.0"
DEFAULT_DB_PATH = ROOT / "data" / "local_wellbeing.sqlite3"
DEFAULT_RETENTION_DAYS = 365


class ConsentRequiredError(PermissionError):
    """Raised when attempting to save personal assessment data without explicit consent."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_utc(ts_str: str) -> datetime:
    text = ts_str[:-1] + "+00:00" if ts_str.endswith("Z") else ts_str
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _get_env_retention_days() -> int:
    raw = os.environ.get("RETENTION_DAYS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    return DEFAULT_RETENTION_DAYS


def get_db_path() -> Path:
    env_path = os.environ.get("WELLBEING_DB_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


class LocalWellbeingStore:
    """Single-profile local SQLite store with explicit opt-in consent."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        now_fn: Optional[Callable[[], datetime]] = None,
    ) -> None:
        ensure_directories()
        self.db_path = Path(db_path) if db_path is not None else get_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._now_fn = now_fn or _utc_now
        self._init_schema()
        self.purge_expired()

    def _now_utc(self) -> datetime:
        dt = self._now_fn()
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    def _utc_now_iso(self) -> str:
        return self._now_utc().isoformat()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS consent_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    consent_version TEXT NOT NULL,
                    consented INTEGER NOT NULL,
                    timestamp_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS assessments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_utc TEXT NOT NULL,
                    target TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    probabilities_json TEXT NOT NULL,
                    acceptance_status TEXT NOT NULL,
                    note TEXT DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def record_consent(self, consented: bool, version: str = CONSENT_VERSION) -> Dict[str, Any]:
        """Record explicit opt-in or opt-out consent with version and UTC timestamp."""
        ts = self._utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO consent_log (consent_version, consented, timestamp_utc) VALUES (?, ?, ?)",
                (version, 1 if consented else 0, ts),
            )
        return {"consent_version": version, "consented": bool(consented), "timestamp_utc": ts}

    def get_consent_status(self) -> Dict[str, Any]:
        """Return latest consent record, or default unconsented state."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT consent_version, consented, timestamp_utc FROM consent_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return {"consented": False, "consent_version": CONSENT_VERSION, "timestamp_utc": None}
        return {
            "consented": bool(row["consented"]),
            "consent_version": row["consent_version"],
            "timestamp_utc": row["timestamp_utc"],
        }

    def save_assessment(
        self,
        *,
        target: str,
        predicted_label: str,
        class_probabilities: Dict[str, float],
        acceptance_status: str,
        note: str = "",
    ) -> Dict[str, Any]:
        """Save an assessment summary only if explicit consent is active."""
        status = self.get_consent_status()
        if not status["consented"]:
            raise ConsentRequiredError(
                "Explicit opt-in consent is required before saving assessment history locally."
            )
        ts = self._utc_now_iso()
        clean_note = (note or "")[:500]
        probs_json = json.dumps(class_probabilities, sort_keys=True)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO assessments (
                    created_utc, target, predicted_label, probabilities_json, acceptance_status, note
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, target, predicted_label, probs_json, acceptance_status, clean_note),
            )
            record_id = cur.lastrowid
        return {
            "id": record_id,
            "created_utc": ts,
            "target": target,
            "predicted_label": predicted_label,
            "class_probabilities": class_probabilities,
            "acceptance_status": acceptance_status,
            "note": clean_note,
        }

    def effective_retention_days(self) -> int:
        """Return active retention period in days (stored setting, env RETENTION_DAYS, or 365)."""
        stored = self.get_retention_days()
        if stored is not None and stored >= 1:
            return stored
        return _get_env_retention_days()

    def _is_expired(self, created_utc: str, now_utc: Optional[datetime] = None) -> bool:
        now = now_utc or self._now_utc()
        created_dt = _parse_utc(created_utc)
        return (now - created_dt) > timedelta(days=self.effective_retention_days())

    def purge_expired(self) -> int:
        """Delete expired assessment records (age > retention_days) and return count."""
        now = self._now_utc()
        with self._connect() as conn:
            rows = conn.execute("SELECT id, created_utc FROM assessments").fetchall()
            expired_ids = [row["id"] for row in rows if self._is_expired(row["created_utc"], now)]
            if not expired_ids:
                return 0
            placeholders = ",".join("?" for _ in expired_ids)
            cur = conn.execute(f"DELETE FROM assessments WHERE id IN ({placeholders})", expired_ids)
            return int(cur.rowcount)

    def list_assessments(self) -> List[Dict[str, Any]]:
        """Return non-expired locally saved assessment summaries (newest first)."""
        now = self._now_utc()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_utc, target, predicted_label, probabilities_json, acceptance_status, note
                FROM assessments
                ORDER BY id DESC
                """
            ).fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            if self._is_expired(row["created_utc"], now):
                continue
            results.append(
                {
                    "id": row["id"],
                    "created_utc": row["created_utc"],
                    "target": row["target"],
                    "predicted_label": row["predicted_label"],
                    "class_probabilities": json.loads(row["probabilities_json"]),
                    "acceptance_status": row["acceptance_status"],
                    "note": row["note"] or "",
                }
            )
        return results

    def update_note(self, record_id: int, note: str) -> bool:
        """Update the optional note on an existing local assessment record."""
        clean_note = (note or "")[:500]
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE assessments SET note = ? WHERE id = ?",
                (clean_note, int(record_id)),
            )
            return cur.rowcount > 0

    def delete_assessment(self, record_id: int) -> bool:
        """Delete a single saved assessment record by ID."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM assessments WHERE id = ?", (int(record_id),))
            return cur.rowcount > 0

    def set_retention_days(self, days: Optional[int]) -> None:
        """Store optional retention setting in days (None clears the setting)."""
        with self._connect() as conn:
            if days is None:
                conn.execute("DELETE FROM settings WHERE key = ?", ("retention_days",))
            else:
                conn.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    ("retention_days", str(int(days))),
                )

    def get_retention_days(self) -> Optional[int]:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", ("retention_days",)).fetchone()
        return int(row["value"]) if row else None

    def export_json(self) -> Dict[str, Any]:
        """Export all local user data (consent, retention setting, assessments) as JSON-ready dict."""
        return {
            "exported_utc": self._utc_now_iso(),
            "consent": self.get_consent_status(),
            "retention_days": self.effective_retention_days(),
            "assessments": self.list_assessments(),
        }

    def export_csv(self) -> str:
        """Export all locally saved assessments as CSV text."""
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["id", "created_utc", "target", "predicted_label", "acceptance_status", "class_probabilities", "note"])
        for item in self.list_assessments():
            writer.writerow(
                [
                    item["id"],
                    item["created_utc"],
                    item["target"],
                    item["predicted_label"],
                    item["acceptance_status"],
                    json.dumps(item["class_probabilities"], sort_keys=True),
                    item["note"],
                ]
            )
        return buf.getvalue()

    def delete_all_data(self) -> Dict[str, int]:
        """Irreversibly delete all assessments, consent records, and settings from local SQLite."""
        with self._connect() as conn:
            a_del = conn.execute("DELETE FROM assessments").rowcount
            c_del = conn.execute("DELETE FROM consent_log").rowcount
            s_del = conn.execute("DELETE FROM settings").rowcount
        return {
            "deleted_assessments": int(a_del),
            "deleted_consent_records": int(c_del),
            "deleted_settings": int(s_del),
        }
