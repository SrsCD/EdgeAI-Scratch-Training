"""Offline-first detection events, review history, and sync outbox in SQLite."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import os
import sqlite3
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "runs/stage5h/events.sqlite3"
NAMES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")
CHECKPOINT_ID = "scratch_yolo11n_stage3c_experimental_b16/best.pt:1bb3228630eb609b"

SCHEMA = """
CREATE TABLE IF NOT EXISTS detection_events (
 event_id TEXT PRIMARY KEY,
 timestamp_utc TEXT NOT NULL,
 class_id INTEGER NOT NULL CHECK(class_id BETWEEN 0 AND 5),
 class_name TEXT NOT NULL,
 confidence REAL NOT NULL CHECK(confidence >= 0 AND confidence <= 1),
 x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
 source_id TEXT NOT NULL,
 checkpoint_id TEXT NOT NULL,
 event_type TEXT NOT NULL CHECK(event_type = 'model_detection_unverified'),
 evidence_path TEXT,
 notification_status TEXT NOT NULL CHECK(notification_status IN ('disabled','console_sent')),
 sync_status TEXT NOT NULL CHECK(sync_status = 'local_only')
);
CREATE INDEX IF NOT EXISTS idx_events_time ON detection_events(timestamp_utc);
CREATE INDEX IF NOT EXISTS idx_events_class_time ON detection_events(class_id,timestamp_utc);
"""

STAGE9_SCHEMA = """
CREATE TABLE IF NOT EXISTS event_state (
 event_id TEXT PRIMARY KEY REFERENCES detection_events(event_id),
 device_id TEXT NOT NULL,
 confirmation_seconds REAL NOT NULL DEFAULT 0,
 model_source TEXT NOT NULL DEFAULT 'legacy',
 review_status TEXT NOT NULL DEFAULT 'pending' CHECK(review_status IN ('pending','correct','false_positive','uncertain')),
 reviewer_id TEXT, reviewed_at TEXT, corrected_class TEXT, review_notes TEXT,
 review_version INTEGER NOT NULL DEFAULT 0,
 cloud_review_version INTEGER NOT NULL DEFAULT 0,
 review_dirty INTEGER NOT NULL DEFAULT 0,
 sync_status TEXT NOT NULL DEFAULT 'pending' CHECK(sync_status IN ('pending','synced','failed','conflict')),
 cloud_ack_at TEXT, last_error TEXT, retry_count INTEGER NOT NULL DEFAULT 0,
 next_retry_at TEXT,
 created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
 deleted_at TEXT, local_version INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_state_sync ON event_state(sync_status,next_retry_at);
CREATE INDEX IF NOT EXISTS idx_state_review ON event_state(review_status,deleted_at);
CREATE TABLE IF NOT EXISTS review_history (
 review_id TEXT PRIMARY KEY, event_id TEXT NOT NULL REFERENCES detection_events(event_id),
 review_version INTEGER NOT NULL, review_status TEXT NOT NULL,
 reviewer_id TEXT NOT NULL, reviewed_at TEXT NOT NULL,
 corrected_class TEXT, notes TEXT, origin TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_review_event ON review_history(event_id,review_version);
CREATE TABLE IF NOT EXISTS admin_audit (
 audit_id TEXT PRIMARY KEY, action TEXT NOT NULL, event_id TEXT NOT NULL,
 actor TEXT NOT NULL, timestamp_utc TEXT NOT NULL, detail TEXT
);
CREATE TABLE IF NOT EXISTS review_conflicts (
 event_id TEXT PRIMARY KEY REFERENCES detection_events(event_id),
 remote_json TEXT NOT NULL, detected_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS platform_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def validate_event(class_id, confidence, xyxy, source_id):
    if type(class_id) is not int or not 0 <= class_id < 6:
        raise ValueError("Invalid class ID")
    if not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("Invalid confidence")
    if len(xyxy) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in xyxy):
        raise ValueError("Invalid bounding box")
    x1, y1, x2, y2 = xyxy
    if not (0 <= x1 < x2 and 0 <= y1 < y2):
        raise ValueError("Bounding box must have positive area")
    if not source_id or not isinstance(source_id, str):
        raise ValueError("Source identifier is required")


class EventStore:
    def __init__(self, path: Path = DEFAULT_DB, checkpoint_id: str = CHECKPOINT_ID):
        self.path = Path(path).resolve()
        self.checkpoint_id = checkpoint_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=5)
        self.db.row_factory = sqlite3.Row
        try:
            self.db.execute("PRAGMA busy_timeout=5000")
            self.db.execute("PRAGMA journal_mode=WAL")
            version = self.db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, 1, 2):
                raise RuntimeError(f"Unsupported event database schema version {version}")
            exists = self.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='detection_events'").fetchone()
            if exists:
                columns = {row[1] for row in self.db.execute("PRAGMA table_info(detection_events)")}
                required = {"event_id", "timestamp_utc", "class_id", "class_name", "confidence",
                            "x1", "y1", "x2", "y2", "source_id", "checkpoint_id",
                            "event_type", "evidence_path", "notification_status", "sync_status"}
                if not required <= columns:
                    raise RuntimeError("Existing detection_events table has an incompatible schema")
            self.db.executescript(SCHEMA)
            self.db.executescript(STAGE9_SCHEMA)
            configured_device_id = os.environ.get("EDGEAI_DEVICE_ID")
            device_id = configured_device_id or "local-device"
            self.db.execute("INSERT OR IGNORE INTO platform_settings VALUES ('device_id',?)", (device_id,))
            current_device_id = self.get_setting("device_id")
            if configured_device_id and current_device_id != configured_device_id:
                if self.db.execute("SELECT 1 FROM event_state WHERE cloud_ack_at IS NOT NULL LIMIT 1").fetchone():
                    raise RuntimeError("Cannot change device ID after cloud acknowledgement")
                self.db.execute("UPDATE event_state SET device_id=?", (configured_device_id,))
                self.db.execute("UPDATE platform_settings SET value=? WHERE key='device_id'", (configured_device_id,))
                device_id = configured_device_id
            self.db.execute("""INSERT OR IGNORE INTO event_state
                (event_id,device_id,model_source,created_at,updated_at)
                SELECT event_id,?,checkpoint_id,timestamp_utc,timestamp_utc FROM detection_events""", (device_id,))
            self.db.execute("PRAGMA user_version=2")
            self.db.commit()
        except Exception:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def add(self, *, class_id: int, confidence: float, xyxy, source_id: str,
            cooldown: float, evidence_path: str | None = None,
            notification_status: str = "disabled", now: datetime | None = None,
            confirmation_seconds: float = 0, model_source: str | None = None) -> str | None:
        validate_event(class_id, confidence, xyxy, source_id)
        if not math.isfinite(cooldown) or cooldown < 0:
            raise ValueError("Cooldown must be finite and nonnegative")
        if notification_status not in ("disabled", "console_sent"):
            raise ValueError("Invalid notification status")
        if not math.isfinite(confirmation_seconds) or confirmation_seconds < 0:
            raise ValueError("Invalid confirmation duration")
        instant = now or datetime.now(timezone.utc)
        if instant.tzinfo is None or instant.utcoffset() is None:
            raise ValueError("Timestamp must include a timezone")
        instant = instant.astimezone(timezone.utc)
        event_id = str(uuid4())
        with self.db:
            # SQLite serialization plus persisted timestamps makes cooldown
            # effective across process restarts. One event per class/source.
            previous = self.db.execute(
                "SELECT timestamp_utc FROM detection_events WHERE class_id=? AND source_id=? "
                "ORDER BY timestamp_utc DESC LIMIT 1", (class_id, source_id)).fetchone()
            if previous and (instant - datetime.fromisoformat(previous[0])).total_seconds() < cooldown:
                return None
            self.db.execute("""INSERT INTO detection_events
                (event_id,timestamp_utc,class_id,class_name,confidence,x1,y1,x2,y2,
                 source_id,checkpoint_id,event_type,evidence_path,notification_status,sync_status)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,'model_detection_unverified',?,?,'local_only')""",
                (event_id, instant.isoformat(timespec="milliseconds"), class_id, NAMES[class_id],
                 float(confidence), *map(float, xyxy), source_id, self.checkpoint_id,
                 evidence_path, notification_status))
            device_id = self.get_setting("device_id", "local-device")
            self.db.execute("""INSERT INTO event_state
                (event_id,device_id,confirmation_seconds,model_source,created_at,updated_at)
                VALUES (?,?,?,?,?,?)""", (event_id, device_id, confirmation_seconds,
                model_source or self.checkpoint_id, instant.isoformat(timespec="milliseconds"),
                instant.isoformat(timespec="milliseconds")))
        return event_id

    def get_setting(self, key, default=None):
        row = self.db.execute("SELECT value FROM platform_settings WHERE key=?", (key,)).fetchone()
        return row[0] if row else default

    def set_setting(self, key, value):
        if key not in ("device_id", "confirmation_seconds", "cooldown_seconds"):
            raise ValueError("Unknown setting")
        with self.db:
            if key == "device_id" and str(value) != self.get_setting("device_id"):
                if self.db.execute("SELECT 1 FROM event_state WHERE cloud_ack_at IS NOT NULL LIMIT 1").fetchone():
                    raise ValueError("Device ID cannot change after cloud acknowledgement")
                self.db.execute("UPDATE event_state SET device_id=?", (str(value),))
            self.db.execute("INSERT INTO platform_settings VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                            (key, str(value)))

    def review(self, event_id, status, reviewer_id, corrected_class=None, notes="", *, now=None):
        if status not in ("correct", "false_positive", "uncertain") or not reviewer_id:
            raise ValueError("Invalid review")
        if corrected_class and corrected_class not in NAMES:
            raise ValueError("Unknown corrected class")
        instant = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat(timespec="milliseconds")
        with self.db:
            row = self.db.execute("SELECT review_version FROM event_state WHERE event_id=? AND deleted_at IS NULL",
                                  (event_id,)).fetchone()
            if row is None:
                raise ValueError("Event not found")
            version = row[0] + 1
            self.db.execute("""UPDATE event_state SET review_status=?,reviewer_id=?,reviewed_at=?,
                corrected_class=?,review_notes=?,review_version=?,review_dirty=1,
                updated_at=?,local_version=local_version+1 WHERE event_id=?""",
                (status, reviewer_id, instant, corrected_class, notes, version, instant, event_id))
            self.db.execute("INSERT INTO review_history VALUES (?,?,?,?,?,?,?,?,?)",
                            (str(uuid4()), event_id, version, status, reviewer_id, instant,
                             corrected_class, notes, "local"))

    def soft_delete(self, event_ids, actor="local-operator", *, now=None):
        instant = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat(timespec="milliseconds")
        count = 0
        with self.db:
            for event_id in dict.fromkeys(event_ids):
                changed = self.db.execute("""UPDATE event_state SET deleted_at=?,updated_at=?,
                    sync_status='pending',local_version=local_version+1 WHERE event_id=? AND deleted_at IS NULL""",
                    (instant, instant, event_id)).rowcount
                if changed:
                    self.db.execute("INSERT INTO admin_audit VALUES (?,?,?,?,?,?)",
                                    (str(uuid4()), "soft_delete", event_id, actor, instant, None))
                    count += 1
        return count

    def resolve_conflict(self, event_id, strategy):
        """Explicitly accept cloud review or rebase the local review on its version."""
        import json
        if strategy not in ("cloud", "local"):
            raise ValueError("Unknown conflict strategy")
        with self.db:
            row = self.db.execute("SELECT remote_json FROM review_conflicts WHERE event_id=?", (event_id,)).fetchone()
            if row is None:
                raise ValueError("No cloud review snapshot available for this conflict")
            remote = json.loads(row[0])
            if strategy == "cloud":
                self.db.execute("""UPDATE event_state SET review_status=?,reviewer_id=?,reviewed_at=?,
                    corrected_class=?,review_notes=?,review_version=?,cloud_review_version=?,review_dirty=0,
                    sync_status='synced',last_error=NULL,local_version=local_version+1 WHERE event_id=?""",
                    (remote["review_status"], remote.get("reviewer_id"), remote.get("reviewed_at"),
                     remote.get("corrected_class"), remote.get("review_notes"),
                     remote["review_version"], remote["review_version"], event_id))
            else:
                self.db.execute("""UPDATE event_state SET cloud_review_version=?,sync_status='pending',
                    last_error=NULL,next_retry_at=NULL,retry_count=0,review_dirty=1,
                    local_version=local_version+1 WHERE event_id=?""",
                    (remote["review_version"], event_id))
            self.db.execute("DELETE FROM review_conflicts WHERE event_id=?", (event_id,))

    def set_evidence(self, event_id: str, path: Path):
        with self.db:
            self.db.execute("UPDATE detection_events SET evidence_path=? WHERE event_id=?",
                            (str(path.resolve()), event_id))


def read_events(path: Path, class_name: str = "", start: str = "", end: str = ""):
    """Read-only filtered rows and counts; date bounds are YYYY-MM-DD UTC."""
    if class_name and class_name not in NAMES:
        raise ValueError("Unknown class filter")
    for value in (start, end):
        if value:
            datetime.strptime(value, "%Y-%m-%d")
    path = Path(path).resolve()
    if not path.is_file():
        return []
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA query_only=ON")
        where, params = [], []
        if class_name:
            where.append("e.class_name=?"); params.append(class_name)
        if start:
            where.append("e.timestamp_utc>=?"); params.append(start + "T")
        if end:
            next_day = datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1)
            where.append("e.timestamp_utc<?"); params.append(next_day.strftime("%Y-%m-%dT"))
        where.append("s.deleted_at IS NULL")
        sql = """SELECT e.*,s.device_id,s.confirmation_seconds,s.model_source,s.review_status,
            s.reviewer_id,s.reviewed_at,s.corrected_class,s.review_notes,s.review_version,
            s.cloud_review_version,s.review_dirty,s.sync_status AS current_sync_status,
            s.cloud_ack_at,s.last_error,s.retry_count,s.next_retry_at,s.created_at,
            s.updated_at,s.deleted_at,s.local_version
            FROM detection_events e JOIN event_state s USING(event_id)""" + " WHERE " + " AND ".join(where)
        rows = []
        for row in db.execute(sql + " ORDER BY e.timestamp_utc DESC", params):
            item = dict(row)
            item["sync_status"] = item.pop("current_sync_status")
            rows.append(item)
        return rows
    finally:
        db.close()
