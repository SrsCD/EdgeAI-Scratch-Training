"""Offline-first SQLite outbox and authenticated Supabase Edge Function transport."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import threading
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from stage5h_events import DEFAULT_DB, EventStore


def utcnow():
    return datetime.now(timezone.utc)


class CloudTransport:
    def __init__(self, url=None, token=None):
        self.url = (url or os.environ.get("EDGEAI_SYNC_URL", "")).rstrip("/")
        self.token = token or os.environ.get("EDGEAI_DEVICE_TOKEN", "")
        if self.url and not self.url.startswith("https://"):
            raise ValueError("EDGEAI_SYNC_URL must use HTTPS")

    @property
    def configured(self):
        return bool(self.url and self.token)

    def exchange(self, payload):
        if not self.configured:
            raise RuntimeError("Cloud sync is not configured")
        request = Request(self.url, data=json.dumps(payload).encode(), method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"})
        with urlopen(request, timeout=12) as response:
            return json.load(response)


class SyncWorker:
    def __init__(self, database=DEFAULT_DB, transport=None, interval=15, clock=utcnow):
        self.database = Path(database)
        self.transport = transport or CloudTransport()
        self.interval = interval
        self.clock = clock
        self.wake = threading.Event()
        self.stop = threading.Event()
        self._force_lock = threading.Lock()
        self._force_next = False
        self.thread = None

    def start(self):
        if self.thread is None:
            self.thread = threading.Thread(target=self._loop, daemon=True, name="edgeai-cloud-sync")
            self.thread.start()

    def trigger(self, force=True):
        if force:
            with self._force_lock:
                self._force_next = True
        self.wake.set()

    def close(self):
        self.stop.set()
        self.wake.set()
        if self.thread:
            self.thread.join(timeout=15)

    def _loop(self):
        while not self.stop.is_set():
            if self.transport.configured:
                try:
                    with self._force_lock:
                        force = self._force_next
                        self._force_next = False
                    self.sync_once(force=force)
                except Exception:
                    pass  # Failure state is persisted by sync_once.
            self.wake.wait(self.interval)
            self.wake.clear()

    def sync_once(self, *, force=False):
        if not self.transport.configured:
            return {"connectivity": "unconfigured", "uploaded": 0}
        now = self.clock().astimezone(timezone.utc)
        with EventStore(self.database) as store:
            rows = store.db.execute("""SELECT e.*,s.device_id,s.confirmation_seconds,s.model_source,
                s.deleted_at,s.local_version,s.review_status,s.reviewer_id,s.reviewed_at,
                s.corrected_class,s.review_notes,s.review_version,s.cloud_review_version,
                s.review_dirty,s.sync_status,s.retry_count
                FROM detection_events e JOIN event_state s USING(event_id)
                WHERE (s.sync_status != 'synced' OR s.review_dirty=1)
                  AND s.sync_status != 'conflict'
                  AND (? OR s.next_retry_at IS NULL OR s.next_retry_at<=?)
                ORDER BY e.timestamp_utc LIMIT 100""", (int(force), now.isoformat())).fetchall()
            events = []
            for row in rows:
                d = dict(row)
                item = {key: d[key] for key in (
                    "event_id", "device_id", "timestamp_utc", "class_id", "class_name",
                    "confidence", "x1", "y1", "x2", "y2", "source_id", "checkpoint_id",
                    "model_source", "confirmation_seconds", "deleted_at", "local_version",
                    "review_status", "reviewer_id", "reviewed_at", "corrected_class",
                    "review_notes", "review_version", "cloud_review_version", "review_dirty")}
                if d["review_dirty"]:
                    review = store.db.execute("SELECT review_id FROM review_history WHERE event_id=? ORDER BY reviewed_at DESC LIMIT 1",
                                              (d["event_id"],)).fetchone()
                    item["review_id"] = review[0] if review else None
                events.append(item)
            cursor = store.get_setting("last_sync_cursor", "1970-01-01T00:00:00+00:00")
            payload = {"device_id": store.get_setting("device_id", "local-device"),
                       "events": events, "since": cursor,
                       "since_id": store.get_setting("last_sync_cursor_id")}
            try:
                result = self.transport.exchange(payload)
            except Exception as exc:
                message = str(exc)[:300]
                with store.db:
                    for row in rows:
                        attempts = row["retry_count"] + 1
                        delay = min(300, 2 ** min(attempts, 8))
                        retry = (now + timedelta(seconds=delay)).isoformat()
                        store.db.execute("""UPDATE event_state SET sync_status='failed',last_error=?,
                            retry_count=?,next_retry_at=? WHERE event_id=?""",
                            (message, attempts, retry, row["event_id"]))
                    store.db.execute("INSERT INTO platform_settings VALUES ('connectivity',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                                     ("offline",))
                    store.db.execute("INSERT INTO platform_settings VALUES ('connectivity_checked_at',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                                     (now.isoformat(),))
                return {"connectivity": "offline", "uploaded": 0, "error": message}
            acked = {item["event_id"]: item for item in result.get("acks", [])}
            with store.db:
                for row in rows:
                    ack = acked.get(row["event_id"])
                    if ack is None:
                        continue
                    if ack.get("conflict"):
                        store.db.execute("UPDATE event_state SET sync_status='conflict',last_error=? WHERE event_id=?",
                                         ("Cloud review changed; resolve manually", row["event_id"]))
                        if ack.get("remote"):
                            store.db.execute("""INSERT INTO review_conflicts VALUES (?,?,?)
                                ON CONFLICT(event_id) DO UPDATE SET remote_json=excluded.remote_json,
                                detected_at=excluded.detected_at""",
                                (row["event_id"], json.dumps(ack["remote"]), now.isoformat()))
                            for review in ack["remote"].get("reviews", []):
                                store.db.execute("""INSERT OR IGNORE INTO review_history
                                    (review_id,event_id,review_version,review_status,reviewer_id,reviewed_at,corrected_class,notes,origin)
                                    VALUES (?,?,?,?,?,?,?,?,?)""", (review["review_id"], row["event_id"],
                                    review["review_version"], review["review_status"], review["reviewer_id"],
                                    review["reviewed_at"], review.get("corrected_class"), review.get("notes"), "cloud"))
                    else:
                        store.db.execute("""UPDATE event_state SET sync_status='synced',cloud_ack_at=?,
                            cloud_review_version=?,review_dirty=0,last_error=NULL,retry_count=0,next_retry_at=NULL
                            WHERE event_id=? AND local_version=?""", (now.isoformat(),
                            ack.get("review_version", row["cloud_review_version"]),
                            row["event_id"], row["local_version"]))
                for remote in result.get("changes", []):
                    local = store.db.execute("SELECT * FROM event_state WHERE event_id=?", (remote["event_id"],)).fetchone()
                    if local is None:
                        continue
                    if remote.get("deleted_at") and not local["deleted_at"]:
                        store.db.execute("""UPDATE event_state SET deleted_at=?,sync_status='synced',
                            updated_at=?,local_version=local_version+1 WHERE event_id=?""",
                            (remote["deleted_at"], now.isoformat(), remote["event_id"]))
                        store.db.execute("INSERT INTO admin_audit VALUES (?,?,?,?,?,?)",
                                         (remote.get("audit_id", remote["event_id"] + ":cloud-delete"),
                                          "cloud_delete", remote["event_id"], "cloud", now.isoformat(), None))
                    elif remote.get("review_version", 0) > local["cloud_review_version"]:
                        if local["review_dirty"]:
                            store.db.execute("UPDATE event_state SET sync_status='conflict',last_error=? WHERE event_id=?",
                                             ("Concurrent local and cloud review", remote["event_id"]))
                            store.db.execute("""INSERT INTO review_conflicts VALUES (?,?,?)
                                ON CONFLICT(event_id) DO UPDATE SET remote_json=excluded.remote_json,
                                detected_at=excluded.detected_at""",
                                (remote["event_id"], json.dumps(remote), now.isoformat()))
                        else:
                            store.db.execute("""UPDATE event_state SET review_status=?,reviewer_id=?,
                                reviewed_at=?,corrected_class=?,review_notes=?,review_version=?,
                                cloud_review_version=?,updated_at=? WHERE event_id=?""",
                                (remote["review_status"], remote.get("reviewer_id"), remote.get("reviewed_at"),
                                 remote.get("corrected_class"), remote.get("review_notes"),
                                 remote["review_version"], remote["review_version"], now.isoformat(),
                                 remote["event_id"]))
                    for review in remote.get("reviews", []):
                        store.db.execute("""INSERT OR IGNORE INTO review_history
                            (review_id,event_id,review_version,review_status,reviewer_id,reviewed_at,corrected_class,notes,origin)
                            VALUES (?,?,?,?,?,?,?,?,?)""", (review["review_id"], remote["event_id"],
                            review["review_version"], review["review_status"], review["reviewer_id"],
                            review["reviewed_at"], review.get("corrected_class"), review.get("notes"), "cloud"))
                for key, value in (("connectivity", "online"), ("last_successful_sync", now.isoformat()),
                                   ("connectivity_checked_at", now.isoformat()),
                                   ("last_sync_cursor", result.get("server_time", now.isoformat())),
                                   ("last_sync_cursor_id", result.get("server_id") or "")):
                    store.db.execute("INSERT INTO platform_settings VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                                     (key, value))
            return {"connectivity": "online", "uploaded": len(acked)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    worker = SyncWorker(args.database)
    if args.once:
        print(worker.sync_once(force=True))
    else:
        worker.start()
        try:
            while True:
                worker.stop.wait(3600)
        except KeyboardInterrupt:
            worker.close()
