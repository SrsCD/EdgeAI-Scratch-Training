"""Local monitoring dashboard, review workflow, and optional cloud sync."""
from __future__ import annotations

import argparse
import json
import hmac
import ipaddress
import secrets
from datetime import datetime, timezone
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
import sqlite3
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from stage5h_events import DEFAULT_DB, read_events
from stage5h_events import EventStore
from stage9_sync import SyncWorker

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
SERVER_VERSION = "stage9-admin-verify-v4"


def csv_text(rows):
    fields = ("event_id", "timestamp_utc", "class_id", "class_name", "confidence",
              "x1", "y1", "x2", "y2", "source_id", "checkpoint_id", "event_type",
              "evidence_path", "notification_status", "sync_status")
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def html_page(all_rows, rows, selected, start, end):
    page = (DASHBOARD / "index.html").read_text(encoding="utf-8")
    return page.replace("</body>",
        f'<span hidden>Total events: {len(all_rows)} · Filtered events: {len(rows)}</span></body>')


def make_handler(database: Path, worker=None, admin_token=None):
    admin_token = admin_token or secrets.token_urlsafe(24)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            target = urlsplit(self.path)
            if target.path == "/api/version":
                self.json_response({"server_version": SERVER_VERSION, "admin_verify": True})
                return
            if target.path in ("/dashboard.css", "/dashboard.js"):
                file = DASHBOARD / target.path.lstrip("/")
                self.respond(file.read_bytes(), "text/css" if file.suffix == ".css" else "text/javascript")
                return
            if target.path == "/api/state":
                try:
                    with EventStore(database) as store:
                        settings = {key: store.get_setting(key, default) for key, default in
                                    (("device_id", "local-device"), ("confirmation_seconds", "8"),
                                     ("cooldown_seconds", "20"))}
                        settings["confirmation_seconds"] = float(settings["confirmation_seconds"])
                        settings["cooldown_seconds"] = float(settings["cooldown_seconds"])
                        counts = {row[0]: row[1] for row in store.db.execute(
                            "SELECT sync_status,count(*) FROM event_state GROUP BY sync_status")}
                        failed_items = [dict(row) for row in store.db.execute("""SELECT s.event_id,
                            e.class_name,s.sync_status,s.last_error,s.deleted_at
                            FROM event_state s JOIN detection_events e USING(event_id)
                            WHERE s.sync_status IN ('failed','conflict') ORDER BY e.timestamp_utc DESC LIMIT 100""")]
                        configured = bool(worker and worker.transport.configured)
                        checked = store.get_setting("connectivity_checked_at")
                        fresh = bool(checked and (datetime.now(timezone.utc) -
                            datetime.fromisoformat(checked)).total_seconds() <= 60)
                        if not configured:
                            connectivity = "not configured"
                        elif fresh:
                            connectivity = store.get_setting("connectivity", "checking")
                        elif counts.get("failed", 0) or counts.get("conflict", 0):
                            connectivity = "error"
                        elif counts.get("pending", 0):
                            connectivity = "sync pending"
                        else:
                            connectivity = "checking"
                        sync = {"connectivity": connectivity,
                                "last_successful_sync": store.get_setting("last_successful_sync"),
                                "pending": counts.get("pending", 0), "failed": counts.get("failed", 0),
                                "conflicts": counts.get("conflict", 0),
                                "configured": configured}
                    self.json_response({"events": read_events(database), "settings": settings,
                                        "sync": sync, "failed_items": failed_items,
                                        "database": str(database)})
                except (OSError, sqlite3.Error, ValueError) as exc:
                    self.json_response({"error": str(exc)}, 500)
                return
            if target.path == "/api/reviews":
                event_id = parse_qs(target.query).get("event_id", [""])[0]
                try:
                    event_id = str(UUID(event_id))
                    with EventStore(database) as store:
                        rows = [dict(r) for r in store.db.execute(
                            "SELECT * FROM review_history WHERE event_id=? ORDER BY review_version,reviewed_at",
                            (event_id,))]
                        conflict = store.db.execute("SELECT remote_json FROM review_conflicts WHERE event_id=?",
                                                    (event_id,)).fetchone()
                    self.json_response({"history": rows,
                                        "conflict": json.loads(conflict[0]) if conflict else None})
                except ValueError:
                    self.json_response({"error": "Invalid event ID"}, 400)
                return
            if target.path.startswith("/evidence/"):
                try:
                    event_id = str(UUID(target.path.removeprefix("/evidence/")))
                    row = next((r for r in read_events(database) if r["event_id"] == event_id), None)
                    allowed = (database.parent / "evidence").resolve()
                    path = Path(row["evidence_path"]).resolve() if row and row["evidence_path"] else None
                    if path is None or path.parent != allowed or path.suffix.lower() != ".jpg":
                        raise ValueError
                    payload = path.read_bytes()
                except (ValueError, OSError):
                    self.send_error(404); return
                self.respond(payload, "image/jpeg"); return
            if target.path not in ("/", "/export.csv"):
                self.send_error(404); return
            params = parse_qs(target.query)
            selected = params.get("class", [""])[0]
            start = params.get("start", [""])[0]
            end = params.get("end", [""])[0]
            try:
                all_rows = read_events(database)
                rows = read_events(database, selected, start, end)
            except (ValueError, OSError, sqlite3.Error) as exc:
                self.send_error(400, str(exc)); return
            if target.path == "/export.csv":
                self.respond(csv_text(rows).encode("utf-8-sig"), "text/csv; charset=utf-8",
                             'attachment; filename="stage5h_events.csv"')
            else:
                page = html_page(all_rows, rows, selected, start, end)
                self.respond(page.encode("utf-8"),
                             "text/html; charset=utf-8")

        def do_POST(self):
            target = urlsplit(self.path)
            host = self.headers.get("Host", "").lower()
            allowed_hosts = {f"127.0.0.1:{self.server.server_port}",
                             f"localhost:{self.server.server_port}"}
            origin = self.headers.get("Origin")
            referer = self.headers.get("Referer")
            fetch_site = self.headers.get("Sec-Fetch-Site")
            referer_url = urlsplit(referer) if referer else None
            local_request = (
                ipaddress.ip_address(self.client_address[0]).is_loopback
                and ipaddress.ip_address(self.server.server_address[0]).is_loopback
                and host in allowed_hosts
                and (origin is None or origin == f"http://{host}")
                and (referer_url is None or
                     (referer_url.scheme == "http" and referer_url.netloc.lower() == host))
                and (fetch_site is None or fetch_site == "same-origin")
                and (origin is not None or referer is not None or fetch_site == "same-origin")
            )
            if not local_request:
                self.json_response({"error": "Local dashboard request required"}, 403); return
            if self.headers.get_content_type() != "application/json":
                self.json_response({"error": "JSON Content-Type required"}, 415); return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 <= length <= 1000000:
                    raise ValueError("Request too large")
                data = json.loads(self.rfile.read(length))
                if target.path in ("/api/delete", "/api/settings", "/api/maintenance", "/api/admin/verify"):
                    provided = self.headers.get("X-Edge-Admin-Token", "")
                    if not provided:
                        self.json_response({"error": "Admin token header missing; reload the dashboard"}, 403); return
                    if not hmac.compare_digest(provided, admin_token):
                        self.json_response({"error": "Admin token rejected by this dashboard server"}, 403); return
                if target.path == "/api/admin/verify":
                    self.json_response({"verified": True}); return
                if target.path == "/api/sync":
                    if worker is None or not worker.transport.configured:
                        self.json_response({"error": "Cloud sync is not configured"}, 409); return
                    worker.trigger()
                    self.json_response({"message": "Sync requested; check status shortly"}); return
                with EventStore(database) as store:
                    if target.path == "/api/maintenance":
                        integrity = store.db.execute("PRAGMA quick_check").fetchone()[0]
                        checkpoint = tuple(store.db.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone())
                        self.json_response({"integrity": integrity, "wal_checkpoint": checkpoint}); return
                    if target.path == "/api/review":
                        store.review(str(UUID(data["event_id"])), data["status"],
                                     data["reviewer_id"], data.get("corrected_class") or None,
                                     data.get("notes", ""))
                        if worker: worker.trigger()
                        self.json_response({"saved": True}); return
                    if target.path == "/api/resolve":
                        store.resolve_conflict(str(UUID(data["event_id"])), data["strategy"])
                        if worker: worker.trigger()
                        self.json_response({"resolved": True}); return
                    if target.path == "/api/delete":
                        ids = [str(UUID(value)) for value in data["event_ids"]]
                        if len(ids) > 100000:
                            raise ValueError("Too many events")
                        count = store.soft_delete(ids, actor=data.get("actor", "local-operator"))
                        if worker: worker.trigger()
                        self.json_response({"deleted": count}); return
                    if target.path == "/api/settings":
                        device = str(data["device_id"]).strip()
                        if not device or len(device) > 100:
                            raise ValueError("Device ID must be 1–100 characters")
                        values = {"device_id": device}
                        for key in ("confirmation_seconds", "cooldown_seconds"):
                            value = float(data[key])
                            if not 0 <= value <= 3600:
                                raise ValueError(f"Invalid {key}")
                            values[key] = value
                        for key, value in values.items(): store.set_setting(key, value)
                        self.json_response({"saved": True}); return
                self.json_response({"error": "Unknown endpoint"}, 404)
            except (KeyError, ValueError, TypeError, sqlite3.Error) as exc:
                self.json_response({"error": str(exc)}, 400)

        def json_response(self, value, status=200):
            payload = json.dumps(value, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def respond(self, payload, content_type, disposition=None):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if disposition:
                self.send_header("Content-Disposition", disposition)
            self.end_headers()
            self.wfile.write(payload)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be 1..65535")
    database = args.database.resolve()
    with EventStore(database):
        pass
    worker = SyncWorker(database)
    worker.start()
    admin_token = secrets.token_urlsafe(24)
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(database, worker, admin_token)) as server:
        print(f"Local history: http://127.0.0.1:{args.port}/  database: {database}")
        print(f"Local admin token for clear/settings: {admin_token}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nHistory viewer stopped.")
        finally:
            worker.close()


if __name__ == "__main__":
    main()
