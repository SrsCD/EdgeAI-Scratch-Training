"""Real dashboard HTTP security checks using only a disposable database."""
import http.client
from contextlib import closing
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stage5h_events import EventStore


class DashboardHTTPSecurityTests(unittest.TestCase):
    def test_real_server_same_origin_admin_and_tombstone(self):
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "events.sqlite3"
            with EventStore(database) as store:
                event_id = store.add(class_id=0, confidence=.9, xyxy=(1, 2, 20, 30),
                                     source_id="synthetic-http-security-test", cooldown=0)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            env = os.environ.copy()
            env.pop("EDGEAI_SYNC_URL", None)
            env.pop("EDGEAI_DEVICE_TOKEN", None)
            process = subprocess.Popen(
                [sys.executable, "-u", str(ROOT / "scripts" / "stage5h_history.py"),
                 "--database", str(database), "--port", str(port)],
                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True)
            try:
                startup = process.stdout.readline()
                token_line = process.stdout.readline()
                self.assertIn(str(database).lower(), startup.lower())
                self.assertTrue(token_line.startswith("Local admin token for clear/settings: "))
                token = token_line.partition(": ")[2].strip()
                self.assertTrue(token)

                def request(host, path, method="POST", body=None, *, origin=True,
                            referer=True, fetch_site="same-origin", admin_token=None,
                            host_header=None, content_type="application/json"):
                    authority = f"{host}:{port}"
                    headers = {"Host": host_header or authority}
                    if content_type is not None:
                        headers["Content-Type"] = content_type
                    if origin is not None and origin is not False:
                        headers["Origin"] = f"http://{authority}" if origin is True else origin
                    if referer is not None and referer is not False:
                        headers["Referer"] = f"http://{authority}/" if referer is True else referer
                    if fetch_site is not None:
                        headers["Sec-Fetch-Site"] = fetch_site
                    if admin_token is not None:
                        headers["X-Edge-Admin-Token"] = admin_token
                    connection = http.client.HTTPConnection(host, port, timeout=3)
                    try:
                        connection.request(method, path,
                                           body=json.dumps(body if body is not None else {}).encode()
                                           if method == "POST" else None,
                                           headers=headers)
                        response = connection.getresponse()
                        payload = response.read()
                        return response.status, json.loads(payload) if payload else None
                    finally:
                        connection.close()

                valid = dict(origin=True, referer=True, fetch_site="same-origin")
                self.assertEqual(request("127.0.0.1", "/api/version", method="GET"),
                                 (200, {"server_version": "stage9-admin-verify-v4",
                                        "admin_verify": True}))
                self.assertEqual(request("127.0.0.1", "/api/admin/verify",
                                         admin_token=token, **valid), (200, {"verified": True}))
                self.assertEqual(request("127.0.0.1", "/api/admin/verify",
                                         admin_token="intentionally-invalid", **valid),
                                 (403, {"error": "Admin token rejected by this dashboard server"}))
                self.assertEqual(request("127.0.0.1", "/api/admin/verify", **valid),
                                 (403, {"error": "Admin token header missing; reload the dashboard"}))
                self.assertEqual(request("127.0.0.1", "/api/admin/verify",
                                         origin="http://evil.example", admin_token=token),
                                 (403, {"error": "Local dashboard request required"}))
                self.assertEqual(request("127.0.0.1", "/api/admin/verify",
                                         referer="http://evil.example/", admin_token=token),
                                 (403, {"error": "Local dashboard request required"}))
                self.assertEqual(request("127.0.0.1", "/api/admin/verify",
                                         fetch_site="cross-site", admin_token=token),
                                 (403, {"error": "Local dashboard request required"}))
                self.assertEqual(request("127.0.0.1", "/api/admin/verify",
                                         host_header=f"evil.example:{port}", admin_token=token),
                                 (403, {"error": "Local dashboard request required"}))
                self.assertEqual(request("127.0.0.1", "/api/admin/verify", origin=False,
                                         referer=False, fetch_site=None, admin_token=token),
                                 (403, {"error": "Local dashboard request required"}))
                self.assertEqual(request("127.0.0.1", "/api/admin/verify",
                                         admin_token=token, content_type="text/plain"),
                                 (415, {"error": "JSON Content-Type required"}))
                self.assertEqual(request("localhost", "/api/admin/verify",
                                         admin_token=token, **valid), (200, {"verified": True}))
                self.assertEqual(request("localhost", "/api/admin/verify",
                                         admin_token="intentionally-invalid", **valid),
                                 (403, {"error": "Admin token rejected by this dashboard server"}))
                self.assertEqual(request("127.0.0.1", "/api/delete",
                                         body={"event_ids": [event_id], "actor": "test-operator"},
                                         admin_token=token, **valid), (200, {"deleted": 1}))
                self.assertEqual(request("127.0.0.1", "/api/state", method="GET")[1]["events"], [])
                with closing(sqlite3.connect(database)) as db:
                    row = db.execute("SELECT deleted_at,sync_status FROM event_state WHERE event_id=?",
                                     (event_id,)).fetchone()
                    self.assertIsNotNone(row[0])
                    self.assertEqual(row[1], "pending")
                    audit = db.execute("SELECT action,actor FROM admin_audit WHERE event_id=?",
                                       (event_id,)).fetchone()
                    self.assertEqual(audit, ("soft_delete", "test-operator"))
            finally:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                process.stdout.close()


if __name__ == "__main__":
    unittest.main()
