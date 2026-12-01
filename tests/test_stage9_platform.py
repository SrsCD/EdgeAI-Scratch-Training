"""Deterministic Stage 9 tests; cloud transport is local, not a live deployment."""
from datetime import datetime, timedelta, timezone
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from threading import Thread
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage5h_events import EventStore, read_events, SCHEMA
from stage5h_history import make_handler
from stage9_confirmation import ConfirmationTracker
from stage9_sync import SyncWorker


BOX = (10, 10, 50, 50)
WHEN = datetime(2026, 11, 30, tzinfo=timezone.utc)


class FakeCloud:
    configured = True
    def __init__(self):
        self.online = True
        self.events = {}
        self.changes = {}
        self.calls = 0
        self.timeout_after_insert = False

    def exchange(self, payload):
        self.calls += 1
        if not self.online:
            raise OSError("Network unavailable")
        acks = []
        for event in payload["events"]:
            identifier = event["event_id"]
            if identifier not in self.events:
                self.events[identifier] = dict(event)
            cloud = self.events[identifier]
            if event["deleted_at"]:
                cloud["deleted_at"] = event["deleted_at"]
                self.changes[identifier] = dict(cloud)
            if event["review_dirty"]:
                if cloud.get("review_id") != event.get("review_id"):
                    if cloud.get("review_version", 0) != event["cloud_review_version"]:
                        acks.append({"event_id": identifier, "conflict": True})
                        continue
                    cloud.update(review_status=event["review_status"],
                                 review_version=cloud.get("review_version", 0) + 1,
                                 review_id=event["review_id"])
                    self.changes[identifier] = dict(cloud)
            acks.append({"event_id": identifier, "review_version": cloud.get("review_version", 0)})
        if self.timeout_after_insert:
            self.timeout_after_insert = False
            raise TimeoutError("Response lost after cloud commit")
        return {"acks": acks, "changes": list(self.changes.values()),
                "server_time": "2026-11-30T10:00:00+00:00"}


class ConfirmationTests(unittest.TestCase):
    def test_single_frame_and_stable_eight_seconds(self):
        tracker = ConfirmationTracker(8, 1.5)
        self.assertEqual(tracker.update([(0, .8, BOX)], 0)[0], [])
        self.assertEqual(tracker.update([], 1)[0], [])
        tracker = ConfirmationTracker(8, 1.5)
        for t in range(8):
            self.assertEqual(tracker.update([(0, .8, BOX)], float(t))[0], [])
        confirmed, _ = tracker.update([(0, .8, BOX)], 8.0)
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(tracker.update([(0, .8, BOX)], 8.2)[0], [])

    def test_dropped_frames_class_and_identity(self):
        tracker = ConfirmationTracker(8, 1.5)
        for t, detections in [(0, [(1,.9,BOX)]),(1,[(1,.9,BOX)]),(2,[]),(2.8,[(1,.9,BOX)]),
                              (5,[(1,.9,BOX)]),(8,[(1,.9,BOX)])]:
            confirmed, _ = tracker.update(detections, t)
        # The 2.8s gap from 2.8 to 5 resets identity; no event.
        self.assertEqual(confirmed, [])
        confirmed, _ = tracker.update([(1,.9,BOX)], 13)
        self.assertEqual(confirmed, [])
        tracker = ConfirmationTracker(8, 1.5)
        for t in (0, 1, 2): tracker.update([(1,.9,BOX)], t)
        tracker.update([], 2.5)
        for t in (3, 4, 5, 6, 7): tracker.update([(1,.9,BOX)], t)
        confirmed, _ = tracker.update([(1,.9,BOX)], 8)
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(tracker.update([(2,.9,BOX)], 8.2)[0], [])
        self.assertEqual(tracker.update([(2,.9,(100,100,140,140))], 8.3)[0], [])


class StorageSyncTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "events.sqlite3"
    def tearDown(self): self.tmp.cleanup()
    def add(self):
        with EventStore(self.path) as s:
            return s.add(class_id=3,confidence=.9,xyxy=BOX,source_id="synthetic",cooldown=20,
                         now=WHEN,confirmation_seconds=8,model_source="coco")

    def test_legacy_migration_wal_and_data(self):
        db = sqlite3.connect(self.path)
        db.executescript(SCHEMA)
        identifier = str(uuid4())
        db.execute("""INSERT INTO detection_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (identifier,WHEN.isoformat(),0,"person",.8,*BOX,"legacy","scratch-checkpoint",
             "model_detection_unverified",None,"disabled","local_only"))
        db.execute("PRAGMA user_version=1")
        db.commit(); db.close()
        with EventStore(self.path) as s:
            self.assertEqual(s.db.execute("PRAGMA user_version").fetchone()[0],2)
            self.assertEqual(s.db.execute("PRAGMA journal_mode").fetchone()[0],"wal")
        self.assertEqual(read_events(self.path)[0]["event_id"],identifier)

    def test_device_registration_rebinds_unsynced_events_only(self):
        identifier=self.add()
        with EventStore(self.path) as s:
            s.set_setting("device_id","camera-1")
        self.assertEqual(read_events(self.path)[0]["device_id"],"camera-1")
        with EventStore(self.path) as s:
            s.db.execute("UPDATE event_state SET cloud_ack_at=? WHERE event_id=?",(WHEN.isoformat(),identifier))
            s.db.commit()
            with self.assertRaises(ValueError): s.set_setting("device_id","camera-2")

    def test_offline_restart_retry_idempotence_review_and_delete(self):
        identifier = self.add()
        cloud=FakeCloud(); cloud.online=False
        worker=SyncWorker(self.path,cloud,clock=lambda:WHEN+timedelta(minutes=1))
        self.assertEqual(worker.sync_once()["connectivity"],"offline")
        self.assertEqual(read_events(self.path)[0]["sync_status"],"failed")
        cloud.online=True
        worker=SyncWorker(self.path,cloud,clock=lambda:WHEN+timedelta(minutes=2))
        self.assertEqual(worker.sync_once(force=True)["uploaded"],1)
        self.assertEqual(len(cloud.events),1)
        worker.sync_once(force=True)
        self.assertEqual(len(cloud.events),1)
        with EventStore(self.path) as s:
            s.review(identifier,"correct","tester",notes="Looks right",now=WHEN+timedelta(minutes=3))
        worker.sync_once(force=True)
        self.assertEqual(cloud.events[identifier]["review_status"],"correct")
        cloud.changes[identifier] = dict(cloud.events[identifier], review_status="uncertain",
                                         review_version=2, reviewer_id="cloud-user",
                                         reviewed_at=(WHEN+timedelta(minutes=4)).isoformat(),
                                         corrected_class=None,review_notes="Needs another look")
        worker.sync_once(force=True)
        self.assertEqual(read_events(self.path)[0]["review_status"],"uncertain")
        with EventStore(self.path) as s:
            self.assertEqual(s.soft_delete([identifier],now=WHEN+timedelta(minutes=5)),1)
            self.assertEqual(s.db.execute("SELECT count(*) FROM admin_audit").fetchone()[0],1)
        self.assertEqual(read_events(self.path),[])
        cloud.online=False
        self.assertEqual(worker.sync_once(force=True)["connectivity"],"offline")
        self.assertIsNone(cloud.events[identifier]["deleted_at"])
        cloud.online=True
        worker.sync_once(force=True)
        self.assertIsNotNone(cloud.events[identifier]["deleted_at"])
        with EventStore(self.path) as s:
            self.assertEqual(s.db.execute("SELECT count(*) FROM detection_events").fetchone()[0],1)

    def test_timeout_after_cloud_insert_reuses_uuid(self):
        identifier=self.add();cloud=FakeCloud();cloud.timeout_after_insert=True
        worker=SyncWorker(self.path,cloud,clock=lambda:WHEN+timedelta(minutes=1))
        self.assertEqual(worker.sync_once(force=True)["connectivity"],"offline")
        self.assertEqual(set(cloud.events),{identifier})
        self.assertEqual(read_events(self.path)[0]["sync_status"],"failed")
        self.assertEqual(worker.sync_once(force=True)["uploaded"],1)
        self.assertEqual(len(cloud.events),1)
        self.assertEqual(read_events(self.path)[0]["sync_status"],"synced")

    def test_cloud_tombstone_and_review_conflict(self):
        identifier=self.add();cloud=FakeCloud();worker=SyncWorker(self.path,cloud,clock=lambda:WHEN+timedelta(minutes=1))
        worker.sync_once(force=True)
        with EventStore(self.path) as s:
            s.review(identifier,"correct","local-reviewer")
        cloud.changes[identifier]=dict(cloud.events[identifier],review_status="uncertain",
            review_version=1,reviewer_id="remote-reviewer",reviewed_at=WHEN.isoformat(),
            corrected_class=None,review_notes="Conflict")
        cloud.events[identifier].update(review_version=1,review_status="uncertain")
        worker.sync_once(force=True)
        with EventStore(self.path) as s:
            row=s.db.execute("SELECT review_status,sync_status FROM event_state WHERE event_id=?",(identifier,)).fetchone()
            self.assertEqual(tuple(row),("correct","conflict"))
            s.resolve_conflict(identifier,"cloud")
            row=s.db.execute("SELECT review_status,sync_status FROM event_state WHERE event_id=?",(identifier,)).fetchone()
            self.assertEqual(tuple(row),("uncertain","synced"))
            s.review(identifier,"correct","local-reviewer")
        cloud.events[identifier].update(review_version=2,review_status="false_positive")
        cloud.changes[identifier]=dict(cloud.events[identifier],reviewer_id="remote-reviewer",
            reviewed_at=WHEN.isoformat(),corrected_class=None,review_notes="Second conflict")
        worker.sync_once(force=True)
        with EventStore(self.path) as s:
            self.assertEqual(s.db.execute("SELECT sync_status FROM event_state WHERE event_id=?",(identifier,)).fetchone()[0],"conflict")
            s.resolve_conflict(identifier,"local")
        worker.sync_once(force=True)
        self.assertEqual(cloud.events[identifier]["review_status"],"correct")
        cloud.changes[identifier]=dict(cloud.events[identifier],deleted_at=WHEN.isoformat(),
            review_version=3,reviewer_id="remote-reviewer",reviewed_at=WHEN.isoformat(),
            corrected_class=None,review_notes="Deleted")
        worker.sync_once(force=True)
        self.assertEqual(read_events(self.path),[])

    def test_local_api_review_filters_and_clear(self):
        identifier=self.add()
        server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(self.path, admin_token="test-admin"))
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f"http://127.0.0.1:{server.server_port}"
        def post(path,data,admin=True):
            req=Request(base+path,data=json.dumps(data).encode(),method="POST",
                        headers={"Content-Type":"application/json","Origin":base,
                                 "Referer":base+"/","Sec-Fetch-Site":"same-origin",
                                 "X-Edge-Admin-Token":"test-admin" if admin else ""})
            with urlopen(req,timeout=3) as response:return json.load(response)
        try:
            for asset in ("/", "/dashboard.css", "/dashboard.js"):
                with urlopen(base+asset,timeout=3) as response:
                    self.assertEqual(response.status,200)
                    content=response.read()
                    self.assertGreater(len(content),100)
                    if asset == "/":
                        self.assertIn(b"/dashboard.js?v=stage9-admin-verify-v4",content)
                        self.assertNotIn(b"admin_auth.js",content)
            with urlopen(base+"/api/state",timeout=3) as response: state=json.load(response)
            self.assertEqual(state["sync"]["pending"],1)
            self.assertEqual(state["sync"]["connectivity"],"not configured")
            self.assertEqual(len(state["events"]),1)
            post("/api/review",{"event_id":identifier,"status":"false_positive","reviewer_id":"tester"})
            with urlopen(base+f"/api/reviews?event_id={identifier}",timeout=3) as response:
                self.assertEqual(len(json.load(response)["history"]),1)
            with self.assertRaises(HTTPError) as denied:
                post("/api/delete",{"event_ids":[identifier]},admin=False)
            self.assertEqual(denied.exception.code,403)
            self.assertEqual(post("/api/delete",{"event_ids":[identifier]})["deleted"],1)
            with urlopen(base+"/api/state",timeout=3) as response:
                self.assertEqual(json.load(response)["events"],[])
        finally:
            server.shutdown();server.server_close();thread.join(timeout=3)

    def test_admin_token_scoped_clear_settings_and_tombstone_sync(self):
        with EventStore(self.path) as store:
            first=store.add(class_id=0,confidence=.8,xyxy=BOX,source_id="scope-a",cooldown=0,now=WHEN)
            second=store.add(class_id=1,confidence=.8,xyxy=BOX,source_id="scope-b",cooldown=0,now=WHEN)
            third=store.add(class_id=2,confidence=.8,xyxy=BOX,source_id="scope-c",cooldown=0,now=WHEN)
        cloud=FakeCloud();worker=SyncWorker(self.path,cloud,clock=lambda:WHEN+timedelta(minutes=1))
        worker.sync_once(force=True)
        server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(self.path,admin_token="correct-token"))
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f"http://127.0.0.1:{server.server_port}"
        def post(path,data,token=None):
            headers={"Content-Type":"application/json","Origin":base,
                     "Referer":base+"/","Sec-Fetch-Site":"same-origin"}
            if token is not None:headers["X-Edge-Admin-Token"]=token
            req=Request(base+path,data=json.dumps(data).encode(),method="POST",headers=headers)
            try:
                with urlopen(req,timeout=3) as response:return response.status,json.load(response)
            except HTTPError as error:return error.code,json.load(error)
        try:
            for token in (None,"wrong-token"):
                self.assertEqual(post("/api/admin/verify",{},token)[0],403)
                status,_=post("/api/delete",{"event_ids":[first]},token)
                self.assertEqual(status,403)
                status,_=post("/api/settings",{"device_id":"local-device","confirmation_seconds":8,"cooldown_seconds":20},token)
                self.assertEqual(status,403)
            self.assertEqual(len(read_events(self.path)),3)
            self.assertEqual(post("/api/admin/verify",{},"correct-token"),(200,{"verified":True}))
            self.assertEqual(post("/api/settings",{"device_id":"local-device","confirmation_seconds":9,"cooldown_seconds":21},"correct-token")[0],200)
            self.assertEqual(post("/api/delete",{"event_ids":[first]},"correct-token"),(200,{"deleted":1}))
            self.assertEqual({r["event_id"] for r in read_events(self.path)},{second,third})
            with EventStore(self.path) as store:
                state=store.db.execute("SELECT deleted_at,sync_status FROM event_state WHERE event_id=?",(first,)).fetchone()
                self.assertIsNotNone(state["deleted_at"])
                self.assertEqual(state["sync_status"],"pending")
            worker.sync_once(force=True)
            self.assertIsNotNone(cloud.events[first]["deleted_at"])
            worker.sync_once(force=True)
            self.assertEqual({r["event_id"] for r in read_events(self.path)},{second,third})
            self.assertIsNone(cloud.events[second]["deleted_at"])
            self.assertIsNone(cloud.events[third]["deleted_at"])
        finally:
            server.shutdown();server.server_close();thread.join(timeout=3)

    def test_overview_api_empty_and_sync_states(self):
        worker=SyncWorker(self.path,FakeCloud())
        server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(self.path,worker=worker))
        thread=Thread(target=server.serve_forever,daemon=True);thread.start()
        url=f"http://127.0.0.1:{server.server_port}/api/state"
        def state():
            with urlopen(url,timeout=3) as response:return json.load(response)
        try:
            empty=state()
            self.assertEqual(empty["events"],[])
            self.assertEqual(empty["sync"]["connectivity"],"checking")
            identifier=self.add()
            self.assertEqual(state()["sync"]["connectivity"],"sync pending")
            with EventStore(self.path) as store:
                now=datetime.now(timezone.utc).isoformat()
                store.db.executemany("INSERT OR REPLACE INTO platform_settings VALUES (?,?)",
                    [("connectivity","online"),("connectivity_checked_at",now)])
                store.db.commit()
            self.assertEqual(state()["sync"]["connectivity"],"online")
            with EventStore(self.path) as store:
                store.db.execute("UPDATE platform_settings SET value='offline' WHERE key='connectivity'")
                store.db.commit()
            self.assertEqual(state()["sync"]["connectivity"],"offline")
            with EventStore(self.path) as store:
                store.db.execute("UPDATE platform_settings SET value='2000-01-01T00:00:00+00:00' WHERE key='connectivity_checked_at'")
                store.db.execute("UPDATE event_state SET sync_status='failed' WHERE event_id=?",(identifier,))
                store.db.commit()
            self.assertEqual(state()["sync"]["connectivity"],"error")
            with EventStore(self.path) as store:
                store.db.execute("UPDATE event_state SET sync_status='synced' WHERE event_id=?",(identifier,))
                store.db.commit()
            self.assertEqual(state()["sync"]["connectivity"],"checking")
        finally:
            server.shutdown();server.server_close();thread.join(timeout=3)


if __name__ == "__main__": unittest.main()
