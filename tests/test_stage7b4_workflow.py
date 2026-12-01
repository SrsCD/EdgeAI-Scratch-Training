"""Critical Stage 7B.4 review and release safeguards."""
from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stage7b4_review_server  # noqa: E402
import stage7b4_materialize as materialize  # noqa: E402

server = stage7b4_review_server.stage3b_review_server


class WorkflowTest(unittest.TestCase):
    def invoke(self, path: str, payload: dict | None = None):
        handler = object.__new__(server.Handler)
        handler.path = path
        result = {}

        def capture(code, body, content_type="application/json"):
            result["code"] = code
            result["body"] = body
            result["content_type"] = content_type

        handler.send = capture
        if payload is None:
            handler.do_GET()
        else:
            data = json.dumps(payload).encode()
            handler.headers = {"Content-Length": str(len(data))}
            handler.rfile = io.BytesIO(data)
            handler.do_POST()
        return result

    def test_queue_and_item(self):
        queue = self.invoke("/api/queue")
        self.assertEqual(queue["code"], 200)
        items = json.loads(queue["body"])
        self.assertEqual(len(items), 580)
        self.assertTrue(items[0]["group"])
        item = self.invoke("/api/item?id=B4-0351")
        self.assertEqual(item["code"], 200)
        body = json.loads(item["body"])
        self.assertEqual(body["item"]["source"], "pistols_roboflow")
        self.assertIn("suggestions", body)
        html = self.invoke("/")
        self.assertIn("realScene", html["body"])
        self.assertIn("relatedGroup", html["body"])

    def test_approval_rejects_placeholder_evidence(self):
        item = server.BY_ID["B4-0001"]
        payload = {"id": item["id"], "decision": "Approve", "reviewer": "test",
            "boxes": item["provisional_boxes"], "notes": "", "rights_evidence": ".",
            "final_group_id": ".", "taxonomy_checked": True, "six_class_checked": True,
            "real_scene_checked": True, "rights_verified": True,
            "group_resolved": True, "verified_negative": False}
        result = self.invoke("/api/save", payload)
        self.assertEqual(result["code"], 400)
        self.assertFalse((server.REVIEWS / "B4-0001.json").exists())

    def test_materializer_excludes_incomplete_record(self):
        item = server.BY_ID["B4-0001"]
        fake = {"decision": "Approve", "taxonomy_checked": True, "six_class_checked": True,
            "real_scene_checked": True, "rights_verified": True, "rights_evidence": ".",
            "group_resolved": True, "final_group_id": ".", "verified_negative": False}
        eligible, _ = materialize.eligibility(fake, item["provisional_boxes"])
        self.assertFalse(eligible)


if __name__ == "__main__":
    unittest.main()
