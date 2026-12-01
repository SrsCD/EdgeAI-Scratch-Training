"""Synthetic mapping and logging checks; no held-out test data is used."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage5h_events import EventStore, read_events
from stage8_hybrid_demo import class_map, log_frame, result_detections, video_frames


class Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class Coordinates:
    def __init__(self, xyxy):
        self.xyxy = list(xyxy)

    def tolist(self):
        return self.xyxy


class Box:
    def __init__(self, class_id, confidence, xyxy):
        self.cls = Scalar(class_id)
        self.conf = Scalar(confidence)
        self.xyxy = [Coordinates(xyxy)]


class Result:
    orig_shape = (80, 120)

    def __init__(self, boxes):
        self.boxes = boxes


class HybridTests(unittest.TestCase):
    def test_class_mapping_and_clipped_original_frame_boxes(self):
        self.assertEqual(class_map("coco", "scratch"), {0: 0, 24: 3})
        self.assertEqual(class_map("scratch", "scratch"), {1: 1, 2: 2, 4: 4, 5: 5})
        self.assertEqual(class_map("coco", "coco"), {0: 0, 24: 3, 43: 4})
        self.assertEqual(class_map("scratch", "coco"), {1: 1, 2: 2, 5: 5})
        coco = Result([Box(0, .8, (-5, 4, 60, 70)), Box(24, .7, (3, 5, 30, 40)),
                       Box(43, .6, (20, 20, 50, 50)), Box(2, .9, (10, 10, 20, 20))])
        scratch = Result([Box(1, .9, (10, 10, 20, 20)), Box(2, .8, (15, 10, 30, 25)),
                          Box(4, .7, (25, 25, 45, 45)), Box(5, .6, (40, 40, 110, 75)),
                          Box(0, .99, (0, 0, 100, 70))])
        found = result_detections(coco, (80, 120, 3), "coco", "scratch")
        found += result_detections(scratch, (80, 120, 3), "scratch", "scratch")
        self.assertEqual([d[0] for d in found], [0, 3, 1, 2, 4, 5])
        self.assertEqual(found[0][2], (0, 4, 60, 70))
        with self.assertRaises(RuntimeError):
            result_detections(coco, (81, 120, 3), "coco", "scratch")

    def test_one_event_per_class_and_persisted_cooldown(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "events.sqlite3"
            now = datetime(2026, 11, 30, tzinfo=timezone.utc)
            detections = [(0, .7, (1, 2, 20, 30)), (0, .9, (2, 3, 21, 31)),
                          (4, .6, (5, 6, 20, 25))]
            with patch("stage5h_events.datetime") as fake_datetime:
                fake_datetime.now.return_value = now
                fake_datetime.fromisoformat.side_effect = datetime.fromisoformat
                with EventStore(path, "hybrid-test") as store:
                    self.assertEqual(len(log_frame(store, detections, "test-video", 10, {})), 2)
                    self.assertEqual(log_frame(store, detections, "test-video", 10, {}), [])
                fake_datetime.now.return_value = now + timedelta(seconds=11)
                with EventStore(path, "hybrid-test") as store:
                    self.assertEqual(len(log_frame(store, detections, "test-video", 10, {})), 2)
            rows = read_events(path)
            self.assertEqual(len(rows), 4)
            self.assertEqual({row["class_id"] for row in rows}, {0, 4})
            self.assertTrue(all(row["checkpoint_id"] == "hybrid-test" for row in rows))
            self.assertTrue(all(row["source_id"] == "test-video" for row in rows))

    def test_mp4_video_frames_decode_once_in_order(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "three.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (64, 48))
            self.assertTrue(writer.isOpened())
            for brightness in (20, 80, 140):
                writer.write(np.full((48, 64, 3), brightness, dtype=np.uint8))
            writer.release()
            frames, fps = video_frames(path)
            decoded = list(frames)
            self.assertEqual([index for index, _ in decoded], [0, 1, 2])
            self.assertEqual(len(decoded), 3)
            self.assertGreater(fps, 0)
            self.assertLess(float(decoded[0][1].mean()), float(decoded[2][1].mean()))


if __name__ == "__main__":
    unittest.main()
