"""Timestamp-driven, class-aware bounding-box confirmation shared by detectors."""
from __future__ import annotations

from dataclasses import dataclass
import math


def iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection) if area_a + area_b > intersection else 0.0


@dataclass
class Track:
    identity: int
    class_id: int
    confidence: float
    xyxy: tuple
    first_seen: float
    last_seen: float
    hits: int = 1
    confirmed: bool = False


class ConfirmationTracker:
    def __init__(self, seconds=8.0, miss_tolerance=1.5, min_iou=0.3):
        if not all(math.isfinite(v) for v in (seconds, miss_tolerance, min_iou)):
            raise ValueError("Tracker parameters must be finite")
        if seconds < 0 or miss_tolerance < 0 or not 0 < min_iou <= 1:
            raise ValueError("Invalid tracker parameters")
        self.seconds, self.miss_tolerance, self.min_iou = seconds, miss_tolerance, min_iou
        self.tracks: dict[int, Track] = {}
        self.next_id = 1
        self.last_time = None

    def update(self, detections, timestamp):
        """Return (newly confirmed tracks, visible track per input detection).

        Timestamps must be monotonic within a source. A track emits once per
        continuous sighting; after a gap, a new track may be confirmed again.
        """
        if not math.isfinite(timestamp) or (self.last_time is not None and timestamp < self.last_time):
            raise ValueError("Source timestamps must be finite and nondecreasing")
        self.last_time = timestamp
        self.tracks = {key: track for key, track in self.tracks.items()
                       if timestamp - track.last_seen <= self.miss_tolerance}
        # A substantially overlapping new class invalidates the former class
        # hypothesis instead of allowing its elapsed time to survive a switch.
        visible_classes = {class_id for class_id, _, _ in detections}
        for identity, track in list(self.tracks.items()):
            if track.class_id not in visible_classes and any(
                class_id != track.class_id and iou(track.xyxy, box) >= self.min_iou
                for class_id, _, box in detections
            ):
                del self.tracks[identity]
        matches = []
        for index, (class_id, _, box) in enumerate(detections):
            for identity, track in self.tracks.items():
                if track.class_id == class_id:
                    overlap = iou(track.xyxy, box)
                    if overlap >= self.min_iou:
                        matches.append((overlap, index, identity))
        matches.sort(reverse=True)
        assigned, used = {}, set()
        for _, index, identity in matches:
            if index not in assigned and identity not in used:
                assigned[index] = identity
                used.add(identity)
        visible, confirmed = [], []
        for index, (class_id, confidence, box) in enumerate(detections):
            if index in assigned:
                track = self.tracks[assigned[index]]
                track.xyxy, track.confidence = tuple(box), confidence
                track.last_seen, track.hits = timestamp, track.hits + 1
            else:
                track = Track(self.next_id, class_id, confidence, tuple(box), timestamp, timestamp)
                self.tracks[self.next_id] = track
                self.next_id += 1
            visible.append(track)
            if not track.confirmed and track.hits >= 2 and timestamp - track.first_seen >= self.seconds:
                track.confirmed = True
                confirmed.append(track)
        return confirmed, visible
