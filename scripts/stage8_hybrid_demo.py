"""Six-class live/video demo: COCO person/backpack and scratch PPE/weapons."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from ultralytics import YOLO

from stage5a_detect_video import frame_source
from stage5g_live_webcam import COLORS, open_writer
from stage5h_events import DEFAULT_DB, EventStore, NAMES
from stage9_confirmation import ConfirmationTracker
from stage9_sync import SyncWorker


ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "runs/final_second_hour_continuation/weights/best.pt"
COCO = ROOT / "yolo11n.pt"
SCRATCH_SHA256 = "e3e0709714e20a6849eeb3d08c80e87b6f2877f7bf855d0c0385bf98bbeb38d6"
TITLE = "Edge Surveillance Monitor"
COCO_MAP = {0: 0, 24: 3, 43: 4}
SCRATCH_MAP = {1: 1, 2: 2, 4: 4, 5: 5}


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def class_map(source: str, knife_source: str) -> dict[int, int]:
    mapping = (COCO_MAP if source == "coco" else SCRATCH_MAP).copy()
    if source != knife_source:
        mapping.pop(43 if source == "coco" else 4)
    return mapping


def result_detections(result, shape, source: str, knife_source: str):
    height, width = shape[:2]
    if tuple(result.orig_shape) != (height, width):
        raise RuntimeError(f"{source} result coordinates differ from captured frame")
    mapping = class_map(source, knife_source)
    found = []
    for box in result.boxes if result.boxes is not None else ():
        original_id = int(box.cls.item())
        if original_id not in mapping:
            continue
        confidence = float(box.conf.item())
        if not np.isfinite(confidence) or not 0 <= confidence <= 1:
            raise RuntimeError("Invalid model confidence")
        x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
        if not all(np.isfinite(v) for v in (x1, y1, x2, y2)):
            raise RuntimeError("Invalid model box")
        x1, x2 = sorted((max(0, min(width - 1, x1)), max(0, min(width - 1, x2))))
        y1, y2 = sorted((max(0, min(height - 1, y1)), max(0, min(height - 1, y2))))
        if x2 > x1 and y2 > y1:
            found.append((mapping[original_id], confidence,
                          (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))))
    return found


def log_frame(store, found, source_id, cooldown_default, cooldown_by_class,
              display=None, save_evidence=False):
    """At most one event per mapped class/frame; EventStore enforces persisted cooldown."""
    best = {}
    for class_id, confidence, xyxy in found:
        if class_id not in best or confidence > best[class_id][0]:
            best[class_id] = (confidence, xyxy)
    added = []
    for class_id, (confidence, xyxy) in best.items():
        event_id = store.add(class_id=class_id, confidence=confidence, xyxy=xyxy,
                             source_id=source_id,
                             cooldown=cooldown_by_class.get(NAMES[class_id], cooldown_default))
        if event_id is not None:
            added.append(event_id)
            if save_evidence:
                evidence = store.path.parent / "evidence" / f"{event_id}.jpg"
                evidence.parent.mkdir(parents=True, exist_ok=True)
                if display is None or not cv2.imwrite(str(evidence), display):
                    raise RuntimeError(f"Could not save evidence: {evidence}")
                store.set_evidence(event_id, evidence)
    return added


def annotate(frame, found, fps, knife_source, tracks=None, confirmation_seconds=8.0):
    height, width = frame.shape[:2]
    band = 42
    out = np.full((height + band, width, 3), (20, 20, 20), dtype=np.uint8)
    out[band:] = frame
    cv2.putText(out, TITLE, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, .52,
                (240, 242, 245), 1, cv2.LINE_AA)
    cv2.putText(out, f"FPS {fps:.1f}  |  Q quit", (8, 35),
                cv2.FONT_HERSHEY_SIMPLEX, .42, (185, 195, 205), 1, cv2.LINE_AA)
    for index, (class_id, score, (x1, y1, x2, y2)) in enumerate(found):
        color = COLORS[class_id]
        y1 += band
        y2 += band
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        track = tracks[index] if tracks else None
        if track:
            progress = min(confirmation_seconds, max(0.0, track.last_seen - track.first_seen))
            state = "sustained" if track.confirmed else f"{progress:.1f}/{confirmation_seconds:g}s"
            label = f"{NAMES[class_id]} {score:.2f}  {state}"
        else:
            label = f"{NAMES[class_id]} {score:.2f}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .55, 1)
        label_top = max(band, y1 - th - base - 6)
        right = min(width - 1, x1 + tw + 7)
        cv2.rectangle(out, (x1, label_top), (right, label_top + th + base + 6), color, -1)
        cv2.putText(out, label, (x1 + 3, label_top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def webcam_frames(index, width, height):
    backends = (cv2.CAP_DSHOW, cv2.CAP_ANY) if sys.platform == "win32" else (cv2.CAP_ANY,)
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            break
        cap.release()
    else:
        raise RuntimeError(f"Cannot open webcam {index}")
    def frames():
        i = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError("Webcam stopped returning frames")
                yield i, frame
                i += 1
        finally:
            cap.release()
    return frames(), 20.0


def video_frames(path):
    fps, _, iterator, _ = frame_source(path)
    def frames():
        try:
            for i, _, frame in iterator:
                yield i, frame
        finally:
            iterator.close()
    return frames(), fps


def timed_video_frames(path):
    fps, _, iterator, _ = frame_source(path)
    return iterator, fps


def run(args, *, models=None):
    if not args.scratch.is_file() or file_hash(args.scratch) != SCRATCH_SHA256:
        raise RuntimeError("Official Model C checkpoint is missing or differs from final evaluated weights")
    if not args.coco.is_file():
        raise RuntimeError(f"COCO checkpoint missing: {args.coco}")
    if args.input and not args.input.is_file():
        raise RuntimeError(f"Video missing: {args.input}")
    device = 0 if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    if device == 0 and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    coco, scratch = models or (YOLO(str(args.coco)), YOLO(str(args.scratch)))
    if tuple(scratch.names[i] for i in range(6)) != NAMES or len(scratch.names) != 6:
        raise RuntimeError("Model C six-class mapping mismatch")
    if any(coco.names[i] != name for i, name in ((0, "person"), (24, "backpack"), (43, "knife"))):
        raise RuntimeError("COCO checkpoint class mapping mismatch")
    if args.input:
        frames, source_fps = timed_video_frames(args.input)
    else:
        plain_frames, source_fps = webcam_frames(args.camera_index, args.width, args.height)
        frames = ((index, None, frame) for index, frame in plain_frames)
    source_id = f"hybrid-video:{args.input.resolve()}" if args.input else f"hybrid-webcam:{args.camera_index}"
    checkpoint_id = f"hybrid:coco/{file_hash(args.coco)[:16]}+ModelC/{SCRATCH_SHA256[:16]};knife={args.knife_source}"
    writer = None
    store = None
    sync_worker = None
    shown = False
    count = 0
    counts = Counter()
    knife_candidates = Counter()
    recent = deque(maxlen=31)
    started = perf_counter()
    try:
        if not args.no_log:
            store = EventStore(args.database, checkpoint_id=checkpoint_id)
            sync_worker = SyncWorker(args.database)
            if sync_worker.transport.configured:
                sync_worker.start()
        args.confirmation_seconds = (args.confirmation_seconds if args.confirmation_seconds is not None
            else float(store.get_setting("confirmation_seconds", "8")) if store else 8.0)
        args.cooldown_seconds = (args.cooldown_seconds if args.cooldown_seconds is not None
            else float(store.get_setting("cooldown_seconds", "20")) if store else 20.0)
        tracker = ConfirmationTracker(args.confirmation_seconds, args.miss_tolerance_seconds)
        if not args.no_display:
            cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
            shown = True
        for _, source_time, frame in frames:
            frame_start = perf_counter()
            if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
                raise RuntimeError("Invalid decoded BGR frame")
            # The same captured BGR array is supplied to both models.
            coco_result = coco.predict(source=frame, imgsz=args.imgsz, conf=args.confidence,
                                       iou=args.nms_iou, device=device, verbose=False)[0]
            scratch_result = scratch.predict(source=frame, imgsz=args.imgsz, conf=args.confidence,
                                             iou=args.nms_iou, device=device, verbose=False)[0]
            if device == 0:
                torch.cuda.synchronize(0)
            for source, result in (("coco", coco_result), ("scratch", scratch_result)):
                knife_id = 43 if source == "coco" else 4
                knife_candidates[source] += sum(int(box.cls.item()) == knife_id
                                                for box in (result.boxes if result.boxes is not None else ()))
            found = result_detections(coco_result, frame.shape, "coco", args.knife_source)
            found += result_detections(scratch_result, frame.shape, "scratch", args.knife_source)
            confirmed, visible = tracker.update(found, source_time if source_time is not None else perf_counter())
            counts.update(NAMES[cid] for cid, _, _ in found)
            recent.append(frame_start)
            fps = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 else 0.0
            display = annotate(frame, found, fps, args.knife_source,
                               visible if args.show_confirmation_progress else None,
                               args.confirmation_seconds)
            if store is not None:
                for track in confirmed:
                    model_source = ("coco" if track.class_id in (0, 3) or
                                    (track.class_id == 4 and args.knife_source == "coco") else "scratch")
                    event_id = store.add(class_id=track.class_id, confidence=track.confidence,
                        xyxy=track.xyxy, source_id=source_id,
                        cooldown=args.cooldown_by_class.get(NAMES[track.class_id], args.cooldown_seconds),
                        confirmation_seconds=track.last_seen - track.first_seen,
                        model_source=model_source)
                    if event_id and args.save_evidence:
                        evidence = store.path.parent / "evidence" / f"{event_id}.jpg"
                        evidence.parent.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(evidence), display):
                            raise RuntimeError(f"Could not save evidence: {evidence}")
                        store.set_evidence(event_id, evidence)
            if args.record and writer is None:
                writer = open_writer(args.record, display.shape[1], display.shape[0],
                                     args.record_fps or source_fps)
            if writer is not None:
                writer.write(cv2.copyMakeBorder(display, 0, display.shape[0] % 2,
                                                0, display.shape[1] % 2,
                                                cv2.BORDER_CONSTANT, value=(0, 0, 0)))
            if shown:
                cv2.imshow(TITLE, display)
                key = cv2.waitKey(1) & 0xff
                if key in (ord("q"), ord("Q")):
                    count += 1
                    break
            count += 1
            if args.max_frames and count >= args.max_frames:
                break
        if not count:
            raise RuntimeError("No frames processed")
    finally:
        if writer is not None:
            writer.release()
        if store is not None:
            store.close()
        if sync_worker is not None:
            sync_worker.close()
        if shown:
            cv2.destroyAllWindows()
        # Close frame generators early so VideoCapture is released after a frame limit.
        frames.close()
        if not args.input:
            plain_frames.close()
    elapsed = perf_counter() - started
    summary = {"frames": count, "elapsed_seconds": elapsed,
               "end_to_end_fps": count / elapsed, "detections": dict(counts),
               "knife_candidates": dict(knife_candidates), "knife_source": args.knife_source,
               "source": source_id, "database": str(args.database) if not args.no_log else None}
    print(summary)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="MP4, AVI, MOV, or GIF video")
    source.add_argument("--camera-index", type=int, default=0, help="Physical webcam index")
    parser.add_argument("--scratch", type=Path, default=SCRATCH)
    parser.add_argument("--coco", type=Path, default=COCO)
    parser.add_argument("--knife-source", choices=("scratch", "coco"), default="scratch")
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--nms-iou", type=float, default=.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--record", type=Path, help="New annotated MP4 path")
    parser.add_argument("--record-fps", type=float, help="Recording playback FPS (default: source FPS, webcam 20)")
    parser.add_argument("--database", type=Path, default=DEFAULT_DB)
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--save-evidence", action="store_true")
    parser.add_argument("--confirmation-seconds", type=float, default=None, help="Default 8; overrides saved device setting")
    parser.add_argument("--miss-tolerance-seconds", type=float, default=1.5)
    parser.add_argument("--show-confirmation-progress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cooldown-seconds", type=float, default=None, help="Default 20; overrides saved device setting")
    parser.add_argument("--cooldown-class", action="append", default=[], metavar="CLASS=SECONDS")
    parser.add_argument("--no-display", action="store_true", help="Headless video processing")
    parser.add_argument("--max-frames", type=int, help="Stop after N frames for development checks")
    args = parser.parse_args(argv)
    if args.camera_index < 0 or args.width < 64 or args.height < 64 or args.imgsz < 32:
        parser.error("Invalid camera index, dimensions, or image size")
    if not 0 < args.confidence < 1 or not 0 < args.nms_iou < 1:
        parser.error("confidence and NMS IoU must be in (0, 1)")
    if args.record_fps is not None and not 0 < args.record_fps <= 120:
        parser.error("record FPS must be in (0, 120]")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("max-frames must be positive")
    if args.cooldown_seconds is not None and (not np.isfinite(args.cooldown_seconds) or args.cooldown_seconds < 0):
        parser.error("cooldown must be finite and nonnegative")
    if args.confirmation_seconds is not None and (not np.isfinite(args.confirmation_seconds) or args.confirmation_seconds < 0):
        parser.error("confirmation seconds must be finite and nonnegative")
    if not np.isfinite(args.miss_tolerance_seconds) or args.miss_tolerance_seconds < 0:
        parser.error("miss tolerance must be finite and nonnegative")
    args.cooldown_by_class = {}
    for item in args.cooldown_class:
        try:
            name, raw = item.split("=", 1)
            seconds = float(raw)
            if name not in NAMES or not np.isfinite(seconds) or seconds < 0:
                raise ValueError
        except ValueError:
            parser.error(f"Invalid cooldown override: {item}")
        args.cooldown_by_class[name] = seconds
    return args


if __name__ == "__main__":
    try:
        run(parse_args())
    except (RuntimeError, ValueError, KeyboardInterrupt) as exc:
        raise SystemExit(f"Hybrid demo stopped: {exc}") from exc
