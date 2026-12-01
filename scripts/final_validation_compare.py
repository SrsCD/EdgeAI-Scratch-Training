"""Paired small-sample comparison on provisional Stage 3C validation only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/experimental/stage3c_v1"
NAMES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")
ORIGINAL = ROOT / "runs/scratch_yolo11n_stage3c_experimental_b16/weights/best.pt"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def choose_images(per_class: int) -> list[Path]:
    by_class = defaultdict(list)
    for label in sorted((BASE / "labels/val").glob("*.txt")):
        present = {int(line.split()[0]) for line in label.read_text().splitlines() if line.strip()}
        image = BASE / "images/val" / (label.stem + ".jpg")
        if not image.is_file():
            raise ValueError(f"Missing validation image {image}")
        for cid in present:
            by_class[cid].append(image)
    rng = random.Random(42)
    picked = []
    used = set()
    for cid in range(6):
        candidates = by_class[cid][:]
        rng.shuffle(candidates)
        fresh = [p for p in candidates if p not in used]
        if len(fresh) < per_class:
            raise ValueError(f"Too few distinct validation images for {NAMES[cid]}")
        for path in fresh[:per_class]:
            picked.append(path)
            used.add(path)
    return picked


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    aa = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    bb = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (aa + bb - inter) if aa + bb > inter else 0.0


def evaluate(checkpoint: Path, images: list[Path], device: int | str):
    model = YOLO(str(checkpoint))
    if tuple(model.names[i] for i in range(6)) != NAMES:
        raise ValueError("Checkpoint class order mismatch")
    rows = []
    totals = {name: dict(support=0, tp=0, fp=0, fn=0, oversized=0, matched_iou_sum=0.0) for name in NAMES}
    times = []
    warmup_frame = cv2.imread(str(images[0]))
    if warmup_frame is None:
        raise ValueError(f"Cannot decode warmup image {images[0]}")
    model.predict(warmup_frame, imgsz=640, conf=0.25, iou=0.70,
                  device=device, verbose=False)
    if device == 0:
        torch.cuda.synchronize(0)
    for path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot decode {path}")
        height, width = frame.shape[:2]
        truths = defaultdict(list)
        # Ultralytics drops byte-identical duplicate label rows during its
        # normal validation scan; mirror that policy for the paired metric.
        for line in dict.fromkeys((BASE / "labels/val" / (path.stem + ".txt")).read_text().splitlines()):
            cid, x, y, w, h = map(float, line.split())
            truths[int(cid)].append(((x-w/2)*width, (y-h/2)*height,
                                     (x+w/2)*width, (y+h/2)*height))
        t0 = perf_counter()
        result = model.predict(frame, imgsz=640, conf=0.25, iou=0.70,
                               device=device, verbose=False)[0]
        if device == 0:
            torch.cuda.synchronize(0)
        times.append((perf_counter() - t0) * 1000)
        predictions = defaultdict(list)
        for box in result.boxes:
            cid = int(box.cls[0])
            score = float(box.conf[0])
            xyxy = tuple(float(v) for v in box.xyxy[0].tolist())
            predictions[cid].append((score, xyxy))
        for cid, name in enumerate(NAMES):
            gt = truths[cid]
            pred = sorted(predictions[cid], reverse=True)
            matched = set()
            tp = fp = oversized = 0
            matched_iou_sum = 0.0
            for score, box in pred:
                area = max(0, box[2]-box[0]) * max(0, box[3]-box[1]) / (width*height)
                oversized += area >= 0.8
                choices = [(iou(box, g), j) for j, g in enumerate(gt) if j not in matched]
                best_iou, best_index = max(choices, default=(0.0, -1))
                if best_iou >= 0.5:
                    matched.add(best_index)
                    tp += 1
                    matched_iou_sum += best_iou
                else:
                    fp += 1
            fn = len(gt) - tp
            for key, value in dict(support=len(gt), tp=tp, fp=fp, fn=fn, oversized=oversized,
                                   matched_iou_sum=matched_iou_sum).items():
                totals[name][key] += value
            rows.append(dict(image=path.name, class_name=name, support=len(gt),
                             tp=tp, fp=fp, fn=fn, oversized=oversized,
                             matched_iou_sum=matched_iou_sum))
    summary = {}
    for name, counts in totals.items():
        tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
        summary[name] = {**counts,
                         "precision": tp/(tp+fp) if tp+fp else None,
                         "recall": tp/(tp+fn) if tp+fn else None,
                         "mean_matched_iou": counts["matched_iou_sum"]/tp if tp else None}
    return dict(classes=summary, mean_wall_ms=mean(times), median_wall_ms=median(times),
                wall_fps=len(times)/(sum(times)/1000), rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-class", type=int, default=12)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--frozen-sample", type=Path,
                   default=ROOT / "final_submission/validation_sample.csv")
    args = p.parse_args()
    if args.output.exists():
        p.error("Output directory already exists")
    if not 1 <= args.per_class <= 50:
        p.error("--per-class must be 1..50")
    if not args.candidate.is_file():
        p.error("Candidate checkpoint missing")
    device = 0 if args.device == "cuda" else "cpu"
    if device == 0 and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    images = choose_images(args.per_class)
    if not args.frozen_sample.is_file():
        p.error(f"Frozen sample manifest missing: {args.frozen_sample}")
    with args.frozen_sample.open(newline="", encoding="utf-8") as stream:
        frozen = list(csv.DictReader(stream))
    if [(p.name, digest(p)) for p in images] != [(row["validation_image"], row["sha256"]) for row in frozen]:
        p.error("Frozen validation sample differs from current images or selection")
    args.output.mkdir(parents=True)
    with (args.output / "sample.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("validation_image", "sha256"))
        writer.writerows((p.name, digest(p)) for p in images)
    results = {}
    for name, checkpoint in (("original_12_epoch", ORIGINAL), ("continuation", args.candidate)):
        results[name] = {"checkpoint": str(checkpoint.resolve()),
                         "checkpoint_sha256": digest(checkpoint),
                         **evaluate(checkpoint, images, device)}
        with (args.output / f"{name}_per_image.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=results[name]["rows"][0].keys())
            writer.writeheader()
            writer.writerows(results[name].pop("rows"))
    report = {"status": "DEVELOPMENT ONLY; PROVISIONAL VALIDATION LABELS",
              "settings": dict(imgsz=640, confidence=0.25, nms_iou=0.70,
                               matching_iou=0.50, device=str(device),
                               per_class_sample=args.per_class,
                               distinct_images=len(images),
                               test_images_used=0), "results": results,
              "note": "Precision may count real but unannotated objects as false positives; no verified negatives."}
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {"classes": v["classes"], "wall_fps": v["wall_fps"]}
                      for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
