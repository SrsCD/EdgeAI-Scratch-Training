"""Run exactly one Stage 4B-style prediction pass for selected Model C."""
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from ultralytics import YOLO

from stage3c_preflight import main as stage3c_preflight

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/experimental/stage3c_v1"
CHECKPOINT = ROOT / "runs/final_second_hour_continuation/weights/best.pt"
OUT = ROOT / "reports/evaluation/model_c_final_test"
EXPECTED_CHECKPOINT = "e3e0709714e20a6849eeb3d08c80e87b6f2877f7bf855d0c0385bf98bbeb38d6"
EXPECTED_LEDGER = "aa8ea6a9888101587554a96ead9270dcdfa160d27e074c55a6076cfdd369d0bb"
NAMES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Model C final test output already exists: {OUT}")
    if digest(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise SystemExit("Selected Model C checkpoint hash mismatch")
    if digest(BASE / "ledger.csv") != EXPECTED_LEDGER:
        raise SystemExit("Stage 3C ledger hash mismatch")
    if not torch.cuda.is_available() or "3050" not in torch.cuda.get_device_name(0):
        raise SystemExit("RTX 3050 CUDA device 0 unavailable")
    stage3c_preflight()
    with (BASE / "ledger.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["assigned_split"] == "test" and row["status"] == "included"]
    ids = [row["id"] for row in rows]
    images = {p.stem: p for p in (BASE / "images/test").iterdir()
              if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}}
    if len(ids) != 1473 or len(set(ids)) != 1473 or set(ids) != set(images):
        raise SystemExit("Original 1,473-image held-out test membership changed")
    if set(ids) != {p.stem for p in (BASE / "labels/test").glob("*.txt")}:
        raise SystemExit("Test labels differ from frozen split membership")
    model = YOLO(str(CHECKPOINT))
    if tuple(model.names[i] for i in range(6)) != NAMES:
        raise SystemExit("Checkpoint class order mismatch")
    OUT.mkdir(parents=True)
    started = datetime.now(timezone.utc)
    try:
        for _ in range(5):
            model.predict(source=str(images[ids[0]]), imgsz=640, device=0,
                          conf=0.001, iou=0.70, verbose=False)
        torch.cuda.synchronize(0)
        predictions = []
        timings = []
        for index, image_id in enumerate(ids, 1):
            result = model.predict(source=str(images[image_id]), imgsz=640,
                                   device=0, conf=0.001, iou=0.70,
                                   verbose=False)[0]
            torch.cuda.synchronize(0)
            timings.append({"image_id": image_id,
                            "latency_ms": f"{float(result.speed['inference']):.6f}"})
            if result.boxes is not None:
                for box in result.boxes:
                    x, y, w, h = (float(v) for v in box.xywhn[0].tolist())
                    predictions.append({
                        "image_id": image_id, "class_id": int(box.cls[0]),
                        "confidence": f"{float(box.conf[0]):.8f}",
                        "cx": f"{x:.10f}", "cy": f"{y:.10f}",
                        "w": f"{w:.10f}", "h": f"{h:.10f}",
                    })
            if index % 100 == 0 or index == len(ids):
                print(f"Predicted {index}/{len(ids)} test images", flush=True)
        pred_path = OUT / "predictions.csv"
        timing_path = OUT / "timings.csv"
        write_csv(pred_path, predictions,
                  ["image_id", "class_id", "confidence", "cx", "cy", "w", "h"])
        write_csv(timing_path, timings, ["image_id", "latency_ms"])
        provenance = {
            "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
            "checkpoint_sha256": EXPECTED_CHECKPOINT,
            "dataset_ledger_sha256": EXPECTED_LEDGER,
            "split": "test", "image_count": len(ids),
            "detection_count": len(predictions),
            "predictions_sha256": digest(pred_path),
            "timings_sha256": digest(timing_path),
            "imgsz": 640, "confidence_export_floor": 0.001,
            "nms_iou": 0.70, "batch": 1, "device": 0,
            "warmups": 5,
            "latency_definition": "Ultralytics result.speed inference milliseconds, batch one after five warmups, CUDA synchronized",
            "annotation_status": "EXPERIMENTAL / NOT FULLY HUMAN-VERIFIED",
            "started_utc": started.isoformat(),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "status": "predictions_complete",
        }
        (OUT / "prediction_provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        print(f"Exported {len(predictions)} detections for {len(ids)} test images", flush=True)
    except BaseException:
        (OUT / "INCOMPLETE_PREDICTION_EXPORT.txt").write_text(
            "Prediction pass did not complete; do not score partial outputs.\n",
            encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
