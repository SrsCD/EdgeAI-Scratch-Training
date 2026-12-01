"""Suggest person-review candidates from Stage 5C's 72 TRAIN images only.

Inference is diagnostic. No prediction is a label or a verified negative.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/experimental/stage3c_v1"
AUDIT = ROOT / "data/experimental/stage5c_v1/training_audit_72.csv"
WEIGHTS = ROOT / "runs/scratch_yolo11n_stage3c_experimental_b16/weights/best.pt"
OUT = ROOT / "reports/stage7b"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    import torch
    from ultralytics import YOLO

    with AUDIT.open(newline="", encoding="utf-8-sig") as stream:
        items = list(csv.DictReader(stream))
    if len(items) != 72 or len({r["id"] for r in items}) != 72:
        raise SystemExit("Expected 72 unique train-only candidates")
    paths = []
    for item in items:
        path = SOURCE / "images/train" / f"{item['id']}.jpg"
        if not path.is_file() or digest(path) != item["image_sha256"]:
            raise SystemExit(f"Image missing or hash changed: {item['id']}")
        paths.append(path)
    if not WEIGHTS.is_file():
        raise SystemExit("Scratch-trained checkpoint unavailable")

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(WEIGHTS))
    if list(model.names.values()) != ["person", "helmet", "safety_vest", "backpack", "knife", "pistol"]:
        raise SystemExit("Unexpected checkpoint class mapping")
    results = model.predict(
        source=[str(p) for p in paths], imgsz=640, conf=0.01, iou=0.7,
        classes=[0], max_det=10, batch=8, device=device, save=False, verbose=False,
    )
    if len(results) != len(items):
        raise SystemExit("Prediction count differs from candidate count")
    rows = []
    for item, result in zip(items, results):
        if Path(result.path).resolve() != (SOURCE / "images/train" / f"{item['id']}.jpg").resolve():
            raise SystemExit("Prediction/image order mismatch")
        boxes = result.boxes
        suggestions = []
        if boxes is not None:
            for conf, xywhn in zip(boxes.conf.cpu().tolist(), boxes.xywhn.cpu().tolist()):
                suggestions.append((conf, xywhn))
        suggestions.sort(key=lambda x: -x[0])
        for rank, (confidence, (cx, cy, width, height)) in enumerate(suggestions[:3], 1):
            rows.append({
                "id": item["id"], "source": item["source"], "source_group": item["source_group"],
                "image_sha256": item["image_sha256"], "candidate_rank": rank,
                "confidence": f"{confidence:.8f}", "cx": f"{cx:.8f}", "cy": f"{cy:.8f}",
                "w": f"{width:.8f}", "h": f"{height:.8f}",
                "status": "UNVERIFIED_MODEL_SUGGESTION_NOT_LABEL",
            })
    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["id", "source", "source_group", "image_sha256", "candidate_rank", "confidence", "cx", "cy", "w", "h", "status"]
    with (OUT / "person_suggestions_72.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    provenance = {
        "scope": "Stage 5C 72 train-only candidates", "source_manifest": str(AUDIT.relative_to(ROOT)),
        "source_manifest_sha256": digest(AUDIT), "checkpoint": str(WEIGHTS.relative_to(ROOT)),
        "checkpoint_sha256": digest(WEIGHTS), "device": str(device), "imgsz": 640,
        "confidence_floor": 0.01, "nms_iou": 0.7, "class_ids": [0], "max_det": 10,
        "saved_suggestions_per_image_max": 3, "candidate_images": len(items),
        "images_with_suggestions": len({r["id"] for r in rows}), "saved_suggestions": len(rows),
        "statement": "Predictions are triage suggestions only; absence is not a verified negative.",
    }
    (OUT / "person_suggestions_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"candidate_images": len(items), "images_with_suggestions": provenance["images_with_suggestions"],
                      "saved_suggestions": len(rows), "device": str(device)}, indent=2))


if __name__ == "__main__":
    main()
