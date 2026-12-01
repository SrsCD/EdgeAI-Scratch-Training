"""Three-way Stage 3C validation comparison; never use held-out test data."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

from final_validation_compare import NAMES, ROOT, choose_images, digest, evaluate

OLD = ROOT / "runs/final_stage3c_continuation_v12/weights/best.pt"
FIRST = ROOT / "runs/final_one_hour_continuation/weights/best.pt"
SECOND = ROOT / "runs/final_second_hour_continuation/weights/best.pt"
OUT = ROOT / "runs/final_second_hour_continuation/paired_validation"
FROZEN = ROOT / "final_submission/validation_sample.csv"


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Comparison output already exists: {OUT}")
    if not all(path.is_file() for path in (OLD, FIRST, SECOND)):
        raise SystemExit("All three checkpoints are required")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    images = choose_images(12)
    with FROZEN.open(newline="", encoding="utf-8") as stream:
        frozen = list(csv.DictReader(stream))
    if len(images) != 72 or [(p.name, digest(p)) for p in images] != [
        (row["validation_image"], row["sha256"]) for row in frozen
    ]:
        raise SystemExit("Frozen 72-image validation sample changed")
    OUT.mkdir(parents=True)
    image_list = OUT / "validation_images.txt"
    image_list.write_text("\n".join(p.as_posix() for p in images) + "\n", encoding="utf-8")
    data_yaml = OUT / "validation_data.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": str(ROOT / "data/experimental/stage3c_v1"),
        "train": "images/train", "val": str(image_list),
        "nc": 6, "names": dict(enumerate(NAMES)),
    }, sort_keys=False), encoding="utf-8")
    report = {
        "status": "EXPERIMENTAL / PROVISIONAL STAGE 3C VALIDATION / NOT STAGE 7C",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_sample": str(FROZEN.relative_to(ROOT)),
        "frozen_sample_sha256": digest(FROZEN),
        "sample_images": 72,
        "test_images_used": 0,
        "operating_point": {"imgsz": 640, "confidence": 0.25, "nms_iou": 0.70,
                            "matching_iou": 0.50, "oversized_area_fraction": 0.80},
        "ap_settings": {"imgsz": 640, "confidence_floor": 0.001, "nms_iou": 0.70},
        "results": {},
    }
    for key, checkpoint in (("A_37_epoch", OLD),
                            ("B_first_hour", FIRST),
                            ("C_second_hour", SECOND)):
        operating = evaluate(checkpoint, images, 0)
        with (OUT / f"{key}_per_image.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=operating["rows"][0].keys())
            writer.writeheader()
            writer.writerows(operating.pop("rows"))
        model = YOLO(str(checkpoint))
        metrics = model.val(
            data=str(data_yaml), split="val", imgsz=640, conf=0.001,
            iou=0.70, device=0, batch=8, workers=0, plots=False,
            project=str(OUT), name=f"{key}_ap", exist_ok=False,
            verbose=False,
        )
        per_class_ap = {}
        for index, cid in enumerate(metrics.box.ap_class_index):
            cid = int(cid)
            per_class_ap[NAMES[cid]] = {
                "ap50": float(metrics.box.ap50[index]),
                "ap50_95": float(metrics.box.ap[index].mean()),
                "precision": float(metrics.box.p[index]),
                "recall": float(metrics.box.r[index]),
            }
        report["results"][key] = {
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "sha256": digest(checkpoint),
            "operating_point": operating,
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "per_class_ap": per_class_ap,
        }
        (OUT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
