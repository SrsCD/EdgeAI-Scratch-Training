"""Four-way frozen Stage 3C validation comparison, without held-out test data."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

from final_validation_compare import NAMES, ROOT, choose_images, digest, evaluate

RUN = ROOT / "runs/final_third_hour_continuation"
OUT = RUN / "paired_validation"
FROZEN = ROOT / "final_submission/validation_sample.csv"
PRIOR = ROOT / "runs/final_second_hour_continuation/paired_validation/comparison.json"
CHECKPOINTS = {
    "A_37_epoch": ROOT / "runs/final_stage3c_continuation_v12/weights/best.pt",
    "B_first_hour": ROOT / "runs/final_one_hour_continuation/weights/best.pt",
    "C_second_hour": ROOT / "runs/final_second_hour_continuation/weights/best.pt",
    "D_third_hour": RUN / "weights/best.pt",
}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Comparison output already exists: {OUT}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    images = choose_images(12)
    with FROZEN.open(newline="", encoding="utf-8") as stream:
        frozen = list(csv.DictReader(stream))
    if len(images) != 72 or [(p.name, digest(p)) for p in images] != [
        (row["validation_image"], row["sha256"]) for row in frozen
    ]:
        raise SystemExit("Frozen 72-image validation sample changed")
    prior = json.loads(PRIOR.read_text(encoding="utf-8"))
    if (prior["frozen_sample_sha256"] != digest(FROZEN)
            or prior["sample_images"] != 72
            or prior["test_images_used"] != 0
            or prior["operating_point"] != {"imgsz": 640, "confidence": 0.25,
                "nms_iou": 0.70, "matching_iou": 0.50,
                "oversized_area_fraction": 0.80}
            or prior["ap_settings"] != {"imgsz": 640,
                "confidence_floor": 0.001, "nms_iou": 0.70}):
        raise SystemExit("Prior frozen evaluation settings changed")
    for key, checkpoint in list(CHECKPOINTS.items())[:3]:
        if prior["results"][key]["sha256"] != digest(checkpoint):
            raise SystemExit(f"Prior checkpoint changed: {key}")
    OUT.mkdir(parents=True)
    image_list = OUT / "validation_images.txt"
    image_list.write_text("\n".join(p.as_posix() for p in images) + "\n", encoding="utf-8")
    data_yaml = OUT / "validation_data.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": str(ROOT / "data/experimental/stage3c_v1"),
        "train": "images/train", "val": str(image_list),
        "nc": 6, "names": dict(enumerate(NAMES)),
    }, sort_keys=False), encoding="utf-8")
    report = {**prior,
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "results": dict(prior["results"]),
              "prior_results_source": str(PRIOR.relative_to(ROOT)),
              "prior_results_reused_after_hash_and_settings_verification": True}
    key = "D_third_hour"
    checkpoint = CHECKPOINTS[key]
    operating = evaluate(checkpoint, images, 0)
    with (OUT / f"{key}_per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=operating["rows"][0].keys())
        writer.writeheader()
        writer.writerows(operating.pop("rows"))
    metrics = YOLO(str(checkpoint)).val(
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
    print(json.dumps({k: {"map50": v["map50"], "map50_95": v["map50_95"],
                           "classes": v["operating_point"]["classes"]}
                      for k, v in report["results"].items()}, indent=2))


if __name__ == "__main__":
    main()
