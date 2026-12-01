"""Suggest missing person boxes with the existing scratch model; never promote labels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/experimental/stage7b4_real_scene_v1"
WEIGHTS = ROOT / "runs/scratch_yolo11n_stage3c_experimental_b16/weights/best.pt"
EXPECTED = ["person", "helmet", "safety_vest", "backpack", "knife", "pistol"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    import torch
    from ultralytics import YOLO

    out = BASE / "person_suggestions_UNVERIFIED.json"
    if out.exists():
        raise SystemExit(f"Refusing to overwrite {out}")
    items = [x for x in json.loads((BASE / "queue.json").read_text(encoding="utf-8"))["items"]
             if x["source"] in {"knife_source", "pistols_roboflow", "backpack_roboflow"}]
    if len(items) != 300 or not WEIGHTS.exists():
        raise SystemExit("Expected 300 candidate images and the original scratch checkpoint")
    paths = []
    for item in items:
        path = BASE / item["asset_path"]
        if sha(path) != item["image_sha256"]:
            raise SystemExit(f"Image mismatch: {item['id']}")
        paths.append(str(path))
    model = YOLO(str(WEIGHTS))
    if list(model.names.values()) != EXPECTED:
        raise SystemExit("Checkpoint class mapping mismatch")
    device = 0 if torch.cuda.is_available() else "cpu"
    results = model.predict(source=paths, classes=[0], imgsz=640, conf=0.03, iou=0.7,
                            max_det=6, batch=8, device=device, save=False, verbose=False)
    if len(results) != len(items):
        raise SystemExit("Prediction count mismatch")
    suggestions = {}
    for item, result in zip(items, results):
        if Path(result.path).resolve() != (BASE / item["asset_path"]).resolve():
            raise SystemExit("Prediction order mismatch")
        proposals = []
        if result.boxes is not None:
            for conf, (cx, cy, w, h) in zip(result.boxes.conf.cpu().tolist(), result.boxes.xywhn.cpu().tolist()):
                proposals.append({"class_id": 0, "cx": cx, "cy": cy, "w": w, "h": h,
                                  "confidence": conf, "status": "UNVERIFIED_MODEL_SUGGESTION"})
        suggestions[item["id"]] = sorted(proposals, key=lambda x: -x["confidence"])
    payload = {"source_images": len(items), "images_with_suggestions": sum(bool(x) for x in suggestions.values()),
        "suggestion_boxes": sum(map(len, suggestions.values())), "checkpoint": str(WEIGHTS.relative_to(ROOT)),
        "checkpoint_sha256": sha(WEIGHTS), "model_origin": "project scratch training",
        "device": str(device), "imgsz": 640, "confidence_floor": 0.03, "nms_iou": 0.7,
        "statement": "Suggestions are visual review aids, never annotations or evidence of absence.",
        "items": suggestions}
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("source_images", "images_with_suggestions", "suggestion_boxes", "device")}, indent=2))


if __name__ == "__main__":
    main()
