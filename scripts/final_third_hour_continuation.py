"""Bounded experimental continuation from the selected first-hour Stage 3C checkpoint."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from ultralytics import YOLO, __version__ as ultralytics_version

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/final_second_hour_continuation/weights/best.pt"
RUN = ROOT / "runs/final_third_hour_continuation"
DATA = ROOT / "configs/stage3c_data.yaml"
NAMES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")
EXPECTED_SOURCE_SHA256 = "e3e0709714e20a6849eeb3d08c80e87b6f2877f7bf855d0c0385bf98bbeb38d6"
EXPECTED_DATA_SHA256 = "a5ae3f01ebf7eb3ae35f3914f4cd3082748cf700a8c52b87974e66b514068bd0"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if RUN.exists():
        raise SystemExit(f"Run already exists: {RUN}")
    if digest(SOURCE) != EXPECTED_SOURCE_SHA256 or digest(DATA) != EXPECTED_DATA_SHA256:
        raise SystemExit("Starting checkpoint or Stage 3C dataset YAML changed")
    if not torch.cuda.is_available() or "3050" not in torch.cuda.get_device_name(0):
        raise SystemExit("RTX 3050 CUDA device unavailable")
    for split, count in (("train", 5417), ("val", 790)):
        for kind in ("images", "labels"):
            folder = ROOT / "data/experimental/stage3c_v1" / kind / split
            if sum(1 for _ in folder.iterdir()) != count:
                raise SystemExit(f"Stage 3C {kind}/{split} count changed")
    model = YOLO(str(SOURCE))
    if tuple(model.names[i] for i in range(6)) != NAMES:
        raise SystemExit("Checkpoint class order changed")
    settings = dict(
        data=str(DATA), project=str(ROOT / "runs"), name=RUN.name,
        exist_ok=False, pretrained=False, resume=False, device=0,
        seed=42, deterministic=True, imgsz=640, batch=8, workers=0,
        epochs=200, time=0.90, patience=5, cache=False, val=True,
        split="val", plots=True, save=True, save_period=1, amp=False,
        optimizer="SGD", lr0=0.001, momentum=0.9, weight_decay=0.0005,
        cos_lr=True, lrf=0.1, warmup_epochs=2, close_mosaic=5,
    )
    provenance = dict(
        status="EXPERIMENTAL CONTINUATION / PROVISIONAL STAGE 3C DATA / NOT STAGE 7C",
        started_utc=datetime.now(timezone.utc).isoformat(),
        starting_checkpoint=str(SOURCE.relative_to(ROOT)),
        starting_checkpoint_sha256=EXPECTED_SOURCE_SHA256,
        dataset_yaml_sha256=EXPECTED_DATA_SHA256,
        scratch_origin="Stage 4A initialized from configs/yolo11n.yaml random weights",
        external_pretrained_weights=False, held_out_test_images_used=0,
        train_images=5417, validation_images=790,
        ultralytics=ultralytics_version, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0), arguments=settings,
    )
    try:
        model.train(**settings)
        provenance["outcome"] = "completed"
    except BaseException as exc:
        provenance["outcome"] = f"failed: {type(exc).__name__}: {exc}"
        raise
    finally:
        provenance["finished_utc"] = datetime.now(timezone.utc).isoformat()
        actual = Path(model.trainer.save_dir) if model.trainer else RUN
        provenance["actual_run_dir"] = str(actual)
        actual.mkdir(parents=True, exist_ok=True)
        (actual / "continuation_provenance.json").write_text(
            json.dumps(provenance, indent=2, default=str) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
