"""One bounded Stage 3C continuation; never a Stage 7C clean-data run."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/scratch_yolo11n_stage3c_experimental_b16/weights/best.pt"
EXPECTED = "1bb3228630eb609b71cfb773ba67212c7641e0d477bdc4b79883ecd747c28a24"
NAMES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="final_stage3c_continuation_v1")
    p.add_argument("--hours", type=float, default=2.3)
    args = p.parse_args()
    if not 0 < args.hours <= 3:
        p.error("--hours must be in (0, 3]")
    if not args.name or any(x in args.name for x in "\\/:*?\"<>|") or args.name in (".", ".."):
        p.error("Unsafe run name")
    run = ROOT / "runs" / args.name
    if run.exists():
        p.error(f"Run already exists: {run}")
    if digest(SOURCE) != EXPECTED:
        raise SystemExit("Original local scratch checkpoint is missing or changed")
    if not torch.cuda.is_available() or "3050" not in torch.cuda.get_device_name(0):
        raise SystemExit("RTX 3050 CUDA device is unavailable")
    if any(len(list((ROOT / "data/experimental/stage3c_v1/images" / split).iterdir())) != n
           for split, n in (("train", 5417), ("val", 790), ("test", 1473))):
        raise SystemExit("Original Stage 3C image split count changed")
    model = YOLO(str(SOURCE))
    if tuple(model.names[i] for i in range(6)) != NAMES:
        raise SystemExit("Checkpoint six-class order changed")
    settings = dict(data=str(ROOT / "configs/stage3c_data.yaml"), project=str(ROOT / "runs"),
                    name=args.name, exist_ok=False, pretrained=False, resume=False,
                    device=0, seed=42, deterministic=True, imgsz=640, batch=8, workers=0,
                    epochs=40, time=args.hours, patience=8, cache=False, val=True,
                    split="val", plots=True, save=True, save_period=2, amp=False,
                    optimizer="SGD", lr0=0.001, momentum=0.9, weight_decay=0.0005,
                    cos_lr=True, lrf=0.1, warmup_epochs=2, close_mosaic=5)
    provenance = {
        "status": "EXPERIMENTAL / PROVISIONAL ANNOTATIONS / NOT STAGE 7C",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "starting_checkpoint": str(SOURCE.relative_to(ROOT)),
        "starting_checkpoint_sha256": EXPECTED,
        "scratch_origin": "Stage 4A initialized from configs/yolo11n.yaml random weights",
        "external_pretrained_weights": False,
        "train_images": 5417, "provisional_validation_images": 790,
        "held_out_test_images_used": 0,
        "dataset_yaml_sha256": digest(ROOT / "configs/stage3c_data.yaml"),
        "ledger_sha256": digest(ROOT / "data/experimental/stage3c_v1/ledger.csv"),
        "arguments": settings, "python": platform.python_version(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
    }
    # Ultralytics creates the run directory. Precreating it makes Ultralytics
    # auto-increment the name, so write provenance after it reveals save_dir.
    evidence = run / "continuation_provenance.json"
    try:
        model.train(**settings)
    except BaseException as exc:
        provenance["outcome"] = f"interrupted_or_failed: {type(exc).__name__}: {exc}"
        raise
    else:
        provenance["outcome"] = "completed_with_epoch_or_time_or_patience_stop"
    finally:
        provenance["finished_utc"] = datetime.now(timezone.utc).isoformat()
        actual_run = Path(model.trainer.save_dir) if model.trainer else run
        provenance["actual_run_dir"] = str(actual_run)
        evidence = actual_run / "continuation_provenance.json"
        evidence.parent.mkdir(parents=True, exist_ok=True)
        evidence.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
