"""Inspect representative real-video frames with three Stage 3C checkpoints."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageSequence
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/final_second_hour_continuation/video_spotcheck"
CHECKPOINTS = {
    "A_37_epoch": ROOT / "runs/final_stage3c_continuation_v12/weights/best.pt",
    "B_first_hour": ROOT / "runs/final_one_hour_continuation/weights/best.pt",
    "C_second_hour": ROOT / "runs/final_second_hour_continuation/weights/best.pt",
}


def frames():
    gif = ROOT / "data/demo_videos/cctv_test.gif"
    with Image.open(gif) as im:
        for index, frame in enumerate(ImageSequence.Iterator(im)):
            if index == 11:
                yield "cctv_011", cv2.cvtColor(np.array(frame.convert("RGB")), cv2.COLOR_RGB2BGR)
                break
    video = cv2.VideoCapture(str(ROOT / "data/demo_videos/robbery_demo.mp4"))
    if not video.isOpened():
        raise RuntimeError("Cannot open robbery_demo.mp4")
    try:
        for index in (0, 210, 275, 360):
            video.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = video.read()
            if not ok:
                raise RuntimeError(f"Cannot read robbery frame {index}")
            yield f"robbery_{index:03d}", frame
    finally:
        video.release()


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Spot-check output already exists: {OUT}")
    OUT.mkdir(parents=True)
    models = {name: YOLO(str(path)) for name, path in CHECKPOINTS.items()}
    rows = []
    for frame_name, frame in frames():
        height, width = frame.shape[:2]
        panels = []
        for model_name, model in models.items():
            result = model.predict(frame, imgsz=640, conf=0.25, iou=0.70,
                                   device=0, verbose=False)[0]
            annotated = frame.copy()
            for box in result.boxes:
                cid = int(box.cls[0])
                score = float(box.conf[0])
                x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
                area = max(0, x2-x1) * max(0, y2-y1) / (width*height)
                rows.append(dict(frame=frame_name, model=model_name,
                                 class_name=model.names[cid], confidence=round(score, 4),
                                 x1=round(x1, 1), y1=round(y1, 1),
                                 x2=round(x2, 1), y2=round(y2, 1),
                                 area_fraction=round(area, 4)))
                cv2.rectangle(annotated, (round(x1), round(y1)),
                              (round(x2), round(y2)), (0, 0, 255), 2)
                cv2.putText(annotated, f"{model.names[cid]} {score:.2f}",
                            (round(x1), max(15, round(y1)-4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            cv2.putText(annotated, model_name, (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            panels.append(annotated)
        cv2.imwrite(str(OUT / f"{frame_name}.jpg"), cv2.hconcat(panels))
    with (OUT / "detections.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("frame", "model", "class_name", "confidence",
                                                    "x1", "y1", "x2", "y2", "area_fraction"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} detections across 5 frames and 3 checkpoints to {OUT}")


if __name__ == "__main__":
    main()
