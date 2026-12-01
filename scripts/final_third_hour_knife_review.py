"""Visual diagnostic for second-hour knife false positives on validation only."""
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/experimental/stage3c_v1"
OUT = ROOT / "runs/final_third_hour_continuation/knife_review"
IMAGES = (
    "cf62d3ba83a0a1b4e26d.jpg",
    "728880dc171aa2eb96ba.jpg",
    "d77b8dd063c7869e62c9.jpg",
    "d607a97f9202d5bd9951.jpg",
    "602d1068d6ad0f392b91.jpg",
)
MODELS = (
    ("D_third_hour", ROOT / "runs/final_third_hour_continuation/weights/best.pt"),
    ("C_second_hour", ROOT / "runs/final_second_hour_continuation/weights/best.pt"),
)


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Review output already exists: {OUT}")
    OUT.mkdir(parents=True)
    models = [(name, YOLO(str(path))) for name, path in MODELS]
    for filename in IMAGES:
        frame = cv2.imread(str(BASE / "images/val" / filename))
        if frame is None:
            raise RuntimeError(filename)
        h, w = frame.shape[:2]
        label = BASE / "labels/val" / (Path(filename).stem + ".txt")
        ground = []
        for line in dict.fromkeys(label.read_text().splitlines()):
            cid, x, y, bw, bh = map(float, line.split())
            if int(cid) == 4:
                ground.append((round((x-bw/2)*w), round((y-bh/2)*h),
                               round((x+bw/2)*w), round((y+bh/2)*h)))
        panels = []
        for name, model in models:
            panel = frame.copy()
            for x1, y1, x2, y2 in ground:
                cv2.rectangle(panel, (x1,y1), (x2,y2), (0,255,0), 3)
            result = model.predict(frame, imgsz=640, conf=.25, iou=.70,
                                   device=0, verbose=False)[0]
            for box in result.boxes:
                if int(box.cls[0]) != 4:
                    continue
                x1,y1,x2,y2 = (round(float(v)) for v in box.xyxy[0].tolist())
                cv2.rectangle(panel, (x1,y1), (x2,y2), (0,0,255), 2)
                cv2.putText(panel, f"knife {float(box.conf[0]):.2f}",
                            (x1,max(20,y1-5)), cv2.FONT_HERSHEY_SIMPLEX,
                            .65, (0,0,255), 2)
            cv2.putText(panel, name, (10,30), cv2.FONT_HERSHEY_SIMPLEX,
                        .8, (255,255,255), 2)
            panels.append(panel)
        side = cv2.hconcat(panels)
        if side.shape[1] > 2200:
            side = cv2.resize(side, (2200, round(side.shape[0]*2200/side.shape[1])))
        cv2.imwrite(str(OUT / filename), side)


if __name__ == "__main__":
    main()
