"""Read-only integrity and arithmetic audit of the final Model C test artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/evaluation/model_c_final_test"
BASE = ROOT / "data/experimental/stage3c_v1"
NAMES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def close(a: float, b: float) -> None:
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
        raise AssertionError(f"Arithmetic mismatch: {a} != {b}")


def main() -> None:
    provenance = json.loads((OUT / "prediction_provenance.json").read_text(encoding="utf-8"))
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    overall = metrics["overall"]
    per_class = metrics["per_class"]
    preds = read_csv(OUT / "predictions.csv")
    timings = read_csv(OUT / "timings.csv")
    class_table = read_csv(OUT / "per_class_metrics.csv")
    comparison = read_csv(OUT / "comparison_vs_original.csv")
    assert provenance["checkpoint_sha256"] == "e3e0709714e20a6849eeb3d08c80e87b6f2877f7bf855d0c0385bf98bbeb38d6"
    assert len(preds) == provenance["detection_count"]
    assert len(timings) == len({row["image_id"] for row in timings}) == 1473
    assert len(class_table) == 6 and len(comparison) == 11
    assert [row["class_name"] for row in per_class] == list(NAMES)
    support = Counter()
    for label in (BASE / "labels/test").glob("*.txt"):
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                support[int(line.split()[0])] += 1
    assert sum(support.values()) == sum(row["support_objects"] for row in per_class)
    for cid, row in enumerate(per_class):
        assert row["support_objects"] == support[cid] == row["tp"] + row["fn"]
        close(row["precision"], row["tp"] / (row["tp"] + row["fp"]) if row["tp"] + row["fp"] else 0)
        close(row["recall"], row["tp"] / (row["tp"] + row["fn"]))
        close(row["f1"], 2 * row["tp"] / (2 * row["tp"] + row["fp"] + row["fn"]))
        for key in ("ap50", "ap75", "ap50_95"):
            assert 0 <= row[key] <= 1
        table = class_table[cid]
        for key in ("tp", "fp", "fn", "support_objects"):
            assert int(table[key]) == row[key]
    for key in ("tp", "fp", "fn"):
        assert overall[key] == sum(row[key] for row in per_class)
    assert overall["tp"] + overall["fp"] == sum(float(row["confidence"]) >= .25 for row in preds)
    close(overall["precision"], overall["tp"] / (overall["tp"] + overall["fp"]))
    close(overall["recall"], overall["tp"] / (overall["tp"] + overall["fn"]))
    close(overall["f1"], 2 * overall["tp"] / (2 * overall["tp"] + overall["fp"] + overall["fn"]))
    close(overall["map50"], sum(row["ap50"] for row in per_class) / 6)
    close(overall["map50_95"], sum(row["ap50_95"] for row in per_class) / 6)
    latencies = [float(row["latency_ms"]) for row in timings]
    close(overall["timing"]["mean_latency_ms"], sum(latencies) / len(latencies))
    close(overall["timing"]["fps_model_only"], 1000 * len(latencies) / sum(latencies))
    matrix = metrics["confusion_raw"]
    normalized = metrics["confusion_normalized"]
    assert len(matrix) == len(normalized) == 7
    for cid in range(6):
        assert sum(matrix[cid]) == support[cid]
    for raw, norm in zip(matrix, normalized):
        assert len(raw) == len(norm) == 7
        if sum(raw):
            close(sum(norm), 1)
            for value, ratio in zip(raw, norm):
                close(ratio, value / sum(raw))
    image_files = ("confusion_raw.png", "confusion_normalized.png", "precision_recall.png",
                   "f1_confidence.png", "precision_confidence.png", "recall_confidence.png",
                   "training_validation_curves.png")
    for name in image_files:
        with Image.open(OUT / name) as image:
            image.verify()
    assert len(read_csv(OUT / "training_lineage.csv")) == 72
    assert (OUT / "evaluation_report.md").is_file()
    for line in (OUT / "ARTIFACTS.sha256").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        actual = hashlib.sha256((OUT / relative).read_bytes()).hexdigest()
        assert actual == expected, relative
    print(json.dumps({"verified_images": 1473, "detections": len(preds),
                      "test_boxes": sum(support.values()),
                      "tp": overall["tp"], "fp": overall["fp"], "fn": overall["fn"],
                      "charts": len(image_files), "artifact_manifest_verified": True}, indent=2))


if __name__ == "__main__":
    main()
