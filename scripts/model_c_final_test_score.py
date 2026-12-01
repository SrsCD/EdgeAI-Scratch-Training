"""Score saved Model C test predictions using the original Stage 4B definitions."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/experimental/stage3c_v1"
OUT = ROOT / "reports/evaluation/model_c_final_test"
ORIGINAL = ROOT / "reports/evaluation/stage3c_experimental_test/metrics.json"
EXPECTED_CHECKPOINT = "e3e0709714e20a6849eeb3d08c80e87b6f2877f7bf855d0c0385bf98bbeb38d6"
RUNS = (
    ("Original scratch", ROOT / "runs/scratch_yolo11n_stage3c_experimental_b16/results.csv"),
    ("A continuation", ROOT / "runs/final_stage3c_continuation_v12/results.csv"),
    ("B continuation", ROOT / "runs/final_one_hour_continuation/results.csv"),
    ("C continuation", ROOT / "runs/final_second_hour_continuation/results.csv"),
)

sys.path.insert(0, str(ROOT / "src"))
from edgeai_scratch.detection_eval import NAMES, evaluate  # noqa: E402
import stage3b_evaluate as stage4b  # noqa: E402


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fmt(value: float | None, places: int = 4) -> str:
    return "—" if value is None else f"{value:.{places}f}"


def lineage_curves() -> tuple[int, list[dict]]:
    import matplotlib.pyplot as plt

    merged = []
    segments = []
    for stage, path in RUNS:
        rows = stage4b.read_csv(path)
        if not rows:
            raise ValueError(f"No training rows: {path}")
        start = len(merged) + 1
        for row in rows:
            merged.append({"stage": stage, "stage_epoch": row["epoch"],
                           "lineage_record": len(merged) + 1, **row})
        segments.append((stage, start, len(merged)))
    stage4b.write_csv(OUT / "training_lineage.csv", merged, list(merged[0]))
    x = [int(row["lineage_record"]) for row in merged]
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for key, label in (("train/box_loss", "Train box"),
                       ("val/box_loss", "Val box"),
                       ("train/cls_loss", "Train class"),
                       ("val/cls_loss", "Val class"),
                       ("train/dfl_loss", "Train DFL"),
                       ("val/dfl_loss", "Val DFL")):
        axes[0].plot(x, [float(row[key]) for row in merged], label=label)
    for key, label in (("metrics/precision(B)", "Val precision"),
                       ("metrics/recall(B)", "Val recall"),
                       ("metrics/mAP50(B)", "Val mAP50"),
                       ("metrics/mAP50-95(B)", "Val mAP50–95")):
        axes[1].plot(x, [float(row[key]) for row in merged], label=label)
    for ax in axes:
        for stage, start, end in segments[1:]:
            ax.axvline(start - .5, color="gray", ls="--", lw=.8)
        ax.grid(alpha=.2)
        ax.legend(ncol=3, fontsize=8)
    axes[0].set(ylabel="Loss", title="Final Model C lineage: training and provisional validation")
    axes[1].set(xlabel="Epoch record across four training stages", ylabel="Validation metric")
    fig.tight_layout()
    fig.savefig(OUT / "training_validation_curves.png", dpi=160)
    plt.close(fig)
    return len(merged), merged


def main() -> None:
    provenance_path = OUT / "prediction_provenance.json"
    if not provenance_path.is_file() or (OUT / "INCOMPLETE_PREDICTION_EXPORT.txt").exists():
        raise SystemExit("A complete Model C prediction export is required")
    if (OUT / "metrics.json").exists():
        raise SystemExit("Test predictions have already been scored")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    pred_path, timing_path = OUT / "predictions.csv", OUT / "timings.csv"
    if (provenance["checkpoint_sha256"] != EXPECTED_CHECKPOINT
            or provenance["image_count"] != 1473
            or provenance["split"] != "test"
            or provenance["imgsz"] != 640
            or provenance["confidence_export_floor"] != .001
            or provenance["nms_iou"] != .70
            or provenance["predictions_sha256"] != digest(pred_path)
            or provenance["timings_sha256"] != digest(timing_path)):
        raise SystemExit("Prediction export provenance differs from Stage 4B protocol")
    with (BASE / "ledger.csv").open(newline="", encoding="utf-8-sig") as stream:
        ids = [r["id"] for r in csv.DictReader(stream)
               if r["assigned_split"] == "test" and r["status"] == "included"]
    if len(ids) != 1473 or len(set(ids)) != 1473:
        raise SystemExit("Test membership changed")
    ground_truth = {}
    for image_id in ids:
        label = BASE / "labels/test" / f"{image_id}.txt"
        boxes = []
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 5:
                raise ValueError(f"Invalid label: {label}")
            boxes.append({"class_id": int(parts[0]),
                          "box": tuple(map(float, parts[1:]))})
        ground_truth[image_id] = boxes
    raw = stage4b.read_csv(pred_path)
    if len(raw) != provenance["detection_count"]:
        raise ValueError("Prediction count changed")
    predictions = [{"image_id": r["image_id"], "class_id": int(r["class_id"]),
                    "confidence": float(r["confidence"]),
                    "box": tuple(float(r[key]) for key in ("cx", "cy", "w", "h"))}
                   for r in raw]
    timing_rows = stage4b.read_csv(timing_path)
    timings = {r["image_id"]: float(r["latency_ms"]) for r in timing_rows}
    if len(timing_rows) != len(timings):
        raise ValueError("Duplicate timing image IDs")
    print(f"Scoring {len(predictions)} saved detections", flush=True)
    result = evaluate(ground_truth, predictions, timings, .25, .50)
    result["annotation_status"] = "EXPERIMENTAL / NOT FULLY HUMAN-VERIFIED; provisional annotations"
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    status = result["annotation_status"]
    classes = [{"annotation_status": status,
                **{key: value for key, value in row.items() if not key.startswith("pr_")}}
               for row in result["per_class"]]
    stage4b.write_csv(OUT / "per_class_metrics.csv", classes, list(classes[0]))
    curves = [{"annotation_status": status, **row} for row in result["confidence_curves"]]
    stage4b.write_csv(OUT / "confidence_curves.csv", curves, list(curves[0]))
    stage4b.save_matrix(OUT / "confusion_raw.csv", result["confusion_raw"], status)
    stage4b.save_matrix(OUT / "confusion_normalized.csv", result["confusion_normalized"], status)
    stage4b.plot_matrix(result["confusion_raw"], OUT / "confusion_raw.png", "Model C test confusion: raw")
    stage4b.plot_matrix(result["confusion_normalized"], OUT / "confusion_normalized.png", "Model C test confusion: row normalized")
    stage4b.plot_curves(result, OUT)
    stage4b.PROCESSED = BASE
    stage4b.examples(ids, ground_truth, predictions, "test", OUT)
    count, merged = lineage_curves()
    original = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    if (original["overall"]["tp"] != 1019
            or original["overall"]["map50"] != 0.44271381263474135):
        raise SystemExit("Historical original test baseline changed")
    current = result["overall"]
    old = original["overall"]
    keys = ("tp", "fp", "fn", "precision", "recall", "f1", "map50",
            "map50_95", "mean_matched_iou")
    comparison = [{"metric": key, "original_stage4b": old[key],
                   "model_c_final": current[key], "difference_c_minus_original": current[key]-old[key]}
                  for key in keys]
    comparison.extend([
        {"metric": "mean_latency_ms", "original_stage4b": old["timing"]["mean_latency_ms"],
         "model_c_final": current["timing"]["mean_latency_ms"],
         "difference_c_minus_original": current["timing"]["mean_latency_ms"]-old["timing"]["mean_latency_ms"]},
        {"metric": "fps_model_only", "original_stage4b": old["timing"]["fps_model_only"],
         "model_c_final": current["timing"]["fps_model_only"],
         "difference_c_minus_original": current["timing"]["fps_model_only"]-old["timing"]["fps_model_only"]},
    ])
    stage4b.write_csv(OUT / "comparison_vs_original.csv", comparison, list(comparison[0]))
    lines = [
        "# Final selected Model C — one held-out Stage 3C test evaluation", "",
        "**Selected checkpoint:** `runs/final_second_hour_continuation/weights/best.pt`, "
        f"SHA-256 `{EXPECTED_CHECKPOINT}`. **Test status:** provisional annotations, not independently verified. "
        "Checkpoint selection was completed on validation before this test pass; no thresholds or weights were changed from test results.", "",
        "## Protocol", "",
        f"One batch-one prediction pass used all **{len(ids):,}** original held-out test images on the RTX 3050 CUDA device 0. "
        f"The Stage 3C ledger SHA-256 was `{provenance['dataset_ledger_sha256']}`. "
        f"The pass exported **{len(predictions):,}** post-NMS detections at confidence floor 0.001, image size 640, and NMS IoU 0.70, "
        "after five warmups. Model-only inference milliseconds were read from Ultralytics `result.speed` with CUDA synchronization. "
        "The same saved predictions were scored once at confidence 0.25 with confidence-ordered, one-to-one same-class matching IoU 0.50. "
        "This reproduces the original Stage 4B definitions; no second test inference pass was used.", "",
        "TP is a matched prediction, FP an unmatched prediction, and FN an unmatched provisional box. "
        "Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). "
        "AP uses 101-point interpolated precision–recall area from the saved detections at IoU 0.50 or 0.75; "
        "mAP50–95 averages six classes over IoU 0.50:0.05:0.95. "
        "Mean matched IoU averages the true-positive overlaps at confidence 0.25. "
        "FPS = 1,000 × images / summed model-only inference milliseconds, so it excludes image loading, preprocessing, NMS, video decoding, drawing, and encoding. "
        "These definitions differ from Ultralytics' built-in validation summaries; this report uses the established project Stage 4B scorer throughout.", "",
        "## Twelve requested measures", "",
        "| Measure | Model C held-out test |", "| --- | ---: |",
        f"| TP | {current['tp']:,} |", f"| FP | {current['fp']:,} |", f"| FN | {current['fn']:,} |",
        f"| Precision | {fmt(current['precision'])} |", f"| Recall | {fmt(current['recall'])} |",
        f"| F1 | {fmt(current['f1'])} |",
        "| Per-class AP@50 | See class table below |", "| Per-class AP@75 | See class table below |",
        f"| mAP@50 | {fmt(current['map50'])} |", f"| mAP@50–95 | {fmt(current['map50_95'])} |",
        f"| Mean matched-box IoU | {fmt(current['mean_matched_iou'])} |",
        f"| Model-only latency / FPS | {current['timing']['mean_latency_ms']:.3f} ms/image; {current['timing']['fps_model_only']:.2f} FPS |", "",
        "## Per-class metrics", "",
        "| Class | Test boxes | TP | FP | FN | Precision | Recall | F1 | AP@50 | AP@75 | AP@50–95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["per_class"]:
        lines.append(f"| {row['class_name']} | {row['support_objects']} | {row['tp']} | {row['fp']} | {row['fn']} | "
                     f"{fmt(row['precision'])} | {fmt(row['recall'])} | {fmt(row['f1'])} | "
                     f"{fmt(row['ap50'])} | {fmt(row['ap75'])} | {fmt(row['ap50_95'])} |")
    lines.extend(["", "## Comparison with the original Stage 4B test", "",
                  "The historical comparator is the **original 12-epoch scratch checkpoint** evaluated once by Stage 4B, "
                  "not the later 37-epoch checkpoint called A in the development comparison. "
                  "That 37-epoch continuation has no separate held-out test result here. The original report and checkpoint remain untouched.", "",
                  "| Measure | Original Stage 4B | Model C | C minus original |",
                  "| --- | ---: | ---: | ---: |"])
    for row in comparison:
        key = row["metric"]
        if key in ("mean_latency_ms", "fps_model_only"):
            lines.append(f"| {key} | {row['original_stage4b']:.3f} | {row['model_c_final']:.3f} | {row['difference_c_minus_original']:+.3f} |")
        elif key in ("tp", "fp", "fn"):
            lines.append(f"| {key} | {int(row['original_stage4b'])} | {int(row['model_c_final'])} | {int(row['difference_c_minus_original']):+d} |")
        else:
            lines.append(f"| {key} | {fmt(row['original_stage4b'])} | {fmt(row['model_c_final'])} | {row['difference_c_minus_original']:+.4f} |")
    lines.extend(["", "## Curves and matrices", "",
                  "The raw confusion matrix has ground-truth rows and prediction columns, with a background row for unmatched predictions and background column for unmatched boxes. "
                  "The normalized matrix divides each row by its row total. Cross-class overlaps appear off diagonal in this matrix; "
                  "the TP/FP/FN and AP tables use **same-class** matching as in the original Stage 4B scorer. Matrix diagonal sums therefore need not equal classwise TP.", "",
                  "- `confusion_raw.csv` / `confusion_raw.png` and `confusion_normalized.csv` / `confusion_normalized.png`.",
                  "- `precision_recall.png`, `f1_confidence.png`, `precision_confidence.png`, `recall_confidence.png`, and `confidence_curves.csv`.",
                  f"- `training_validation_curves.png` and `training_lineage.csv`: **{count} recorded epochs** across the original scratch run and A/B/C continuations, with stage boundaries. "
                  "The training stages restarted their schedules; the x-axis is record order, not one uninterrupted optimizer run. "
                  "The final C stage's own training chart remains in `runs/final_second_hour_continuation/results.png`.",
                  "- `predictions.csv`, `timings.csv`, `prediction_provenance.json`, `metrics.json`, `per_class_metrics.csv`, "
                  "`comparison_vs_original.csv`, and `prediction_examples/` contain the underlying measurements and diagnostic examples.", "",
                  "![Final Model C training and validation lineage](training_validation_curves.png)", "",
                  "## Limits", "",
                  "The Stage 3C labels and split grouping are provisional and not independently verified; missing co-occurring objects can affect scored FP/FN. "
                  "These numbers measure agreement with provisional annotations, not established field accuracy. "
                  "Image-level accuracy and specificity are omitted because detection true negatives are not defined by this protocol. "
                  "No further training, annotation edits, threshold tuning, or checkpoint reselection occurred after this test.", ""])
    (OUT / "evaluation_report.md").write_text("\n".join(lines), encoding="utf-8")
    files = [p for p in OUT.rglob("*") if p.is_file() and p.name != "ARTIFACTS.sha256"]
    (OUT / "ARTIFACTS.sha256").write_text("".join(
        f"{digest(path)}  {path.relative_to(OUT).as_posix()}\n" for path in sorted(files)), encoding="utf-8")
    print(json.dumps({"overall": current, "classes": classes,
                      "training_lineage_records": count}, indent=2), flush=True)


if __name__ == "__main__":
    main()
