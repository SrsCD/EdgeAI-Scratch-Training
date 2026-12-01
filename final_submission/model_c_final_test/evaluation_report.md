# Final selected Model C — one held-out Stage 3C test evaluation

**Selected checkpoint:** `runs/final_second_hour_continuation/weights/best.pt`, SHA-256 `e3e0709714e20a6849eeb3d08c80e87b6f2877f7bf855d0c0385bf98bbeb38d6`. **Test status:** provisional annotations, not independently verified. Checkpoint selection was completed on validation before this test pass; no thresholds or weights were changed from test results.

## Protocol

One batch-one prediction pass used all **1,473** original held-out test images on the RTX 3050 CUDA device 0. The Stage 3C ledger SHA-256 was `aa8ea6a9888101587554a96ead9270dcdfa160d27e074c55a6076cfdd369d0bb`. The pass exported **119,951** post-NMS detections at confidence floor 0.001, image size 640, and NMS IoU 0.70, after five warmups. Model-only inference milliseconds were read from Ultralytics `result.speed` with CUDA synchronization. The same saved predictions were scored once at confidence 0.25 with confidence-ordered, one-to-one same-class matching IoU 0.50. This reproduces the original Stage 4B definitions; no second test inference pass was used.

TP is a matched prediction, FP an unmatched prediction, and FN an unmatched provisional box. Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). AP uses 101-point interpolated precision–recall area from the saved detections at IoU 0.50 or 0.75; mAP50–95 averages six classes over IoU 0.50:0.05:0.95. Mean matched IoU averages the true-positive overlaps at confidence 0.25. FPS = 1,000 × images / summed model-only inference milliseconds, so it excludes image loading, preprocessing, NMS, video decoding, drawing, and encoding. These definitions differ from Ultralytics' built-in validation summaries; this report uses the established project Stage 4B scorer throughout.

## Twelve requested measures

| Measure | Model C held-out test |
| --- | ---: |
| TP | 1,245 |
| FP | 516 |
| FN | 829 |
| Precision | 0.7070 |
| Recall | 0.6003 |
| F1 | 0.6493 |
| Per-class AP@50 | See class table below |
| Per-class AP@75 | See class table below |
| mAP@50 | 0.5718 |
| mAP@50–95 | 0.4009 |
| Mean matched-box IoU | 0.8543 |
| Model-only latency / FPS | 13.410 ms/image; 74.57 FPS |

## Per-class metrics

| Class | Test boxes | TP | FP | FN | Precision | Recall | F1 | AP@50 | AP@75 | AP@50–95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| person | 156 | 7 | 2 | 149 | 0.7778 | 0.0449 | 0.0848 | 0.1699 | 0.0363 | 0.0656 |
| helmet | 448 | 246 | 139 | 202 | 0.6390 | 0.5491 | 0.5906 | 0.5824 | 0.3862 | 0.3657 |
| safety_vest | 483 | 373 | 94 | 110 | 0.7987 | 0.7723 | 0.7853 | 0.8092 | 0.6533 | 0.5568 |
| backpack | 215 | 187 | 28 | 28 | 0.8698 | 0.8698 | 0.8698 | 0.9019 | 0.8811 | 0.8063 |
| knife | 149 | 47 | 67 | 102 | 0.4123 | 0.3154 | 0.3574 | 0.2829 | 0.0995 | 0.1245 |
| pistol | 623 | 385 | 186 | 238 | 0.6743 | 0.6180 | 0.6449 | 0.6845 | 0.5454 | 0.4868 |

## Comparison with the original Stage 4B test

The historical comparator is the **original 12-epoch scratch checkpoint** evaluated once by Stage 4B, not the later 37-epoch checkpoint called A in the development comparison. That 37-epoch continuation has no separate held-out test result here. The original report and checkpoint remain untouched.

| Measure | Original Stage 4B | Model C | C minus original |
| --- | ---: | ---: | ---: |
| tp | 1019 | 1245 | +226 |
| fp | 700 | 516 | -184 |
| fn | 1055 | 829 | -226 |
| precision | 0.5928 | 0.7070 | +0.1142 |
| recall | 0.4913 | 0.6003 | +0.1090 |
| f1 | 0.5373 | 0.6493 | +0.1120 |
| map50 | 0.4427 | 0.5718 | +0.1291 |
| map50_95 | 0.2903 | 0.4009 | +0.1106 |
| mean_matched_iou | 0.8275 | 0.8543 | +0.0268 |
| mean_latency_ms | 9.156 | 13.410 | +4.254 |
| fps_model_only | 109.214 | 74.569 | -34.646 |

## Curves and matrices

The raw confusion matrix has ground-truth rows and prediction columns, with a background row for unmatched predictions and background column for unmatched boxes. The normalized matrix divides each row by its row total. Cross-class overlaps appear off diagonal in this matrix; the TP/FP/FN and AP tables use **same-class** matching as in the original Stage 4B scorer. Matrix diagonal sums therefore need not equal classwise TP.

- `confusion_raw.csv` / `confusion_raw.png` and `confusion_normalized.csv` / `confusion_normalized.png`.
- `precision_recall.png`, `f1_confidence.png`, `precision_confidence.png`, `recall_confidence.png`, and `confidence_curves.csv`.
- `training_validation_curves.png` and `training_lineage.csv`: **72 recorded epochs** across the original scratch run and A/B/C continuations, with stage boundaries. The training stages restarted their schedules; the x-axis is record order, not one uninterrupted optimizer run. The final C stage's own chart is [results.png](../../runs/final_second_hour_continuation/results.png).
- The copied aggregate tables include `prediction_provenance.json`, `per_class_metrics.csv`, and `comparison_vs_original.csv`. Raw predictions, timings, metrics JSON, and diagnostic source-image examples remain locally under ignored `reports/evaluation/model_c_final_test/`; they are not distributed because they can expose source imagery or source-level records.

![Final Model C training and validation lineage](training_validation_curves.png)

## Limits

The Stage 3C labels and split grouping are provisional and not independently verified; missing co-occurring objects can affect scored FP/FN. These numbers measure agreement with provisional annotations, not established field accuracy. The latency comparison comes from separate runs and can reflect runtime conditions; it is model-only, not measured video throughput. Image-level accuracy and specificity are omitted because detection true negatives are not defined by this protocol. No further training, annotation edits, threshold tuning, or checkpoint reselection occurred after this test.
