# Original 12-epoch evaluation: 12 requested measures

This is the **existing, unchanged** evaluation on 1,473 images from the provisional Stage 3C held-out test split. The test labels are not fully human verified, and group independence is unresolved. This table is historical context; it is not the small validation comparison used to select the final demonstration checkpoint.

Detection confidence was 0.25 and same-class matching IoU was 0.50. The complete per-class AP@50 and AP@75 values are in [per_class_metrics.csv](original_test_evaluation/per_class_metrics.csv).

| Measure | Original result |
| --- | ---: |
| True positives (TP) | 1,019 |
| False positives (FP) | 700 |
| False negatives (FN) | 1,055 |
| Precision | 0.5928 |
| Recall | 0.4913 |
| F1 | 0.5373 |
| AP@50 | Per-class in CSV; six-class mean 0.4427 |
| AP@75 | Per-class in CSV; six-class mean 0.3266 (calculated from the six recorded AP@75 values) |
| mAP@50 | 0.4427 |
| mAP@50–95 | 0.2903 |
| Mean matched-box IoU | 0.8275 |
| Model-only latency / FPS | 9.156 ms per image / 109.21 FPS |

The AP@50 and mAP@50 lines overlap at the aggregate level because mAP@50 is the mean of the six class AP@50 values. FPS is model-only and excludes video decoding, drawing, and encoding. The original raw and normalized confusion matrices, training curves, PR curve, class table, and evaluation report are in `original_test_evaluation/`.
