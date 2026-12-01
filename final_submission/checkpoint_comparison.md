# Historical checkpoint decision: A continuation

**Current selection is Model C.** This document records the earlier A-continuation decision and has not been recalculated using the held-out test. The current validation-only selection is kept locally at `runs/final_third_hour_continuation/FINAL_COMPARISON.md`; see the [Model C final test results](model_c_final_test/evaluation_report.md).

The selected checkpoint is `runs/final_stage3c_continuation_v12/weights/best.pt`, SHA-256 `350d4b9032a6cfcf1928cb2794ac02ea89d4ba45d01dd8f752142502fcecb878`. It is a **37-epoch continuation from the original randomly initialized YOLO11n lineage**, not a model initialized from external pretrained weights. The single continuation used the original provisional 5,417-image training split, monitored the original provisional 790-image validation split, and did not load the 1,473-image held-out test split. Stage 7B.4's 580 unapproved images were excluded. Training took about 2.29 hours on the RTX 3050 6 GB, with batch 8, validation each epoch, checkpoint saves every two epochs, patience 8, and a 2.3-hour cap. This is a local research experiment, **not a passed Stage 7C clean-data gate**.

## Frozen small validation comparison

The [sample manifest](validation_sample.csv) freezes 72 distinct Stage 3C validation images (12 selected for each class; multi-class images also contribute labels to other classes). Both checkpoints used image size 640, confidence 0.25, NMS IoU 0.70, and greedy same-class matching IoU 0.50. The sample was fixed before the continuation completed. Identical duplicate label rows were removed for scoring, as in Ultralytics validation. The [machine-readable comparison](development_validation_comparison/comparison.json) and per-image CSVs retain counts and settings.

| Class | Labeled boxes | Original precision / recall | Continuation precision / recall | TP, original → continuation |
| --- | ---: | ---: | ---: | ---: |
| person | 41 | undefined / 0.000 | 0.500 / 0.024 | 0 → 1 |
| helmet | 45 | 0.762 / 0.356 | 0.769 / 0.444 | 16 → 20 |
| safety_vest | 49 | 0.667 / 0.571 | 0.806 / 0.592 | 28 → 29 |
| backpack | 13 | 0.647 / 0.846 | 0.846 / 0.846 | 11 → 11 |
| knife | 12 | 0.000 / 0.000 | 0.750 / 0.250 | 0 → 3 |
| pistol | 13 | 0.167 / 0.231 | 0.400 / 0.308 | 3 → 4 |

Pistol false positives fell from **15 to 6** on this provisional-label sample. However, candidate pistol boxes covering at least 80% of an image increased from **2 to 5**, including visually false boxes over a backpack promotion and two knife images. One original oversized pistol false positive appeared on a helmet scene. These are important localization failures that the improved aggregate scores do not erase. The continuation also predicts a **full-frame pistol at confidence 0.33 on a target-free synthetic gradient**; the original self-test returns no box. The synthetic result is a failure example, not a real-scene false-positive rate.

At the best training checkpoint, Ultralytics' full provisional-validation mAP@50 / mAP@50–95 was **0.564 / 0.393**, versus **0.451 / 0.296** at the original run's recorded last epoch. These are agreement scores against provisional labels, and the full-validation person recall for the continuation was only **0.023**. This comparison does not replace the preserved historical held-out test report or establish independent accuracy.

## Actual frame-by-frame video

The local annotated MP4s and CSV logs are in `runs/final_submission/video_comparison/` and remain outside Git. The original post-training reruns are used here so that the CPU timing comparison is not affected by concurrent GPU training.

| Input | Frames | Original detections | Continuation detections | Visual result |
| --- | ---: | --- | --- | --- |
| `data/demo_videos/cctv_test.gif` | 22 | none | none | Both miss the visible people and knife. The three visible people in a reviewed middle frame receive no boxes. |
| `data/demo_videos/robbery_demo.mp4` | 366 | 64 pistol, 165 backpack | 411 pistol, 0 backpack | The revolver is visible throughout sampled frames. The continuation removes the clearly wrong backpack labels, but many pistol boxes include substantial hand and background; 166 candidate boxes cover ≥80% of a frame versus 49 original boxes. These are frame-level counts, not distinct objects or ground-truth accuracy. |

Representative annotated frames were visually inspected at frame 11 of the CCTV clip and frames 0, 210, 275 and 360 of the revolver clip. The 7-frame spot check of an existing webcam recording showed similar vest and backpack predictions from both models, but that recording already contains overlays and a phone showing selected images, so it is not an independent PPE scene or a clean evaluation.

| CPU video timing | Original model-only mean | Continuation model-only mean | Original end-to-end | Continuation end-to-end |
| --- | ---: | ---: | ---: | ---: |
| CCTV GIF | 69.36 ms/frame | 68.53 ms/frame | 12.26 FPS | 11.20 FPS |
| Revolver MP4 | 37.58 ms/frame | 38.65 ms/frame | 8.32 FPS | 9.00 FPS |

The FPS figures include decode, drawing and MP4 encoding for end-to-end, and exclude playback. They do not show a reliable speed advantage for either checkpoint. The GPU historical test model-only latency is a different measurement and is listed separately in [original_metrics.md](original_metrics.md).

## Decision and limit

The earlier **A-continuation demonstration** used this checkpoint because it improved the paired sample for five classes, reduced sample pistol false-positive count, and replaced the robbery clip's false backpack labels with the correct weapon class. That historical decision was superseded by Model C. Person detection in this A comparison remained nearly absent, the CCTV clip failed completely, and candidate pistol boxes could be large and false. Do not present A or Model C as a dependable surveillance or weapon-alert system. The original 12-epoch checkpoint, its evaluation, and the distributed LFS copy remain intact and available as the fallback.
