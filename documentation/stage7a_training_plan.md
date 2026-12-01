# Stage 7A — bounded scratch-model improvement and evaluation plan

**Planning only; no Stage 7A training or new test evaluation.** The [dataset audit](stage7a_accuracy_improvement_audit.md) and [repair plan](stage7a_dataset_repair_plan.md) are the data gates for Stage 7B. Keep the fixed six classes and the scratch-trained lineage. No COCO or other pretrained weights may initialize this experiment.

## Choose a starting point after data repair

| Option | What it does | Benefit | Risk and cost |
|---|---|---|---|
| **A. Fine-tune existing scratch checkpoint** | Load `runs/scratch_yolo11n_stage3c_experimental_b16/weights/best.pt` (SHA-256 `1bb3228630eb609b71cfb773ba67212c7641e0d477bdc4b79883ecd747c28a24`) as the only initial weights, then start a **new** run with `resume=False`. | Uses the 12 epochs of learning already paid for; fastest way to test whether a materially corrected dataset helps. The checkpoint was originally initialized from `configs/yolo11n.yaml` with random weights. | It may retain bias learned from missing person labels and product imagery. Fine-tuning on only a few corrected images will not establish improvement. |
| B. Restart from random YOLO11n weights | Construct `YOLO('configs/yolo11n.yaml')`, verify no checkpoint is loaded, and train on the **same reviewed dataset/split** with `pretrained=False`. | Removes inherited missing-label bias; useful controlled comparison if the new dataset changes substantially. | Needs more epochs and GPU time. The earlier fresh run was still improving at epoch 12, so a 12-epoch restart would be inconclusive. |

**Recommendation:** after a reviewed six-class train/validation set, verified negatives, and a frozen independent scene protocol exist, run **A first**. Do not use an optimizer-state `resume=True` from the Stage 4A `last.pt` when the data changes: that would continue the old run schedule and provenance. Fine-tuning from `best.pt` with `resume=False` creates a distinct experiment. If the reviewed data differs substantially from Stage 3C or validation shows persistent person/knife suppression, consider B on the *same* frozen data as a controlled second experiment. Select between them using validation only. The previous 1,473-image provisional test is historical and cannot be a tuning target.

## Hardware, timing, and bounded configuration

Stage 4A used an RTX 3050 Laptop GPU with **6 GB VRAM**, `imgsz=640`, batch **16**, `workers=0`, `amp=False`, and completed **12 epochs in 2,078.32 seconds**: **173.2 seconds/epoch** on 5,417 train images plus validation. Its batch-16 smoke test peaked at **3.90 GB allocated** and the full log displayed about **4.5 GB**; this is not a guarantee for a changed dataset. The installed run used Ultralytics **8.3.233**, PyTorch **2.9.1+cu128**, Python **3.13.9**. [Stage 4A report](stage4a_scratch_training_report.md) and [saved arguments](../runs/scratch_yolo11n_stage3c_experimental_b16/args.yaml) retain the exact baseline.

For option A, start at **640 pixels, batch 8, maximum 30 epochs, patience 8, validation each epoch, `save_period=5`, `workers=0`, `amp=False`, `cache=False`, seed 42, deterministic mode**, and a new run name. Batch 8 gives memory headroom for scene diversity and variable object counts. Use `SGD`, initial learning rate `0.001`, momentum `0.9`, weight decay `0.0005`, cosine schedule to 10% of initial rate, two warmup epochs, and close mosaic for the final five epochs. These are a single bounded trial, not a tuned claim; log the actual arguments and do not search settings on test data. If a short **train-only** smoke check shows memory pressure, reduce batch to 4 and record the revision; if it fits, keep batch 8 for the comparison. A changed dataset size or image mix requires a fresh timing measurement.

The Stage 5C plan estimated **30–45 minutes for eight batch-8 epochs**, unbenchmarked. At that rough rate, **30 batch-8 epochs would be about 1.9–2.8 hours**, plus data setup and later evaluation. At the observed batch-16 rate, 30 epochs would be about **87 minutes**, but batch 16 is not the conservative memory choice. For option B, a provisional **60-epoch maximum, patience 15** would be about **2.9 hours at the old batch-16 rate** or **3.8–5.6 hours at the unbenchmarked batch-8 range**. These are resource estimates, not scheduled run times or accuracy predictions. Early stopping can shorten either run. Budget disk for new `best.pt`, `last.pt`, periodic checkpoints, plots, and a manifest; never reuse the Stage 4A run directory.

Before either run, verify dataset/version hashes, six-class ID order, per-split class support, six-class review decisions, explicit negative status, source-group separation, no train/test overlap, and rights/provenance records. Save the train/val/test manifests and software/GPU versions with the run. Check validation box/class/DFL losses, per-class AP and PR curves each epoch, and compare fixed operating-point recall/precision against the frozen baseline validation pass. Stop for NaN loss, memory failure, group leakage, or a source-label mapping mismatch. Save `best.pt` and `last.pt`; if a **new** run is interrupted, resume only its own `last.pt` with identical frozen data/config, recording the resume event.

## Validation-based acceptance gate

First, fully review and freeze the Stage 7B validation labels and group IDs. Require enough independent positives to make each focus metric interpretable; target **at least 30 positive source groups per focus class** and **at least 30 verified target-free image groups** for false-positive assessment. If support is smaller, report descriptive results and defer a pass/fail claim. Run the unchanged Stage 4A checkpoint on this **same frozen validation set** at the same 640-pixel settings to establish the baseline. Freeze an operating confidence and NMS IoU from validation before examining independent test/CCTV holdouts; report AP over confidence rankings as well as fixed-threshold metrics. Compare both models on identical images, class definitions, matching IoU, device, and end-to-end timing code. Bootstrap uncertainty by scene/source group where sample size permits.

Proposed **validation acceptance criteria** for a Stage 7B candidate, all relative to that same-set baseline:

| Measure | Proposed gate |
|---|---|
| Person | AP50 improves by **≥0.05 absolute** and recall at the frozen operating point by **≥0.10 absolute**; inspect misses in varied scenes. |
| Knife | AP50 improves by **≥0.05** and operating-point recall by **≥0.10**; inspect small/handheld boxes. |
| Pistol | Operating-point precision does not fall by more than **0.03**, AP75 improves by **≥0.03**, and oversized/incorrect boxes are manually inspected. |
| Helmet | AP50 does not fall, and industrial-hard-hat examples remain localized; record any gain or loss separately. |
| Other classes and overall | Vest and backpack AP50 do not fall by more than **0.03** each; overall mAP50–95 improves by **≥0.02** and mAP50 does not fall. |
| Verified target-free images | False detections per image and pistol false detections per image do **not increase** at the frozen operating point. Report support and scene-level counts, including large false boxes. |
| RTX 3050 inference | End-to-end batch-1 FPS on the same decoded webcam/CCTV clips is at least **80% of the baseline**, with decoding, preprocessing, inference, NMS, and drawing boundaries stated. Report latency distribution. |

These gates are proposed decision thresholds, **not promised improvements**. The historic Stage 4B provisional test metrics are context, not the baseline for this new validation gate. If a gate fails, diagnose on train/validation and repair data or training; do not use the old test to choose a favorable candidate. Report all six classes, support, TP/FP/FN, precision, recall, F1, AP50, AP75, mAP50, mAP50–95, matched IoU, raw/normalized confusion matrices, PR/confidence curves, and latency/FPS. Show false positives on reviewed negatives and representative failures, not only successful stills.

After selection, evaluate once on a **new frozen, reviewed, group-independent test set** if one exists. Separately assess webcam footage and at least two independent CCTV scenes with reviewed six-class annotations; the existing four `cctv_test.gif` frames constitute only one scene and are currently Hold. Track person/knife misses, pistol precision and localization, helmet, false positives per negative frame/minute, and end-to-end FPS. Preserve the prior Stage 4B reports and explicitly label any new protocol as different. If the reviewed independent set is unavailable, state that the validation result is provisional and do not claim real-world generalization.

## Stage 7B commands, gated by the reviewed dataset

From the repository root, first reproduce the read-only audit and resolve the existing Hold queue:

```powershell
.\.venv\Scripts\python.exe scripts\stage7a_audit.py
.\.venv\Scripts\python.exe scripts\stage5c_review_server.py --port 8766
```

Stage 7B must then implement the 72-item train review queue, materialize `data/experimental/stage7b_v1` only from reviewed decisions, write `configs/stage7b_data.yaml`, freeze group-separated validation/test manifests, and add a preflight for those artifacts. The following commands are **for after that gate**; `configs/stage7b_data.yaml` intentionally does not exist in Stage 7A:

```powershell
# Baseline on the new reviewed validation set; store class-wise output separately.
.\.venv\Scripts\yolo.exe detect val model=runs/scratch_yolo11n_stage3c_experimental_b16/weights/best.pt data=configs/stage7b_data.yaml split=val imgsz=640 batch=8 device=0 project=runs name=stage7b_baseline_val_v1 exist_ok=False

# Option A: new optimizer schedule initialized only from our scratch-trained checkpoint.
.\.venv\Scripts\yolo.exe detect train model=runs/scratch_yolo11n_stage3c_experimental_b16/weights/best.pt data=configs/stage7b_data.yaml pretrained=False resume=False imgsz=640 batch=8 epochs=30 patience=8 save=True save_period=5 val=True split=val device=0 workers=0 amp=False cache=False seed=42 deterministic=True optimizer=SGD lr0=0.001 lrf=0.1 momentum=0.9 weight_decay=0.0005 cos_lr=True warmup_epochs=2 close_mosaic=5 project=runs name=scratch_yolo11n_stage7b_finetune_v1 exist_ok=False

# Only if that new run is interrupted and its frozen data/config are unchanged:
.\.venv\Scripts\yolo.exe detect train resume=True model=runs/scratch_yolo11n_stage7b_finetune_v1/weights/last.pt
```

Verify the installed Ultralytics CLI version and effective `args.yaml` before the first real run. The local installed `YOLO.train` implementation loads the supplied `.pt` into a new trainer when `resume=False`; `pretrained=False` prevents a separate external initialization, and `resume=True` is reserved for the new run's own `last.pt`. A Stage 7B evaluation adapter must compute fixed-threshold per-class and negative-frame measures against its new manifest; do not point the existing Stage 3C test evaluator at the new dataset without adapting its provenance and split checks.
