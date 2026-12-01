# EdgeAI Surveillance — scratch-trained YOLO11n

An experimental six-class object detector for local video and webcam demonstrations. YOLO11n was initialized from its architecture YAML with random weights, then trained and continued on the same provisional Stage 3C dataset. The repository contains application and cloud source, aggregate evaluation artifacts, tests, and the original 12-epoch scratch checkpoint in Git LFS. It is independent of EdgeAI-Surveillance (Model A).

The selected final **Model C** checkpoint is `runs/final_second_hour_continuation/weights/best.pt`, SHA-256 `e3e0709714e20a6849eeb3d08c80e87b6f2877f7bf855d0c0385bf98bbeb38d6`. Its [one-time held-out test report](final_submission/model_c_final_test/evaluation_report.md), comparison, matrices, and curves are included. The checkpoint itself remains local: it contains embedded personal workstation paths and has not been cleared for public redistribution. The [final submission guide](final_submission/README.md) explains local use and limitations. A clean clone can run the **original** 12-epoch checkpoint after Git LFS installation; it cannot reproduce Model C inference without the separately supplied, hash-verified Model C checkpoint.

The [Stage 9 platform guide](documentation/stage9_setup_guide.md) covers temporal confirmation, SQLite logging and reviews, the local dashboard, and optional Supabase sync and cloud dashboard. Automatic confirmation means a detection persisted for the configured duration; it is not human verification. The optional [pretrained-assisted hybrid demo](final_submission/hybrid_demo/README.md) uses COCO pretrained weights for some classes and labels every source. Its predictions are **not** Model C academic results.

**The results measure agreement with provisional annotations, not independently verified real-world accuracy.** Dataset image rights, annotation completeness, and some scene-group independence remain unresolved. Do not use predictions as evidence that an object or threat is present.

## Architecture

```mermaid
flowchart LR
    V[Webcam or local video] --> D[Scratch detector or labeled hybrid demo]
    D --> T[Temporal confirmation and cooldown]
    T --> S[(Local SQLite events, review history, sync outbox)]
    S --> L[Local dashboard]
    S --> W[Optional sync worker]
    W --> F[Supabase Edge Function]
    F --> P[(Supabase Postgres with RLS)]
    P --> C[Cloud dashboard]
```

Detection, review, and synchronization are separate steps. Event rows record model source and checkpoint so hybrid predictions cannot be mistaken for scratch-only output. The cloud side requires deployment to your own Supabase project; this repository contains source and instructions, not a hosted service.

## Classes and experiment

| ID | Class |
| ---: | --- |
| 0 | person |
| 1 | helmet |
| 2 | safety_vest |
| 3 | backpack |
| 4 | knife |
| 5 | pistol |

The experimental dataset has **7,680 image/label pairs**: **5,417 train (70.5%)**, **1,473 test (19.2%)**, and **790 validation (10.3%)**. The split uses provisional source groups with seed 42; it is not proven independent. The original candidate ledger covers 9,441 items. Details and class counts are in [the dataset report](documentation/stage3c_experimental_dataset_report.md).

The original model was constructed from [`configs/yolo11n.yaml`](configs/yolo11n.yaml), with `pretrained=False`, `resume=False`, and no `.pt` initialization. Its batch-16 run used 640-pixel images, seed 42, AMP off, and validation for checkpoint selection; it stopped after **12 completed epochs** of a planned 150. Model C continued from this scratch-trained lineage, with no externally pretrained initialization. The [final report](final_submission/model_c_final_test/evaluation_report.md) documents the 72 recorded epochs across the original run and subsequent continuations; those are separate schedules, not one uninterrupted optimizer run. See the [training report](documentation/stage4a_scratch_training_report.md), [epoch results](runs/scratch_yolo11n_stage3c_experimental_b16/results.csv), and [continuation guide](final_submission/README.md). The root `yolo11n.pt` is a pretrained COCO file for the optional hybrid demo and is excluded from Git.

## Setup

Use 64-bit Python 3.13, Git LFS, a webcam for live capture, and enough disk space for your own licensed dataset. The recorded training setup was Windows 11, an NVIDIA RTX 3050 Laptop GPU with 6 GB VRAM, PyTorch 2.9.1+cu128, and Ultralytics 8.3.233. Stage 5G inference also supports CPU. Training and the saved test exporter were originally written for CUDA; training on other hardware needs the device and batch settings adjusted and must create a new run directory.

From PowerShell in the cloned repository:

```powershell
git lfs install
git lfs pull
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# CUDA 12.8 example; choose the supported PyTorch wheel for your driver/platform.
.\.venv\Scripts\python.exe -m pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

For CPU inference, install a matching CPU PyTorch/torchvision pair from the [official PyTorch installer](https://pytorch.org/get-started/locally/) before `requirements.txt`. On Linux or macOS, use `python3 -m venv .venv` and `.venv/bin/python` in the commands below. The recorded resolved Windows CUDA environment is in `requirements-lock.txt`; it is a reference, not a cross-platform lockfile.

### Checkpoint

The **only distributed model** is [`models/distribution/best.pt`](models/distribution/best.pt) (**10,701,058 bytes**, SHA-256 `ef582bf60d27ba640ff9a914de2b7e01fa203fb403e66476048a135e95e58276`). It is a privacy-redacted copy of the exact 12-epoch scratch checkpoint: all 499 saved EMA model tensors were checked for equality with the local original. Only embedded local-path metadata changed. The original training artifact (**10,761,935 bytes**, SHA-256 `1bb3228630eb609b71cfb773ba67212c7641e0d477bdc4b79883ecd747c28a24`) remains on the training machine and is excluded from Git. After `git lfs pull`, install the public copy to the application path:

```powershell
.\.venv\Scripts\python.exe scripts\install_checkpoint.py
(Get-FileHash runs\scratch_yolo11n_stage3c_experimental_b16\weights\best.pt -Algorithm SHA256).Hash
```

The printed hash must match the public digest above (or the original digest on the training machine). If the distribution file is a small LFS pointer, run `git lfs pull`. The installer never replaces an existing valid local original. The webcam and video scripts check the selected checkpoint's scratch lineage and digest. Do not put pretrained `yolo11n.pt` at this path.

## Run the applications

Live webcam detection, with local SQLite event logging:

```powershell
.\.venv\Scripts\python.exe scripts\stage5g_live_webcam.py --camera-index 0 --width 1280 --height 720
```

To run the **final Model C** on the machine that holds its original checkpoint, pass it explicitly. The program verifies its SHA-256 against the official evaluation artifact:

```powershell
.\.venv\Scripts\python.exe scripts\stage5g_live_webcam.py --checkpoint runs\final_second_hour_continuation\weights\best.pt --camera-index 0 --confirmation-seconds 4
```

The **4-second confirmation** shown here is a configurable override, not the repository default. With no CLI override or saved device setting, the current code uses **8 seconds**. The local dashboard's Device settings can save 4 seconds for later detector runs; restart the detector after saving. A short duration may increase false event logs. `--cooldown-seconds` and `--miss-tolerance-seconds` are also configurable.

In another terminal, open the local history dashboard at `http://127.0.0.1:8765/`:

```powershell
.\.venv\Scripts\python.exe scripts\stage5h_history.py --port 8765
```

The database defaults to `runs/stage5h/events.sqlite3` and persists locally. The Stage 9 dashboard adds reviews, filtered event history, clear controls, and optional authenticated cloud sync; cloud setup is required before any upload occurs. Optional `--save-evidence` saves annotated event JPEGs; handle them as private recordings. Optional local console notices use `--notify-class backpack` (repeat per class). They do not send network alerts. See [Stage 5H details](docs/stage5h_logging.md) for the original logger.

The SQLite schema migrates in place through `scripts/stage5h_events.py` (`PRAGMA user_version=2`). The dashboard provides manual review, review history, filtered export, selected/all log clearing, and a local admin token for protected actions. Clearing creates tombstones so later synchronization can propagate deletion. The local dashboard binds to loopback. Events remain unverified detections until a reviewer marks them.

For offline video processing with Model C, use a local file you have permission to process and a new output name:

```powershell
.\.venv\Scripts\python.exe scripts\stage5a_detect_video.py PATH_TO_VIDEO.mp4 --checkpoint runs\final_second_hour_continuation\weights\best.pt --output-root runs\stage5a --name model_c_demo
```

The script writes an annotated MP4, per-frame detections, timing, counts, and provenance under ignored `runs/`.

To record annotated webcam video, add `--record runs\stage5g\my_demo.mp4` to the live command. Use a fresh filename; existing recordings are not overwritten. Press `Q` to quit; `+`/`-` adjusts confidence. The synthetic `--self-test` checks inference without opening a camera or writing events. Webcam, evidence, databases, and recordings are ignored by Git.

### Optional cloud synchronization

Apply the [Supabase migration](supabase/migrations/202611300001_stage9.sql), deploy the [device-sync Edge Function](supabase/functions/device-sync/index.ts), register a device credential privately, and build/deploy the [cloud dashboard](cloud_dashboard/index.html) using [`scripts/build_cloud_dashboard.py`](scripts/build_cloud_dashboard.py). The [setup guide](documentation/stage9_setup_guide.md) gives the exact commands, RLS roles, environment variables, and deployment checks. No cloud URL or private token is committed. Once configured, run the offline-to-cloud worker with:

```powershell
.\.venv\Scripts\python.exe scripts\stage9_sync.py --once
# Omit --once to keep retrying pending events in the background.
.\.venv\Scripts\python.exe scripts\stage9_sync.py
```

## Dataset and reproducibility

The image and label files are **not distributed**. The five contributing Stage 3C sources are listed below. These are provenance links, **not** download instructions or redistribution permission. The local detailed rights register is `data/interim/stage3b_review_v1/source_rights_register.csv`. Dataset-level claims do not settle rights to individual underlying photos.

| Source | Recorded publisher-level claim | Unresolved issue |
| --- | --- | --- |
| [Construction Site Safety v30](https://universe.roboflow.com/roboflow-universe-projects/construction-site-safety/dataset/30) | CC BY 4.0 | Individual photo rights |
| [Construction PPE v1](https://universe.roboflow.com/gaos-workspace/construction-ppe-qofi4/dataset/1) | CC BY 4.0 | Product and web photo rights |
| [Backpack v1](https://universe.roboflow.com/vrk2/backpack-y9y87) | CC BY 4.0 | Retail product photo rights |
| [Knifes v1](https://universe.roboflow.com/tuan-tran/knifes-lfu4v/dataset/1) | CC BY 4.0 claim in archive | Live page and individual photo rights |
| [Pistols v1](https://universe.roboflow.com/joseph-nelson/pistols/dataset/1) | Public-domain claim | Third-party imagery and watermarks |

[The acquisition report](documentation/stage2b_acquisition_report.md) additionally discusses a separate pilot using Ultralytics Construction-PPE and Open Images V7. Source claims vary, underlying image rights remain unresolved, and these data must not be assumed freely redistributable or available for download. Obtain access and permissions independently before preparing local data. The [dataset protocol](docs/dataset_protocol.md) explains review, attribution, leakage checks, and labeling.

To reproduce this *specific* Stage 3C experiment, prepare `data/experimental/stage3c_v1/` locally with `STATUS.txt`, `ledger.csv`, `split_stats.csv`, `images/{train,val,test}/`, and `labels/{train,val,test}/`. Images and YOLO TXT labels must pair by stem. The ledger must retain all 9,441 candidate records and the hashes/group assignments expected by `scripts/stage3c_preflight.py`; a different dataset is a **new experiment** and needs its own config, ledger, and validation protocol. `configs/stage3c_data.yaml` points to this relative directory. Dataset preparation helpers are in `scripts/stage2*` and `scripts/stage3*`; do not run acquisition or training until source terms and local paths are reviewed.

With the original local dataset and compatible CUDA setup, run the mechanical preflight:

```powershell
.\.venv\Scripts\python.exe scripts\stage3c_preflight.py
```

The historical training command was `scripts/stage3c_train_scratch.py --batch 16`; it refuses an existing run directory, including the distributed final run. To retrain, use a fresh checkout/run name and review the hardware assumptions in `configs/stage3c_train.yaml` and the launcher. The saved test prediction exporter and evaluator are `scripts/stage3b_predict_test.py --experimental-stage3c` and `scripts/stage3b_evaluate.py --experimental-stage3c`; both require the local dataset, and the evaluator refuses to overwrite existing output. Do not rerun the held-out test to tune the model.

## Academic evaluation: original versus Model C

Both reports use the same **1,473-image provisional held-out test split**, confidence 0.25, and same-class matching IoU 0.50. Model C was selected using validation before its one test pass. AP used the saved low-confidence predictions; [the full protocol and per-class table](final_submission/model_c_final_test/evaluation_report.md) explain the calculation. The later hybrid demo did not contribute to these metrics.

| Measure | Original 12 epochs | Final Model C |
| --- | ---: | ---: |
| TP / FP / FN | 1,019 / 700 / 1,055 | 1,245 / 516 / 829 |
| Precision | 0.5928 | 0.7070 |
| Recall | 0.4913 | 0.6003 |
| F1 | 0.5373 | 0.6493 |
| mAP@50 | 0.4427 | 0.5718 |
| mAP@50–95 | 0.2903 | 0.4009 |
| Mean matched-box IoU | 0.8275 | 0.8543 |
| Model-only latency / FPS | 9.156 ms / 109.21 | 13.410 ms / 74.57 |

The **12 requested evaluation measures** are TP, FP, FN, precision, recall, F1, per-class AP@50, per-class AP@75, mAP@50, mAP@50–95, mean matched-box IoU, and model-only latency/FPS. Model C's person recall is **0.0449** and knife recall **0.3154**; aggregate improvements do not establish reliable surveillance performance. Latencies were measured in separate runs and omit decode, preprocessing, NMS, drawing, and recording. Image-level accuracy and specificity were not calculated because this detection protocol has no verified true-negative definition.

The final [raw](final_submission/model_c_final_test/confusion_raw.csv) and [normalized](final_submission/model_c_final_test/confusion_normalized.csv) confusion matrices are supplied as CSV and images, alongside [precision–recall](final_submission/model_c_final_test/precision_recall.png), confidence curves, [training/validation lineage](final_submission/model_c_final_test/training_validation_curves.png), and the [original evaluation artifacts](reports/evaluation/stage3c_experimental_test/). The lineage chart marks separate training stages; it is not one uninterrupted run.

![Model C raw confusion matrix](final_submission/model_c_final_test/confusion_raw.png)

![Model C training and validation curves](final_submission/model_c_final_test/training_validation_curves.png)

Genuine prediction frames and webcam recordings exist locally, but source-image rights and participant privacy have not been cleared for publication. No application screenshot is included for that reason; synthetic self-test frames are not presented as detections.

## Tests and troubleshooting

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\stage5g_live_webcam.py --self-test
```

If the camera will not open, close other camera apps, check OS camera permissions, and try `--camera-index 1`. For slow inference, use `--width 640 --height 480` or the CPU fallback when CUDA is unavailable. For codec errors, omit `--record` or use a writable MP4 destination. If predictions look poor, check lighting and distance; adjusting confidence changes the display and does not establish accuracy. If a checkpoint hash mismatch appears, restore the exact LFS artifact and verify the digest above.

## Collaboration and licenses

Read [CONTRIBUTING.md](CONTRIBUTING.md) and [the teammate setup guide](docs/teammate-setup.md) before opening a pull request. Keep datasets, personal capture evidence, databases, and other weights out of Git. State whether a proposed result used provisional or reviewed labels. [The publishing checklist](docs/github-publishing-checklist.md) records the review gates.

**License recommendation:** review Ultralytics' AGPL-3.0 obligations for the derived architecture YAML and runtime before choosing a repository code license; an AGPL-3.0-compatible choice is prudent. No project `LICENSE` is asserted yet, and no code license would grant rights to third-party datasets, photos, or videos. See [license notes](docs/license-recommendation.md).
