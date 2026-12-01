# EdgeAI Surveillance — final local submission

**Final selected checkpoint:** `runs/final_second_hour_continuation/weights/best.pt` (Model C; SHA-256 `e3e0709714e20a6849eeb3d08c80e87b6f2877f7bf855d0c0385bf98bbeb38d6`). The original 12-epoch checkpoint and later A/B/D checkpoints remain preserved. This YOLO11n has the fixed six classes `person, helmet, safety_vest, backpack, knife, pistol` and descends only from random initialization. No externally pretrained weights initialized it.

**Status:** Model C's one-time held-out test evaluation is complete, but the labels are provisional and this is **not** a validated surveillance or weapon-alert system. Model C trained on the original provisional Stage 3C split, not the 580 unapproved Stage 7B.4 candidates. The clean-data Stage 7C readiness gate has **not** passed. Person recall and realistic CCTV detection remain serious failures. Read the local checkpoint decision at `runs/final_third_hour_continuation/FINAL_COMPARISON.md`, the [new Model C test evaluation](model_c_final_test/evaluation_report.md), and [known limitations](known_limitations.md) before presenting results.

## What is in this folder

- [model_c_final_test](model_c_final_test/evaluation_report.md): copies of Model C's new held-out test report, class table, matrices, curves, and comparison with the original Stage 4B test. The complete raw results are under `reports/evaluation/model_c_final_test/`.
- [checkpoint_comparison.md](checkpoint_comparison.md): historical A-continuation development comparison and its earlier selection rationale. The current selection is C, documented above.
- [development_validation_comparison](development_validation_comparison/comparison.json): paired class metrics, per-image CSVs and sample hashes. These are **provisional validation** results, not a new held-out test.
- [experimental_continuation](experimental_continuation/results.png): historical 37-epoch A-continuation curves, CSV, provisional confusion matrices, PR curve, arguments and provenance. The checkpoint itself remains local under `runs/`.
- [original_metrics.md](original_metrics.md) and [original_test_evaluation](original_test_evaluation/evaluation_report.md): the 12 existing measures, original 12-epoch training curves, original raw/normalized confusion matrices, class table and PR curve. These were copied without changing the original reports.
- [presentation/talk_track.md](presentation/talk_track.md) and [presentation figures](presentation): concise presentation sequence and ready-to-show aggregate confusion matrices.
- [known_limitations.md](known_limitations.md) and [GITHUB_UPDATE.md](GITHUB_UPDATE.md): honest failure cases and branch update instructions.

Annotated video outputs, per-frame CSVs, representative review frames, and SQLite verification databases are in `runs/final_submission/`. They may contain private or third-party imagery and are intentionally ignored by Git. `runs/final_submission/video_comparison/continuation_cctv/annotated.mp4` and `continuation_robbery/annotated.mp4` show the historical A continuation; they are not Model C test evidence. The original post-training comparison videos are `original_cctv_post/annotated.mp4` and `original_robbery_post/annotated.mp4`.

## Exact demo commands (PowerShell, from repository root)

Use the existing `.venv` environment. Verify the selected local checkpoint first:

```powershell
(Get-FileHash runs\final_second_hour_continuation\weights\best.pt -Algorithm SHA256).Hash
# Expected: E3E0709714E20A6849EEB3D08C80E87B6F2877F7BF855D0C0385BF98BBEB38D6
```

Start live webcam detection with class boxes and confidence scores. Press `Q` to stop; `+` and `-` change the display threshold:

```powershell
.\.venv\Scripts\python.exe scripts\stage5g_live_webcam.py --checkpoint runs\final_second_hour_continuation\weights\best.pt --camera-index 0 --width 1280 --height 720
```

For optional annotated live MP4 recording, add a **fresh** path:

```powershell
.\.venv\Scripts\python.exe scripts\stage5g_live_webcam.py --checkpoint runs\final_second_hour_continuation\weights\best.pt --camera-index 0 --width 1280 --height 720 --record runs\stage5g\final_live_demo.mp4
```

The webcam script logs detections to `runs/stage5h/events.sqlite3` by default. In a second terminal, start the local SQLite history dashboard and open the address it prints:

```powershell
.\.venv\Scripts\python.exe scripts\stage5h_history.py --database runs\stage5h\events.sqlite3 --port 8765
Start-Process 'http://127.0.0.1:8765/'
```

To show the historical A-continuation **video** event in the dashboard without a webcam, use `--database runs\final_submission\selected_integration_events.sqlite3` in the dashboard command. That row is explicitly a video integration check, not a webcam event or Model C test result.

Run frame-by-frame inference on any local MP4, AVI, MOV or GIF. Use a new `--name` for each run because output directories are never overwritten:

```powershell
.\.venv\Scripts\python.exe scripts\stage5a_detect_video.py data\demo_videos\cctv_test.gif --checkpoint runs\final_second_hour_continuation\weights\best.pt --output-root runs\final_submission\user_demo --name cctv_selected
.\.venv\Scripts\python.exe scripts\stage5a_detect_video.py data\demo_videos\robbery_demo.mp4 --checkpoint runs\final_second_hour_continuation\weights\best.pt --output-root runs\final_submission\user_demo --name robbery_selected
```

Each output directory contains `annotated.mp4`, per-frame detections, inference timings, class counts and run metadata. The earlier video evaluations and the C/D five-frame spot check found **zero detections in the selected CCTV frame despite visible people and a knife**. Do not narrate that clip as a success. The revolver clip is a close-up, not a realistic surveillance incident.

## Installation and verification limits

The selected Model C checkpoint is a local artifact and is not committed or packaged for public GitHub distribution. It contains embedded workstation paths, and source-image redistribution clearance has not been documented. Keep it at the path above on this machine, or transfer it privately to another machine and verify its SHA-256 before using `--checkpoint` there. The original 12-epoch checkpoint remains available through Git LFS as `models/distribution/best.pt`; `git lfs pull` followed by `scripts/install_checkpoint.py` restores that original model without replacing a valid local original.

Physical webcam index 0 could not be opened in the earlier integration environment. The historical A continuation passed synthetic startup/inference/MP4 recording, and its video detection was saved to SQLite and displayed by the HTTP history dashboard. Model C's held-out test did not exercise the webcam or SQLite path. On your machine, run the live command above to verify camera capture, onscreen boxes, live event rows and optional recording. If camera 0 is unavailable, close other camera apps, check Windows Camera permissions, and try `--camera-index 1`.

The original branch is `improvement/stage7-accuracy`; `main` and Model A were not changed. Follow [GITHUB_UPDATE.md](GITHUB_UPDATE.md) to review and publish only the intended code and aggregate artifacts. Do not commit raw data, local video, database files, or the continuation weights without separate rights and privacy review.
