# Stage 8 hybrid surveillance demo

This is a **demonstration**, not the official academic detector or a verified security alert system. It loads the fixed scratch-trained Model C at `runs/final_second_hour_continuation/weights/best.pt` and the separate COCO-pretrained `yolo11n.pt`. One decoded BGR frame is sent to both models. Model C's pinned SHA-256 is checked before inference; no training, dataset edit, or test evaluation is performed.

| Project ID | Display class | Detection source |
| --- | --- | --- |
| 0 | person | COCO class 0 |
| 1 | helmet | Model C class 1 |
| 2 | safety_vest | Model C class 2 |
| 3 | backpack | COCO class 24 |
| 4 | knife | Model C class 4 by default; COCO class 43 with `--knife-source coco` |
| 5 | pistol | Model C class 5 |

Only one model contributes a given project class in a run. Boxes stay in original-frame coordinates, are clipped to the source frame, and get only the status-band offset when drawn. The title visibly reads **HYBRID — PRETRAINED + SCRATCH** even on the narrow CCTV GIF. The overlay shows a rolling end-to-end FPS; the final console summary reports processed frames divided by elapsed processing time, including frame reads, both inferences, annotation, SQLite writes if enabled, and recording if enabled. Model loading and opening the source are outside that timing. Video is processed as fast as possible rather than paced to its nominal playback rate.

## PowerShell commands

Run from the repository root. Each `--record` target must be a new MP4 path; the script refuses to overwrite an existing recording.

```powershell
.\.venv\Scripts\python.exe scripts\stage8_hybrid_demo.py --camera-index 0 --record runs\stage8\my_hybrid_webcam.mp4
.\.venv\Scripts\python.exe scripts\stage8_hybrid_demo.py --input data\demo_videos\robbery_demo.mp4 --record runs\stage8\my_robbery_hybrid.mp4
.\.venv\Scripts\python.exe scripts\stage8_hybrid_demo.py --input data\demo_videos\cctv_test.gif --record runs\stage8\my_cctv_hybrid.mp4
```

Use `--no-display` for unattended video processing. `--device cpu` forces CPU; `--device auto` uses CUDA when present. `--confidence 0.25` is the default. To compare the COCO knife route on a development video, add `--knife-source coco`; the console also reports candidate knife box counts from both models at the selected threshold. Candidate counts are not accuracy scores.

The scratch-only webcam remains a separate mode, using the **same official Model C weights**:

```powershell
.\.venv\Scripts\python.exe scripts\stage5g_live_webcam.py --checkpoint runs\final_second_hour_continuation\weights\best.pt --camera-index 0
```

This Stage 8 account records the original behavior. Stage 9 now tracks boxes and requires eight source seconds before logging; the persisted cooldown defaults to 20 seconds. See [the Stage 9 platform demo](../platform_demo/README.md) for current commands and cloud setup. `--no-log` still skips database writes. Review the same database through the local dashboard:

```powershell
.\.venv\Scripts\python.exe scripts\stage5h_history.py --port 8765
```

Open `http://127.0.0.1:8765/` locally. If you pass a custom `--database` to the demo, pass it to the dashboard too. The `checkpoint_id` on new hybrid rows identifies both model hashes and the chosen knife source; old scratch-only rows remain separate.

## Observed development-video results

Measured on this laptop's NVIDIA GeForce RTX 3050 6GB GPU with Ultralytics 8.3.233, `imgsz=640`, confidence 0.25, and annotated MP4 recording. These are processing FPS measurements, not source playback FPS. Counts below are **boxes across frames**, not distinct objects.

| Development input | Frames | End-to-end FPS | Selected mapped boxes | Knife candidates (COCO / Model C) |
| --- | ---: | ---: | --- | --- |
| `cctv_test.gif` | 22 | 14.62 | 62 person | 0 / 0 |
| `robbery_demo.mp4` | 366 | 6.21 | 409 person, 416 pistol | 0 / 0 |
| `new_robbery.gif` | 9 | 7.84 | 26 person, 3 pistol | 0 / 0 |

The initial three-frame MP4 startup/recording check measured 2.09 FPS, reflecting model warmup and too few frames for sustained throughput. At confidence **0.05**, the 22-frame CCTV clip gave COCO zero knife candidates and Model C one candidate at frame 10, confidence 0.085, near the left person's hand. Visual inspection suggests that box is plausible, but it is weak and does not survive the normal threshold. We therefore keep **Model C knife** as the configurable default on this limited development evidence. The available clips do not establish reliable knife accuracy for either model; no held-out test images were used for this choice.

### Observed misdetections and limitations

- On CCTV frame 11, COCO boxes the three visible people well, improving the historical scratch-only miss, but neither model detects the visible knife at confidence 0.25. At confidence 0.05, Model C also adds false pistol boxes over people (frame 11 shows one at 0.07).
- The robbery MP4 is a close-up of a revolver and hand, not a surveillance scene. Model C draws broad pistol boxes (frame 210: 0.64) and COCO draws a large false person box over the hand/gun (frame 210: 0.67). The 409 person boxes are therefore not 409 true person detections.
- In `new_robbery.gif` frames 5–7, Model C draws a large false pistol box over a standing knife carrier and background (frame 6: 0.38). Its 3 pistol boxes are not evidence of pistols in that scene.
- At the time of this Stage 8 run, the dashboard logged immediate unverified detections without tracking or cloud sync. Stage 9 adds sustained confirmation and optional sync; human review remains separate. Its class-level cooldown can still collapse multiple same-class objects into one event, and false detections can still survive confirmation. Confidence is a model score, not a calibrated probability.
- The exact FPS depends on GPU, capture resolution, camera backend, codec, display, and logging. The physical laptop webcam was previously verified with COCO person detection; **this Stage 8 run tested local files, not a newly opened physical webcam**. Run the webcam command above locally for the live demonstration.

## Verification and academic separation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_stage8_hybrid.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_stage5h.py -v
.\.venv\Scripts\python.exe scripts\stage5g_live_webcam.py --checkpoint runs\final_second_hour_continuation\weights\best.pt --self-test
```

The Stage 8 tests cover project class remapping, original-frame box clipping, one event per class with persisted cooldown, and MP4 frame decoding. A three-frame CCTV run also wrote a `person` event to a separate Stage 8 SQLite database; the existing dashboard reader returned the row with its hybrid checkpoint identifier. The scratch-only Model C synthetic self-test passed. Hybrid artifacts are under ignored `runs/stage8/` and never enter `final_submission/model_c_final_test/`.

**Every official confusion matrix, precision, recall, F1, mAP, 12-parameter report, and training curve remains exclusively from Model C's already completed 1,473-image held-out evaluation.** Hybrid and COCO predictions above are development-video demonstration observations only. No official academic result was recalculated or changed.
