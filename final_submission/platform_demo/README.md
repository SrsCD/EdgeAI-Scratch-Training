# Edge Surveillance Monitor — Stage 9

The platform combines immediate hybrid model overlays with eight-second sustained detection logging, a local SQLite dashboard, and a Supabase cloud synchronization path. The COCO pretrained source and scratch Model C source remain explicit in event metadata. Automatic confirmation is not human verification.

The duration is configurable: use `--confirmation-seconds 4` or save `4` in the local dashboard's Device settings and restart the detector. The code fallback remains 8 seconds when no override or saved value exists.

## Run

```powershell
.\.venv\Scripts\python.exe scripts\stage5h_history.py --port 8765
.\.venv\Scripts\python.exe scripts\stage8_hybrid_demo.py --camera-index 0 --confirmation-seconds 8 --cooldown-seconds 20
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_stage9_platform.py' -v
```

The dashboard is `http://127.0.0.1:8765/`. Run the first two commands in separate terminals. Recorded video: `--input PATH --no-display`. Scratch webcam: `scripts\stage5g_live_webcam.py` with the same confirmation and cooldown options. Cloud setup requires a Supabase project and HTTPS static host; see [setup guide](../../documentation/stage9_setup_guide.md). There is no deployed cloud URL in this checkout.

Demo flow: wait eight source seconds for a stable object; inspect the local event; mark a manual review; use Sync now after configuring a real device endpoint; review it in the cloud; clear a selected event and verify tombstone propagation. Disconnect networking between steps to show that local logging and review continue.

Architecture and limits: [Stage 9 architecture](../../documentation/stage9_offline_cloud_architecture.md).
