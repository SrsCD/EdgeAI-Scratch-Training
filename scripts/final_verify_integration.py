"""Check the existing SQLite/history path with a genuine video model output."""
from __future__ import annotations

import csv
import argparse
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
from urllib.request import urlopen

from stage5h_events import EventStore, read_events
from stage5h_history import html_page, make_handler

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "runs/final_submission/video_comparison/original_robbery_post"
DEFAULT_DATABASE = ROOT / "runs/final_submission/integration_events.sqlite3"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video-run", type=Path, default=DEFAULT_RUN)
    p.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    args = p.parse_args()
    detections = args.video_run / "detections.csv"
    database = args.database.resolve()
    metadata = json.loads((args.video_run / "run_metadata.json").read_text(encoding="utf-8"))
    checkpoint_id = f"{Path(metadata['checkpoint_path']).parent.parent.name}/best.pt:{metadata['checkpoint_sha256'][:16]}"
    if not database.exists():
        with detections.open(newline="", encoding="utf-8-sig") as stream:
            detection = next(row for row in csv.DictReader(stream) if row["class_name"] == "pistol")
        xyxy = tuple(round(float(detection[key])) for key in ("x1", "y1", "x2", "y2"))
        with EventStore(database, checkpoint_id=checkpoint_id) as events:
            events.add(class_id=int(detection["class_id"]),
                       confidence=float(detection["confidence"]), xyxy=xyxy,
                       source_id="video:robbery_demo.mp4:integration_check", cooldown=0)
    rows = read_events(database)
    page = html_page(rows, rows, "", "", "")
    if len(rows) != 1 or rows[0]["checkpoint_id"] != checkpoint_id or "pistol" not in page or "Total events: 1" not in page:
        raise SystemExit("SQLite/history integration check failed")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(database))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/", timeout=5) as response:
            served = response.read().decode("utf-8")
        if "pistol" not in served or "Total events: 1" not in served:
            raise SystemExit("Dashboard HTTP page did not display saved detection")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    print(f"Saved real-model unverified detection {rows[0]['event_id']}; dashboard HTTP displayed 1 row: {database}")


if __name__ == "__main__":
    main()
