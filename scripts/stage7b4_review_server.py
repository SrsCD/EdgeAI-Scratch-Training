"""Launch the persistent Stage 7B.4 batch review on localhost only."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["STAGE3_REVIEW_BASE"] = str(ROOT / "data/experimental/stage7b4_real_scene_v1")

import stage3b_review_server  # noqa: E402

if __name__ == "__main__":
    stage3b_review_server.main()
