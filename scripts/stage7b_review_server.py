"""Serve the 12 highest-priority Stage 7B train images on localhost.

This has a separate review store. Imported Stage 5C Hold records and history are
copied into the new version; the original review files are never edited.
"""
import os
from pathlib import Path
import runpy

os.environ["STAGE3_REVIEW_BASE"] = str(Path(__file__).resolve().parents[1] /
                                        "data/experimental/stage7b_v1/review_queue")
runpy.run_path(str(Path(__file__).with_name("stage3b_review_server.py")), run_name="__main__")
