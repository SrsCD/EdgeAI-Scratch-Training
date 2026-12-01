"""Render compact visual triage sheets for the fixed Stage 7B.4 batch."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/experimental/stage7b4_real_scene_v1"


def main() -> None:
    by_source = defaultdict(list)
    for item in json.loads((BASE / "queue.json").read_text(encoding="utf-8"))["items"]:
        by_source[item["source"]].append(item)
    out_dir = BASE / "triage_sheets"
    out_dir.mkdir(exist_ok=True)
    for source, items in by_source.items():
        for page in range(0, len(items), 100):
            chunk = items[page:page+100]
            sheet = Image.new("RGB", (1500, 1200), "#ffffff")
            draw = ImageDraw.Draw(sheet)
            for index, item in enumerate(chunk):
                x = (index % 10) * 150
                y = (index // 10) * 120
                with Image.open(BASE / item["asset_path"]) as image:
                    thumb = ImageOps.contain(image.convert("RGB"), (146, 94))
                    sheet.paste(thumb, (x+(150-thumb.width)//2, y+(94-thumb.height)//2))
                draw.text((x+3, y+96), item["id"], fill="#111111")
            path = out_dir / f"{source}_{page//100+1:02d}.jpg"
            sheet.save(path, quality=85)
            print(path)


if __name__ == "__main__":
    main()
