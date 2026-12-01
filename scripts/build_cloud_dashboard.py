"""Package the static cloud dashboard with public Supabase connection details."""
from pathlib import Path
import json
import os
import shutil

root = Path(__file__).resolve().parents[1]
url = os.environ.get("SUPABASE_URL", "")
key = os.environ.get("SUPABASE_PUBLISHABLE_KEY", "")
if not url.startswith("https://") or not key:
    raise SystemExit("Set SUPABASE_URL (HTTPS) and SUPABASE_PUBLISHABLE_KEY")
out = root / "dist"
out.mkdir(exist_ok=True)
for name in ("index.html", "cloud.js"):
    shutil.copyfile(root / "cloud_dashboard" / name, out / name)
shutil.copyfile(root / "dashboard/dashboard.css", out / "dashboard.css")
(out / "config.js").write_text(
    "window.EDGEAI_CLOUD_CONFIG = " + json.dumps({"url": url, "publishableKey": key}) + ";\n",
    encoding="utf-8")
print(f"Built {out}; publishable key only, no service credential")
