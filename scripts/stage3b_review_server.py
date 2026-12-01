"""Local-only six-class image/box review server. No model or network dependency."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import csv
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from threading import Lock
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("STAGE3_REVIEW_BASE",str(ROOT / "data/interim/stage3b_review_v1")))
QUEUE_DOC = json.loads((BASE / "queue.json").read_text(encoding="utf-8"))
QUEUE = QUEUE_DOC["items"]
TITLE = str(QUEUE_DOC.get("title", "Stage 3B · six-class review"))
BY_ID = {r["id"]:r for r in QUEUE}
REVIEWS = BASE / "reviews"
REVIEWS.mkdir(exist_ok=True)
UI = Path(__file__).with_name("stage3b_review_ui.html")
LOCK = Lock()
CLASSES = ("person","helmet","safety_vest","backpack","knife","pistol")
RIGHTS_REGISTER = ROOT / "data/interim/stage3b_review_v1/source_rights_register.csv"
with RIGHTS_REGISTER.open(newline="", encoding="utf-8-sig") as stream:
    RIGHTS_BY_SOURCE = {row["source"]: row for row in csv.DictReader(stream)}
RIGHTS_BY_SOURCE["ultralytics_construction_ppe"] = {
    "source_url": "https://docs.ultralytics.com/datasets/detect/construction-ppe",
    "archive_claim": "Publisher states CC BY 4.0 for images and annotations",
    "scope_supported_by_evidence": "Publisher-level training-use claim; individual real/generated provenance unresolved",
    "underlying_image_rights": "Individual image origin unresolved",
    "review_state": "Source claim recorded; exact-image review required",
}


def provenance(item):
    rights = RIGHTS_BY_SOURCE.get(item["source"], {})
    original_id = item.get("source_image_id") or Path(item.get("image_path_in_zip", "")).stem.split(".rf.")[0]
    return {
        "dataset_source": item["source"], "original_image_identifier": original_id,
        "source_group_hint": item.get("source_group_hint", ""),
        "image_sha256": item["image_sha256"],
        "source_url": rights.get("source_url") or item.get("source_url", ""),
        "license_claim": rights.get("archive_claim", "Unresolved"),
        "training_use_evidence": rights.get("scope_supported_by_evidence", "Unresolved"),
        "underlying_image_rights": rights.get("underlying_image_rights", "Unresolved"),
        "redistribution_permission": "Unresolved for underlying images",
        "license_terms_url": rights.get("license_terms_url", ""),
        "review_state": rights.get("review_state", "Unresolved"),
    }


def review_of(image_id):
    p=REVIEWS/f"{image_id}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def valid_boxes(boxes):
    if not isinstance(boxes,list) or len(boxes)>500:
        raise ValueError("boxes must be a list of at most 500")
    cleaned=[]
    for b in boxes:
        cid=b.get("class_id")
        if type(cid) is not int or cid not in range(6):
            raise ValueError("box class_id must be 0..5")
        vals=[float(b[k]) for k in ("cx","cy","w","h")]
        x,y,w,h=vals
        if not all(map(math.isfinite,vals)) or not (
            -1e-9<=x-w/2<x+w/2<=1+1e-9 and -1e-9<=y-h/2<y+h/2<=1+1e-9):
            raise ValueError("box coordinates must be finite normalized xywh inside image")
        cleaned.append({"class_id":cid,"cx":x,"cy":y,"w":w,"h":h})
    return cleaned


class Handler(BaseHTTPRequestHandler):
    def send(self,code,body,content_type="application/json"):
        data=body if isinstance(body,bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type",content_type)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u=urlparse(self.path)
        if u.path=="/":
            html=UI.read_text(encoding="utf-8")
            html=html.replace("Stage 3B · six-class review",TITLE)
            if TITLE.startswith("Stage 7B"):
                html=html.replace("Pilot queue", "Priority queue")
            self.send(200,html,"text/html; charset=utf-8")
        elif u.path=="/api/queue":
            saved={p.stem:json.loads(p.read_text(encoding="utf-8")) for p in REVIEWS.glob("*.json")}
            out=[]
            for r in QUEUE:
                review=saved.get(r["id"])
                out.append({"id":r["id"],"source":r["source"],"group":r.get("source_group_hint",""),
                            "status":review["decision"] if review else "Pending",
                            "box_count":len(review["boxes"] if review else r["provisional_boxes"])})
            self.send(200,json.dumps(out).encode("utf-8"))
        elif u.path=="/api/item":
            image_id=parse_qs(u.query).get("id",[""])[0]
            if image_id not in BY_ID:
                self.send(404,b'{"error":"unknown image id"}')
                return
            suggestion_path = BASE / "person_suggestions_UNVERIFIED.json"
            suggestions = (json.loads(suggestion_path.read_text(encoding="utf-8")).get("items", {}).get(image_id, [])
                           if suggestion_path.exists() else [])
            self.send(200,json.dumps({"item":BY_ID[image_id],"review":review_of(image_id),
                                      "provenance":provenance(BY_ID[image_id]),
                                      "suggestions":suggestions}).encode("utf-8"))
        elif u.path.startswith("/image/"):
            image_id=u.path.rsplit("/",1)[-1]
            if image_id not in BY_ID:
                self.send(404,b'{"error":"unknown image id"}')
                return
            p=BASE/BY_ID[image_id]["asset_path"]
            self.send(200,p.read_bytes(),"image/jpeg")
        else:
            self.send(404,b'{"error":"unknown route"}')

    def do_POST(self):
        if urlparse(self.path).path!="/api/save":
            self.send(404,b'{"error":"unknown route"}')
            return
        try:
            length=int(self.headers.get("Content-Length","0"))
            if length<=0 or length>1_000_000:
                raise ValueError("invalid request length")
            data=json.loads(self.rfile.read(length))
            image_id=data.get("id")
            if image_id not in BY_ID:
                raise ValueError("unknown image id")
            decision=data.get("decision")
            if decision not in {"Approve","Correct","Reject","Hold"}:
                raise ValueError("decision must be Approve, Correct, Reject or Hold")
            reviewer=str(data.get("reviewer","")).strip()
            if not reviewer:
                raise ValueError("reviewer name is required")
            boxes=valid_boxes(data.get("boxes"))
            notes=str(data.get("notes","")).strip()
            rights_evidence=str(data.get("rights_evidence","")).strip()
            group_id=str(data.get("final_group_id","")).strip()
            redistribution_evidence=str(data.get("redistribution_evidence","")).strip()
            if len(notes)>4000 or len(rights_evidence)>4000 or len(group_id)>200 or len(redistribution_evidence)>4000:
                raise ValueError("text field too long")
            gates={k:data.get(k) is True for k in (
                "taxonomy_checked","six_class_checked","rights_verified","group_resolved","verified_negative")}
            real_scene_checked=data.get("real_scene_checked") is True
            redistribution_verified=data.get("redistribution_verified") is True
            if decision=="Approve":
                if len({(b["class_id"],b["cx"],b["cy"],b["w"],b["h"]) for b in boxes})!=len(boxes):
                    raise ValueError("Approve requires removing identical duplicate boxes")
                if not all(gates[k] for k in ("taxonomy_checked","six_class_checked")):
                    raise ValueError("Approve requires taxonomy and complete six-class checks")
                if gates["rights_verified"] and not any(char.isalnum() for char in rights_evidence):
                    raise ValueError("Rights verified requires specific rights evidence")
                if gates["group_resolved"] and not any(char.isalnum() for char in group_id):
                    raise ValueError("Group resolved requires a final source-group ID")
                if not boxes and not gates["verified_negative"]:
                    raise ValueError("Empty labels require verified-negative confirmation")
                if boxes and gates["verified_negative"]:
                    raise ValueError("Verified-negative cannot be checked when boxes remain")
                if TITLE.startswith("Stage 7B.4") and not real_scene_checked:
                    raise ValueError("Stage 7B.4 approval requires real-scene visual check")
                if redistribution_verified and not any(char.isalnum() for char in redistribution_evidence):
                    raise ValueError("Redistribution verified requires specific evidence")
            if decision=="Reject" and not notes:
                raise ValueError("Reject requires a reason in notes")
            record={"id":image_id,"source":BY_ID[image_id]["source"],"image_sha256":BY_ID[image_id]["image_sha256"],
                    "decision":decision,"reviewer":reviewer,"reviewed_at_utc":datetime.now(timezone.utc).isoformat(),
                    "boxes":boxes,"notes":notes,"rights_evidence":rights_evidence,"final_group_id":group_id,
                    "real_scene_checked":real_scene_checked,"redistribution_verified":redistribution_verified,
                    "redistribution_evidence":redistribution_evidence,**gates}
            with LOCK:
                target=REVIEWS/f"{image_id}.json"
                tmp=REVIEWS/f"{image_id}.tmp"
                tmp.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
                with (REVIEWS/"history.jsonl").open("a",encoding="utf-8") as f:
                    f.write(json.dumps(record,ensure_ascii=False)+"\n")
                    f.flush()
                    os.fsync(f.fileno())
                tmp.replace(target)
            self.send(200,json.dumps({"ok":True,"id":image_id,"decision":decision}).encode("utf-8"))
        except (ValueError,KeyError,TypeError,json.JSONDecodeError) as e:
            self.send(400,json.dumps({"error":str(e)}).encode("utf-8"))


def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--port",type=int,default=8765)
    args=p.parse_args()
    server=ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    print(f"Offline review: http://127.0.0.1:{args.port}/ (Ctrl+C to stop)",flush=True)
    server.serve_forever()


if __name__=="__main__":main()
