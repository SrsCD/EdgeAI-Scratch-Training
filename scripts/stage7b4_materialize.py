"""Freeze reviewed Stage 7B.4 decisions into a separate vetted release."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/experimental/stage7b4_real_scene_v1"
PARENT = ROOT / "data/experimental"
CLASSES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, data: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def substantive(value: object, minimum: int = 1) -> bool:
    return sum(ch.isalnum() for ch in str(value or "")) >= minimum


def validate_boxes(boxes: object) -> list[dict]:
    if not isinstance(boxes, list) or len(boxes) > 500:
        raise ValueError("Expected at most 500 boxes")
    clean = []
    for b in boxes:
        if type(b.get("class_id")) is not int or b["class_id"] not in range(6):
            raise ValueError("Invalid class ID")
        vals = [float(b[k]) for k in ("cx", "cy", "w", "h")]
        cx, cy, w, h = vals
        if not all(map(math.isfinite, vals)) or not (0 <= cx-w/2 < cx+w/2 <= 1 and 0 <= cy-h/2 < cy+h/2 <= 1):
            raise ValueError("Invalid normalized geometry")
        clean.append({"class_id": b["class_id"], "cx": cx, "cy": cy, "w": w, "h": h})
    if len({(b["class_id"], b["cx"], b["cy"], b["w"], b["h"]) for b in clean}) != len(clean):
        raise ValueError("Exact duplicate boxes")
    return clean


def eligibility(record: dict, boxes: list[dict]) -> tuple[bool, str]:
    if record.get("decision") != "Approve":
        return False, "No explicit annotation approval"
    if not all(record.get(k) is True for k in ("taxonomy_checked", "six_class_checked", "real_scene_checked")):
        return False, "Taxonomy, six-class or real-scene check missing"
    if boxes and record.get("verified_negative") is True:
        return False, "Positive boxes conflict with negative flag"
    if not boxes and record.get("verified_negative") is not True:
        return False, "Empty label lacks verified-negative check"
    if record.get("rights_verified") is not True or not substantive(record.get("rights_evidence"), 20):
        return False, "Image-applicable rights evidence unresolved"
    if record.get("group_resolved") is not True or not substantive(record.get("final_group_id"), 5):
        return False, "Final source group unresolved"
    return True, "All recorded eligibility gates passed; reviewer assertions remain auditable"


def label_text(boxes: list[dict]) -> str:
    return "".join(f"{b['class_id']} {b['cx']:.10f} {b['cy']:.10f} {b['w']:.10f} {b['h']:.10f}\n" for b in boxes)


def split_for(group: str) -> str:
    x = int(hashlib.sha256(("stage7b4-v1:" + group).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if x < .7 else "val" if x < .85 else "test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="stage7b4_vetted_v1")
    args = parser.parse_args()
    if not re.fullmatch(r"stage7b4_vetted_v[1-9][0-9]*", args.version):
        raise SystemExit("Version must be stage7b4_vetted_vN")
    out = PARENT / args.version
    if out.exists():
        raise SystemExit(f"Refusing to overwrite {out}")
    queue_path = BASE / "queue.json"
    queue = json.loads(queue_path.read_text(encoding="utf-8"))["items"]
    manifest = rows(BASE / "candidate_manifest.csv")
    if len(queue) != 580 or len(manifest) != 580 or {x["id"] for x in queue} != {x["id"] for x in manifest}:
        raise SystemExit("Candidate manifest/queue mismatch")
    history_path = BASE / "reviews/history.jsonl"
    history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    latest = {r["id"]: r for r in history}
    by_id = {r["id"]: r for r in queue}
    audit, accepted = [], []
    for entry in manifest:
        item_id = entry["id"]
        item = by_id[item_id]
        image = BASE / item["asset_path"]
        candidate_label = BASE / "labels_candidate" / f"{item_id}.txt"
        if sha(image) != entry["image_sha256"] or sha(candidate_label) != entry["candidate_label_sha256"]:
            raise SystemExit(f"Candidate image/label hash mismatch: {item_id}")
        validate_boxes(item["provisional_boxes"])
        record_path = BASE / "reviews" / f"{item_id}.json"
        record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else None
        if record and (latest.get(item_id) != record or record.get("image_sha256") != item["image_sha256"] or record.get("source") != item["source"]):
            raise SystemExit(f"Review/history/image mismatch: {item_id}")
        boxes = validate_boxes(record["boxes"]) if record else item["provisional_boxes"]
        eligible, reason = eligibility(record or {}, boxes)
        decision = record.get("decision", "Pending") if record else "Pending"
        status = ("ACCEPTED" if eligible else "REJECTED" if decision == "Reject" else
                  "APPROVED_BUT_QUARANTINED" if decision == "Approve" else "QUARANTINED")
        final_group = str(record.get("final_group_id", "")) if record else ""
        split = split_for(final_group) if eligible else ""
        redistribution = bool(record and record.get("redistribution_verified") is True and substantive(record.get("redistribution_evidence"), 20))
        audit.append({**entry, "decision": decision, "status": status, "reason": reason,
            "training_eligible": "Yes" if eligible else "No",
            "redistribution_eligible": "Yes" if redistribution else "No",
            "exclusion_reason": "" if eligible else reason,
            "reviewer": record.get("reviewer", "") if record else "",
            "reviewed_at_utc": record.get("reviewed_at_utc", "") if record else "",
            "review_sha256": sha(record_path) if record else "", "final_group_id": final_group,
            "verified_negative": bool(record and record.get("verified_negative") is True),
            "rights_evidence": record.get("rights_evidence", "") if record else "",
            "redistribution_eligible_recorded": redistribution,
            "redistribution_evidence": record.get("redistribution_evidence", "") if record else "",
            "assigned_split": split, "final_box_count": len(boxes) if eligible else 0})
        if eligible:
            accepted.append((item, record, boxes, split))
    out.mkdir(parents=True)
    write_rows(out / "decision_manifest.csv", audit, list(audit[0]))
    (out / "review_history.jsonl").write_bytes(history_path.read_bytes())
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
    positive_images = {split: Counter() for split in ("train", "val", "test")}
    positive_boxes = {split: Counter() for split in ("train", "val", "test")}
    groups = defaultdict(set)
    hashes = defaultdict(set)
    for item, record, boxes, split in accepted:
        item_id = item["id"]
        shutil.copyfile(BASE / item["asset_path"], out / "images" / split / f"{item_id}.jpg")
        (out / "labels" / split / f"{item_id}.txt").write_text(label_text(boxes), encoding="utf-8")
        groups[record["final_group_id"]].add(split)
        hashes[item["image_sha256"]].add(split)
        classes = Counter(b["class_id"] for b in boxes)
        for cid, n in classes.items():
            positive_images[split][CLASSES[cid]] += 1
            positive_boxes[split][CLASSES[cid]] += n
    leaks = [g for g, s in groups.items() if len(s) > 1] + [h for h, s in hashes.items() if len(s) > 1]
    if leaks:
        raise SystemExit(f"Cross-split exact group/hash leakage: {leaks[:3]}")
    stats = [{"split": split, "class": name, "positive_images": positive_images[split][name],
              "boxes": positive_boxes[split][name]} for split in ("train", "val", "test") for name in CLASSES]
    write_rows(out / "class_counts.csv", stats, list(stats[0]))
    split_counts = Counter(split for _, _, _, split in accepted)
    negative_count = sum(not boxes for _, _, boxes, _ in accepted)
    ready = bool(accepted) and all(split_counts[s] for s in ("train", "val", "test")) and all(
        positive_images[s][name] > 0 for s in ("train", "val", "test") for name in CLASSES)
    result = {"version": args.version, "status": "READY_FOR_DATASET_REVIEW" if ready else "NOT_READY_FOR_TRAINING",
        "classes": list(CLASSES), "candidate_images": len(manifest),
        "decisions": dict(Counter(r["decision"] for r in audit)),
        "statuses": dict(Counter(r["status"] for r in audit)),
        "eligible_images": len(accepted), "split_images": dict(split_counts),
        "final_groups": len(groups), "verified_negatives": negative_count,
        "candidate_manifest_sha256": sha(BASE / "candidate_manifest.csv"),
        "queue_sha256": sha(queue_path), "review_history_sha256": sha(history_path),
        "cross_split_exact_group_or_hash_leaks": len(leaks),
        "training_yaml_created": False,
        "limits": "Mechanical eligibility does not independently validate human rights assertions or visual label completeness; final preflight and review still required."}
    (out / "dataset_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "preflight.json").write_text(json.dumps({"passed_mechanical_checks": True,
        "ready_for_training": ready, "images_hashed": len(manifest), "reviews_history_checked": len(history),
        "cross_split_exact_leaks": len(leaks), "class_counts": stats}, indent=2) + "\n", encoding="utf-8")
    (out / "STATUS.txt").write_text(result["status"] + "\nNo Stage 7C training authorized by this snapshot.\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
