"""Verify the isolated Stage 7B repair without claiming training readiness."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/experimental/stage3c_v1"
DATA = ROOT / "data/experimental/stage7b_v1"
REPORT = ROOT / "reports/stage7b/readiness_check.json"
CLASSES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    manifest = json.loads((DATA / "dataset_manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "NOT_READY_FOR_TRAINING" or manifest["classes"] != list(CLASSES):
        raise SystemExit("Status or six-class mapping changed")
    if digest(SOURCE / "ledger.csv") != manifest["source_ledger_sha256"]:
        raise SystemExit("Source ledger hash changed")
    source_rows = {r["id"]: r for r in rows(SOURCE / "ledger.csv") if r["status"] == "included"}
    revised = rows(DATA / "source_manifest.csv")
    changes = rows(DATA / "correction_ledger.csv")
    pending = rows(DATA / "pending_review_72.csv")
    risk = rows(DATA / "train_person_risk.csv")
    dist = rows(DATA / "class_distribution_before_after.csv")
    queue = json.loads((DATA / "review_queue/queue.json").read_text(encoding="utf-8"))["items"]
    if len(source_rows) != 7680 or len(revised) != 7680 or len({r["id"] for r in revised}) != 7680:
        raise SystemExit("Manifest size or uniqueness changed")
    if len(changes) != 244 or len(pending) != 72 or len(risk) != 5098 or len(queue) != 12:
        raise SystemExit("Correction or candidate counts changed")
    if any(r["status"] != "UNVERIFIED_REVIEW_CANDIDATE" for r in risk):
        raise SystemExit("Person risk item incorrectly approved")
    if any(r["status"] != "UNVERIFIED_MODEL_SUGGESTION_NOT_LABEL" for r in rows(DATA / "model_person_suggestions_UNVERIFIED.csv")):
        raise SystemExit("Model prediction status changed")

    change_by_id = defaultdict(list)
    for change in changes:
        change_by_id[change["id"]].append(change)
    actual = defaultdict(Counter)
    group_splits, image_splits, hint_splits = defaultdict(set), defaultdict(set), defaultdict(set)
    for record in revised:
        stem, split = record["id"], record["split"]
        source = source_rows.get(stem)
        if source is None or split != source["assigned_split"] or record["source"] != source["source"]:
            raise SystemExit(f"Manifest/source mismatch: {stem}")
        image = ROOT / record["image_reference"]
        old = ROOT / record["original_label_reference"]
        new = ROOT / record["corrected_label_reference"]
        if any(not p.is_file() for p in (image, old, new)):
            raise SystemExit(f"Missing image or label: {stem}")
        if digest(image) != record["image_sha256"] or digest(old) != record["original_label_sha256"] or digest(new) != record["corrected_label_sha256"]:
            raise SystemExit(f"Hash mismatch: {stem}")
        original = old.read_text(encoding="utf-8").splitlines()
        corrected = new.read_text(encoding="utf-8").splitlines()
        first_line = {}
        expected = []
        expected_changes = []
        for line_number, line in enumerate(original, 1):
            fields = line.split()
            if len(fields) != 5 or int(fields[0]) not in range(6):
                raise SystemExit(f"Invalid original label: {stem}:{line_number}")
            try:
                x, y, w, h = map(float, fields[1:])
            except ValueError as exc:
                raise SystemExit(f"Invalid coordinate: {stem}:{line_number}") from exc
            if not (0 <= x-w/2 < x+w/2 <= 1 and 0 <= y-h/2 < y+h/2 <= 1):
                raise SystemExit(f"Out-of-bounds label: {stem}:{line_number}")
            key = " ".join(fields)
            if key in first_line:
                if int(fields[0]) != 1 or record["source"] != "construction_ppe_roboflow":
                    raise SystemExit(f"Unexpected duplicate removed: {stem}:{line_number}")
                expected_changes.append((line_number, first_line[key], key))
            else:
                first_line[key] = line_number
                expected.append(line)
        if corrected != expected or len(change_by_id[stem]) != len(expected_changes):
            raise SystemExit(f"Correction differs from exact duplicate removal: {stem}")
        logged = {(int(c["source_line_removed"]), int(c["source_line_kept"]), c["removed_row"]) for c in change_by_id[stem]}
        if logged != set(expected_changes) or any(c["new_label_sha256"] != digest(new) for c in change_by_id[stem]):
            raise SystemExit(f"Correction ledger mismatch: {stem}")
        if record["human_review"] != "No" or record["training_approved"] != "No":
            raise SystemExit(f"Unverified label promoted: {stem}")
        class_ids = [int(line.split()[0]) for line in corrected]
        if not class_ids:
            raise SystemExit(f"Empty unverified label: {stem}")
        for cid in range(6):
            actual[(split, record["source"], cid)]["images_after"] += cid in class_ids
            actual[(split, record["source"], cid)]["boxes_after"] += class_ids.count(cid)
        group_splits[record["provisional_component_id"]].add(split)
        image_splits[record["image_sha256"]].add(split)
        hint_splits[record["source_group_hint"]].add(split)
    for entry in dist:
        key = (entry["split"], entry["source"], int(entry["class_id"]))
        if int(entry["images_after"]) != actual[key]["images_after"] or int(entry["boxes_after"]) != actual[key]["boxes_after"]:
            raise SystemExit(f"Distribution table mismatch: {key}")
    if any(len(x) > 1 for groups in (group_splits, image_splits, hint_splits) for x in groups.values()):
        raise SystemExit("Recorded cross-split group or image overlap")
    priority_ids = {r["id"] for r in pending if r["priority_queue"] == "Yes"}
    if len(priority_ids) != 12 or {r["source_image_id"] for r in queue} != priority_ids:
        raise SystemExit("Priority queue mismatch")
    if any(source_rows[r["source_image_id"]]["assigned_split"] != "train" for r in queue):
        raise SystemExit("Priority queue contains non-training image")
    for item in queue:
        asset = DATA / "review_queue" / item["asset_path"]
        if digest(asset) != item["image_sha256"]:
            raise SystemExit(f"Queue asset hash mismatch: {item['id']}")
    review_dir = DATA / "review_queue/reviews"
    reviews = [json.loads(p.read_text(encoding="utf-8")) for p in review_dir.glob("P*.json")]
    decisions = Counter(r["decision"] for r in reviews)
    old_history = ROOT / "data/experimental/stage5c_v1/review_queue/reviews/history.jsonl"
    imported = [line for line in old_history.read_text(encoding="utf-8").splitlines()
                if json.loads(line).get("id") in {"P5CT1", "P5CT2"}]
    current_history = (review_dir / "history.jsonl").read_text(encoding="utf-8").splitlines()
    if len(imported) != 2 or current_history[:2] != imported:
        raise SystemExit("Imported Hold review history missing or changed")
    if any(r["id"] not in {x["id"] for x in queue} for r in reviews):
        raise SystemExit("Review outside priority queue")
    if not (DATA / "STATUS.txt").read_text(encoding="utf-8").startswith("STAGE 7B V1 — NOT READY FOR TRAINING"):
        raise SystemExit("Readiness marker changed")
    if (ROOT / "configs/stage7b_data.yaml").exists():
        raise SystemExit("Training YAML exists despite incomplete review")
    result = {
        "checks_passed": True, "dataset_status": "NOT_READY_FOR_TRAINING", "source_images": len(revised),
        "exact_duplicate_helmet_rows_removed": len(changes),
        "duplicate_affected_images": sum(bool(entries) for entries in change_by_id.values()),
        "train_person_risk_images": len(risk), "priority_queue_images": len(queue),
        "pending_72": len(pending), "review_record_decisions": dict(decisions),
        "accepted_person_boxes_in_dataset": 0, "verified_negative_images": 0,
        "cross_split_exact_hash_groups": 0, "cross_split_provisional_components": 0,
        "cross_split_source_group_hints": 0,
        "limits": "All-six-class completeness, rights and independent CCTV validation remain unverified.",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
