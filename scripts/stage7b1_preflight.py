"""Verify Stage 7B.1 label provenance, split isolation and readiness status."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "data/experimental/stage7b_v1"
DATA = ROOT / "data/experimental/stage7b1_v1"
OUT = ROOT / "reports/stage7b1/preflight.json"
CLASSES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def boxes(path: Path) -> list[tuple]:
    parsed = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Malformed box: {path}:{line_number}")
        cid = int(parts[0])
        x, y, w, h = map(float, parts[1:])
        if cid not in range(6) or not all(math.isfinite(v) for v in (x, y, w, h)) or not (0 <= x-w/2 < x+w/2 <= 1 and 0 <= y-h/2 < y+h/2 <= 1):
            raise ValueError(f"Invalid box: {path}:{line_number}")
        parsed.append((cid, x, y, w, h))
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"Duplicate identical boxes: {path}")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="stage7b1_v1")
    args = parser.parse_args()
    if not __import__("re").fullmatch(r"stage7b[12]_v[1-9][0-9]*", args.version):
        raise SystemExit("Version must be stage7b1_vN or stage7b2_vN")
    global DATA, OUT
    DATA = ROOT / "data/experimental" / args.version
    OUT = ROOT / "reports/stage7b1" / ("preflight.json" if args.version == "stage7b1_v1" else f"preflight_{args.version}.json")
    status = json.loads((DATA / "dataset_manifest.json").read_text(encoding="utf-8"))
    if status["status"] != "NOT_READY_FOR_TRAINING" or status["classes"] != list(CLASSES):
        raise SystemExit("Unexpected status or class mapping")
    if status["stage7b_manifest_sha256"] != digest(PRIOR / "source_manifest.csv"):
        raise SystemExit("Stage 7B source manifest changed")
    prior = {r["id"]: r for r in rows(PRIOR / "source_manifest.csv")}
    current = rows(DATA / "source_manifest.csv")
    corrections = rows(DATA / "accepted_corrections.csv")
    reconciliation = rows(DATA / "review_reconciliation.csv")
    inherited = rows(DATA / "inherited_duplicate_helmet_corrections.csv")
    if len(prior) != 7680 or len(current) != 7680 or len({r["id"] for r in current}) != 7680:
        raise SystemExit("Manifest size/uniqueness changed")
    if len(inherited) != 244 or digest(DATA / "inherited_duplicate_helmet_corrections.csv") != digest(PRIOR / "correction_ledger.csv"):
        raise SystemExit("244 helmet duplicate corrections not preserved")
    if len(reconciliation) != 12 or len({r["queue_id"] for r in reconciliation}) != 12:
        raise SystemExit("Review reconciliation incomplete")
    accepted_by_id = {r["id"]: r for r in corrections}
    if len(accepted_by_id) != len(corrections):
        raise SystemExit("Duplicate accepted-correction entry")
    snapshot = DATA / "review_snapshot"
    if digest(snapshot / "queue.json") != status["review_queue_sha256"] or digest(snapshot / "reviews/history.jsonl") != status["review_history_sha256"]:
        raise SystemExit("Review snapshot hash changed")
    history = [json.loads(line) for line in (snapshot / "reviews/history.jsonl").read_text(encoding="utf-8").splitlines()]
    latest = {r["id"]: r for r in history}
    for item in reconciliation:
        record = json.loads((snapshot / "reviews" / f"{item['queue_id']}.json").read_text(encoding="utf-8"))
        if latest.get(item["queue_id"]) != record or digest(snapshot / "reviews" / f"{item['queue_id']}.json") != item["review_sha256"]:
            raise SystemExit(f"Review/history mismatch: {item['queue_id']}")
        if (item["applied_to_new_dataset"] == "True") != (item["decision"] == "Approve"):
            raise SystemExit(f"Approval status mismatch: {item['queue_id']}")
    dist = defaultdict(Counter)
    splits = Counter()
    image_splits, group_splits, hint_splits = defaultdict(set), defaultdict(set), defaultdict(set)
    changed_ids = set()
    for row in current:
        stem, split = row["id"], row["split"]
        old = prior.get(stem)
        if old is None or old["split"] != split or old["image_sha256"] != row["image_sha256"]:
            raise SystemExit(f"Manifest identity/split mismatch: {stem}")
        image = ROOT / row["image_reference"]
        old_label = ROOT / row["stage7b_label_reference"]
        new_label = ROOT / row["corrected_label_reference"]
        if not image.is_file() or digest(image) != row["image_sha256"]:
            raise SystemExit(f"Image missing or hash mismatch: {stem}")
        if digest(old_label) != row["stage7b_label_sha256"] or digest(new_label) != row["corrected_label_sha256"]:
            raise SystemExit(f"Label hash mismatch: {stem}")
        before, after = boxes(old_label), boxes(new_label)
        if stem in accepted_by_id:
            if split != "train":
                raise SystemExit(f"Unlogged or non-train approval: {stem}")
            entry = accepted_by_id[stem]
            if entry["prior_label_sha256"] != row["stage7b_label_sha256"] or entry["new_label_sha256"] != row["corrected_label_sha256"]:
                raise SystemExit(f"Approved correction ledger hash mismatch: {stem}")
            approval_review = json.loads((snapshot / "reviews" / f"{entry['queue_id']}.json").read_text(encoding="utf-8"))
            if approval_review["decision"] != "Approve" or digest(snapshot / "reviews" / f"{entry['queue_id']}.json") != entry["review_sha256"]:
                raise SystemExit(f"Approved review mismatch: {stem}")
            eligible = approval_review.get("rights_verified") is True and approval_review.get("group_resolved") is True and any(c.isalnum() for c in str(approval_review.get("rights_evidence", ""))) and any(c.isalnum() for c in str(approval_review.get("final_group_id", "")))
            if (row["training_approved"] == "Yes") != eligible:
                raise SystemExit(f"Training eligibility mismatch: {stem}")
        else:
            if row["training_approved"] == "Yes" or before != after or old_label.read_bytes() != new_label.read_bytes():
                raise SystemExit(f"Unapproved annotation change: {stem}")
        if before != after:
            changed_ids.add(stem)
        splits[split] += 1
        image_splits[row["image_sha256"]].add(split)
        group_splits[row["provisional_component_id"]].add(split)
        hint_splits[row["source_group_hint"]].add(split)
        for cid in range(6):
            key = (split, row["source"], cid)
            dist[key]["images_before"] += any(b[0] == cid for b in before)
            dist[key]["boxes_before"] += sum(b[0] == cid for b in before)
            dist[key]["images_after"] += any(b[0] == cid for b in after)
            dist[key]["boxes_after"] += sum(b[0] == cid for b in after)
    if splits != Counter({"train": 5417, "val": 790, "test": 1473}):
        raise SystemExit("Split sizes changed")
    if any(len(splitset) > 1 for groups in (image_splits, group_splits, hint_splits) for splitset in groups.values()):
        raise SystemExit("Recorded cross-split overlap")
    for row in rows(DATA / "class_distribution_before_after.csv"):
        key = (row["split"], row["source"], int(row["class_id"]))
        if any(int(row[name]) != dist[key][name] for name in ("images_before", "boxes_before", "images_after", "boxes_after")):
            raise SystemExit(f"Distribution mismatch: {key}")
    if len(changed_ids) > len(corrections):
        raise SystemExit("More changed labels than approvals")
    risk_hashes = {r["image_sha256"] for r in rows(PRIOR / "train_person_risk.csv")}
    pilot = list((ROOT / "data/raw/stage2b_v1").rglob("*.jpg"))
    pilot_exact_overlap = sum(digest(path) in risk_hashes for path in pilot)
    if (ROOT / "configs/stage7b1_data.yaml").exists():
        raise SystemExit("Training YAML exists before readiness gate")
    result = {
        "checks_passed": True, "status": "NOT_READY_FOR_TRAINING", "images": len(current),
        "splits": dict(splits), "inherited_helmet_duplicates_removed": len(inherited),
        "reviewed_images": len(reconciliation),
        "decisions": dict(Counter(r["decision"] for r in reconciliation)),
        "approved_images_applied": len(corrections), "label_files_changed_from_stage7b": len(changed_ids),
        "proposed_box_changes": dict(Counter(r["change_type"] for r in rows(DATA / "saved_review_box_changes.csv"))),
        "person_risk_train_images": len(risk_hashes), "local_stage2b_pilot_jpg": len(pilot),
        "pilot_exact_overlap_with_person_risk": pilot_exact_overlap,
        "cross_split_exact_hashes": 0, "cross_split_components": 0, "cross_split_group_hints": 0,
        "verified_negative_images": 0, "independent_cctv_validation_scenes": 0,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
