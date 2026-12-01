"""Snapshot Stage 7B reviews and apply only explicit Approve decisions.

Correct and Hold records remain proposals. The output is a new local dataset
version, with unchanged Stage 3C/7B labels and append-only review history.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/experimental/stage7b_v1"
DEST_PARENT = ROOT / "data/experimental"
QUEUE_DIR = SOURCE / "review_queue"
CLASSES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")
FIELDS = ("cx", "cy", "w", "h")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def substantive(value: object) -> bool:
    """Reject punctuation-only placeholders; human review still verifies the claim."""
    return any(char.isalnum() for char in str(value or ""))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, entries: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(entries)


def parse_label(path: Path) -> list[dict]:
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Malformed label: {path}")
        result.append({"class_id": int(parts[0]), **dict(zip(FIELDS, map(float, parts[1:])))})
    return result


def validate_boxes(boxes: object, context: str) -> list[dict]:
    if not isinstance(boxes, list) or len(boxes) > 500:
        raise ValueError(f"Invalid box list: {context}")
    clean = []
    for index, box in enumerate(boxes, 1):
        if not isinstance(box, dict) or type(box.get("class_id")) is not int or box["class_id"] not in range(6):
            raise ValueError(f"Invalid class: {context}:{index}")
        vals = [float(box[name]) for name in FIELDS]
        cx, cy, w, h = vals
        if not all(map(math.isfinite, vals)) or not (0 <= cx-w/2 < cx+w/2 <= 1 and 0 <= cy-h/2 < cy+h/2 <= 1):
            raise ValueError(f"Invalid normalized box: {context}:{index}")
        clean.append({"class_id": box["class_id"], **dict(zip(FIELDS, vals))})
    return clean


def key(box: dict) -> tuple:
    return (box["class_id"], *(round(box[name], 10) for name in FIELDS))


def iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = a["cx"]-a["w"]/2, a["cy"]-a["h"]/2, a["cx"]+a["w"]/2, a["cy"]+a["h"]/2
    bx1, by1, bx2, by2 = b["cx"]-b["w"]/2, b["cy"]-b["h"]/2, b["cx"]+b["w"]/2, b["cy"]+b["h"]/2
    intersection = max(0, min(ax2, bx2)-max(ax1, bx1)) * max(0, min(ay2, by2)-max(ay1, by1))
    union = a["w"]*a["h"] + b["w"]*b["h"] - intersection
    return intersection / union if union else 0.0


def compare_boxes(old: list[dict], new: list[dict]) -> tuple[Counter, list[dict]]:
    """One-to-one exact matches, then likely edits; unmatched boxes stay explicit."""
    old_free, new_free = set(range(len(old))), set(range(len(new)))
    by_key = defaultdict(list)
    for index, box in enumerate(old):
        by_key[key(box)].append(index)
    changes = []
    counts = Counter()
    for new_index, box in enumerate(new):
        available = by_key[key(box)]
        if available:
            old_index = available.pop(0)
            old_free.remove(old_index)
            new_free.remove(new_index)
            counts["unchanged"] += 1
    candidates = []
    for old_index in old_free:
        for new_index in new_free:
            score = iou(old[old_index], new[new_index])
            if score >= 0.5:
                candidates.append((score, old_index, new_index))
    for score, old_index, new_index in sorted(candidates, reverse=True):
        if old_index not in old_free or new_index not in new_free:
            continue
        old_free.remove(old_index)
        new_free.remove(new_index)
        kind = "geometry_modified" if old[old_index]["class_id"] == new[new_index]["class_id"] else "class_changed"
        counts[kind] += 1
        changes.append({"change_type": kind, "old_index": old_index+1, "new_index": new_index+1,
                        "old_class_id": old[old_index]["class_id"], "new_class_id": new[new_index]["class_id"],
                        "iou": f"{score:.6f}", "old_box": json.dumps(old[old_index], sort_keys=True),
                        "new_box": json.dumps(new[new_index], sort_keys=True)})
    original_keys = {key(box) for box in old}
    for new_index in sorted(new_free):
        box = new[new_index]
        kind = "redundant_duplicate_proposal" if key(box) in original_keys else "added"
        counts[kind] += 1
        changes.append({"change_type": kind, "old_index": "", "new_index": new_index+1,
                        "old_class_id": "", "new_class_id": box["class_id"], "iou": "", "old_box": "",
                        "new_box": json.dumps(box, sort_keys=True)})
    for old_index in sorted(old_free):
        box = old[old_index]
        counts["removed"] += 1
        changes.append({"change_type": "removed", "old_index": old_index+1, "new_index": "",
                        "old_class_id": box["class_id"], "new_class_id": "", "iou": "",
                        "old_box": json.dumps(box, sort_keys=True), "new_box": ""})
    return counts, changes


def approve_gate(record: dict, boxes: list[dict], item: dict) -> None:
    if record["decision"] != "Approve":
        return
    if not all(record.get(k) is True for k in ("taxonomy_checked", "six_class_checked")):
        raise ValueError(f"Approve missing required checks: {item['id']}")
    if record.get("rights_verified") is True and not str(record.get("rights_evidence", "")).strip():
        raise ValueError(f"Rights marked verified without evidence: {item['id']}")
    if record.get("group_resolved") is True and not str(record.get("final_group_id", "")).strip():
        raise ValueError(f"Group marked resolved without ID: {item['id']}")
    if not boxes and record.get("verified_negative") is not True:
        raise ValueError(f"Empty Approve lacks negative check: {item['id']}")
    if boxes and record.get("verified_negative") is True:
        raise ValueError(f"Conflicting negative check with positive boxes: {item['id']}")
    if len({key(box) for box in boxes}) != len(boxes):
        raise ValueError(f"Approve contains duplicate boxes: {item['id']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="stage7b1_v1", help="New dataset directory name under data/experimental")
    args = parser.parse_args()
    if not __import__("re").fullmatch(r"stage7b[12]_v[1-9][0-9]*", args.version):
        raise SystemExit("Version must be stage7b1_vN or stage7b2_vN")
    out = DEST_PARENT / args.version
    if out.exists():
        raise SystemExit(f"Refusing to overwrite version: {out}")
    source_manifest = read_csv(SOURCE / "source_manifest.csv")
    if len(source_manifest) != 7680:
        raise SystemExit("Stage 7B source manifest changed")
    source_by_id = {r["id"]: r for r in source_manifest}
    queue_path = QUEUE_DIR / "queue.json"
    queue = json.loads(queue_path.read_text(encoding="utf-8"))["items"]
    if len(queue) != 12 or len({r["id"] for r in queue}) != 12:
        raise SystemExit("Expected 12 unique reviewed items")
    history_path = QUEUE_DIR / "reviews/history.jsonl"
    history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()]
    latest = {record["id"]: record for record in history}
    review_snapshot = {}
    review_hashes = {}
    recon = []
    proposed = []
    accepted_by_source_id = {}
    summary = Counter()
    class_changes = defaultdict(Counter)
    for item in queue:
        review_path = QUEUE_DIR / "reviews" / f"{item['id']}.json"
        if not review_path.is_file():
            raise SystemExit(f"Missing review: {item['id']}")
        raw = review_path.read_bytes()
        record = json.loads(raw)
        if latest.get(item["id"]) != record:
            raise SystemExit(f"Saved review differs from latest history: {item['id']}")
        if record.get("id") != item["id"] or record.get("source") != item["source"] or record.get("image_sha256") != item["image_sha256"]:
            raise SystemExit(f"Review identity/hash mismatch: {item['id']}")
        src = source_by_id[item["source_image_id"]]
        if src["split"] != "train" or src["image_sha256"] != item["image_sha256"]:
            raise SystemExit(f"Review not bound to train source: {item['id']}")
        baseline = ROOT / src["corrected_label_reference"]
        if digest(baseline) != src["corrected_label_sha256"] or item["corrected_label_sha256"] != src["corrected_label_sha256"]:
            raise SystemExit(f"Label hash mismatch: {item['id']}")
        image = ROOT / src["image_reference"]
        if digest(image) != record["image_sha256"]:
            raise SystemExit(f"Image hash mismatch: {item['id']}")
        old_boxes = validate_boxes(parse_label(baseline), f"baseline/{item['id']}")
        new_boxes = validate_boxes(record.get("boxes"), f"review/{item['id']}")
        if record["decision"] not in {"Approve", "Correct", "Hold", "Reject"} or not str(record.get("reviewer", "")).strip():
            raise SystemExit(f"Invalid review decision/reviewer: {item['id']}")
        approve_gate(record, new_boxes, item)
        delta, changes = compare_boxes(old_boxes, new_boxes)
        review_snapshot[item["id"]] = raw
        review_hashes[item["id"]] = hashlib.sha256(raw).hexdigest()
        for change in changes:
            proposed.append({"queue_id": item["id"], "source_image_id": item["source_image_id"],
                             "decision": record["decision"], "applied": "Yes" if record["decision"] == "Approve" else "No", **change})
            if change["change_type"] in {"added", "removed", "geometry_modified", "class_changed", "redundant_duplicate_proposal"}:
                cid = change["new_class_id"] if change["change_type"] in {"added", "geometry_modified", "class_changed", "redundant_duplicate_proposal"} else change["old_class_id"]
                class_changes[int(cid)][change["change_type"]] += 1
        summary["reviewed_images"] += 1
        summary["decision_" + record["decision"]] += 1
        summary.update({"saved_" + k: v for k, v in delta.items() if k != "unchanged"})
        if record["decision"] != "Approve":
            summary.update({"unapproved_" + k: v for k, v in delta.items() if k != "unchanged"})
        if record["decision"] == "Approve":
            accepted_by_source_id[item["source_image_id"]] = (record, new_boxes)
        recon.append({
            "queue_id": item["id"], "source_image_id": item["source_image_id"], "source": item["source"],
            "component_id": item["component_id"], "decision": record["decision"], "reviewer": record["reviewer"],
            "reviewed_at_utc": record["reviewed_at_utc"], "review_sha256": review_hashes[item["id"]],
            "image_sha256": record["image_sha256"], "baseline_label_sha256": digest(baseline),
            "baseline_boxes": len(old_boxes), "saved_boxes": len(new_boxes),
            "unchanged_boxes": delta["unchanged"], "geometry_modified": delta["geometry_modified"],
            "class_changed": delta["class_changed"], "added": delta["added"], "removed": delta["removed"],
            "redundant_duplicate_proposals": delta["redundant_duplicate_proposal"],
            "taxonomy_checked": record.get("taxonomy_checked") is True,
            "six_class_checked": record.get("six_class_checked") is True,
            "rights_verified": record.get("rights_verified") is True,
            "group_resolved": record.get("group_resolved") is True,
            "rights_evidence_present": substantive(record.get("rights_evidence", "")),
            "final_group_id_present": substantive(record.get("final_group_id", "")),
            "negative_flag_with_boxes": bool(new_boxes) and record.get("verified_negative") is True,
            "applied_to_new_dataset": record["decision"] == "Approve",
            "training_eligible": record["decision"] == "Approve" and record.get("rights_verified") is True and
                record.get("group_resolved") is True and substantive(record.get("rights_evidence", "")) and
                substantive(record.get("final_group_id", "")),
        })
    if len(review_snapshot) != 12:
        raise SystemExit("Incomplete review snapshot")
    snapshot_hashes = {"queue": digest(queue_path), "history": digest(history_path), **review_hashes}
    group_splits = defaultdict(set)
    class_stats = defaultdict(Counter)
    revised_manifest = []
    accepted_ledger = []
    with tempfile.TemporaryDirectory(prefix=args.version + "_build_", dir=DEST_PARENT) as tmp:
        temp = Path(tmp)
        (temp / "review_snapshot/reviews").mkdir(parents=True)
        shutil.copy2(queue_path, temp / "review_snapshot/queue.json")
        shutil.copy2(history_path, temp / "review_snapshot/reviews/history.jsonl")
        for queue_id, raw in review_snapshot.items():
            (temp / "review_snapshot/reviews" / f"{queue_id}.json").write_bytes(raw)
        for row in source_manifest:
            stem, split = row["id"], row["split"]
            prior = ROOT / row["corrected_label_reference"]
            if digest(prior) != row["corrected_label_sha256"]:
                raise SystemExit(f"Stage 7B label changed: {stem}")
            image = ROOT / row["image_reference"]
            if not image.is_file():
                raise SystemExit(f"Missing source image: {stem}")
            dst = temp / "labels" / split / f"{stem}.txt"
            dst.parent.mkdir(parents=True, exist_ok=True)
            approval = accepted_by_source_id.get(stem)
            if approval:
                record, approved_boxes = approval
                dst.write_text("".join(
                    f"{box['class_id']} {box['cx']:.10f} {box['cy']:.10f} {box['w']:.10f} {box['h']:.10f}\n"
                    for box in approved_boxes), encoding="utf-8")
                accepted_ledger.append({"id": stem, "queue_id": record["id"], "review_sha256": review_hashes[record["id"]],
                                        "prior_label_sha256": row["corrected_label_sha256"], "new_label_sha256": digest(dst),
                                        "reviewer": record["reviewer"], "reviewed_at_utc": record["reviewed_at_utc"],
                                        "final_group_id": record["final_group_id"], "rights_evidence": record["rights_evidence"],
                                        "status": "APPROVED_APPLIED_TRAINING_ELIGIBLE" if record.get("rights_verified") is True and
                                            record.get("group_resolved") is True and substantive(record.get("rights_evidence")) and
                                            substantive(record.get("final_group_id")) else "APPROVED_APPLIED_RIGHTS_OR_GROUP_PENDING"})
            else:
                shutil.copy2(prior, dst)
            before = validate_boxes(parse_label(prior), f"before/{stem}")
            after = validate_boxes(parse_label(dst), f"after/{stem}")
            for cid in range(6):
                key_stats = (split, row["source"], cid)
                class_stats[key_stats]["images_before"] += any(b["class_id"] == cid for b in before)
                class_stats[key_stats]["boxes_before"] += sum(b["class_id"] == cid for b in before)
                class_stats[key_stats]["images_after"] += any(b["class_id"] == cid for b in after)
                class_stats[key_stats]["boxes_after"] += sum(b["class_id"] == cid for b in after)
            group_splits[row["provisional_component_id"]].add(split)
            if row["split"] != "train" and approval:
                raise SystemExit("Non-training review unexpectedly applied")
            revised_manifest.append({
                **row, "stage7b_label_reference": row["corrected_label_reference"],
                "stage7b_label_sha256": row["corrected_label_sha256"],
                "corrected_label_reference": (DEST_PARENT / args.version / "labels" / split / f"{stem}.txt").relative_to(ROOT).as_posix(),
                "corrected_label_sha256": digest(dst),
                "review_decision": approval[0]["decision"] if approval else next((r["decision"] for r in recon if r["source_image_id"] == stem), "Not_in_priority_review"),
                "training_approved": "Yes" if approval and approval[0].get("rights_verified") is True and
                    approval[0].get("group_resolved") is True and substantive(approval[0].get("rights_evidence")) and
                    substantive(approval[0].get("final_group_id")) else "No",
                "human_review": "Yes" if approval else "No",
            })
        if any(len(splits) > 1 for splits in group_splits.values()):
            raise SystemExit("Provisional group crosses split")
        write_csv(temp / "source_manifest.csv", revised_manifest, list(revised_manifest[0]))
        write_csv(temp / "review_reconciliation.csv", recon, list(recon[0]))
        proposed_fields = ["queue_id", "source_image_id", "decision", "applied", "change_type", "old_index", "new_index",
                           "old_class_id", "new_class_id", "iou", "old_box", "new_box"]
        write_csv(temp / "saved_review_box_changes.csv", proposed, proposed_fields)
        write_csv(temp / "accepted_corrections.csv", accepted_ledger,
                  ["id", "queue_id", "review_sha256", "prior_label_sha256", "new_label_sha256", "reviewer",
                   "reviewed_at_utc", "final_group_id", "rights_evidence", "status"])
        stats = [{"split": split, "source": source, "class_id": cid, "class_name": CLASSES[cid], **class_stats[(split, source, cid)]}
                 for source in sorted({r["source"] for r in source_manifest})
                 for split in ("train", "val", "test") for cid in range(6)]
        write_csv(temp / "class_distribution_before_after.csv", stats,
                  ["split", "source", "class_id", "class_name", "images_before", "boxes_before", "images_after", "boxes_after"])
        shutil.copy2(SOURCE / "train_person_risk.csv", temp / "train_person_risk.csv")
        shutil.copy2(SOURCE / "correction_ledger.csv", temp / "inherited_duplicate_helmet_corrections.csv")
        actions = []
        for r in recon:
            stem = r["source_image_id"]
            action = "approved_and_applied" if r["applied_to_new_dataset"] else (
                "resolve_Hold_cartoon_identity_and_exclude_if_confirmed" if r["queue_id"] == "P7B03" else (
                "remove_duplicate_helmet_boxes_and_complete_person_labels_before_approval" if r["queue_id"] == "P5CT1" else
                "clear_conflicting_negative_flag_and_supply_rights_group_evidence" if r["queue_id"] == "P5CT2" else
                "verify_new_knife_boxes_and_add_visible_person_boxes" if r["queue_id"] == "P7B11" else
                "verify_removed_safety_vest_boxes_and_add_visible_person_boxes" if r["queue_id"] == "P7B09" else
                "confirm_six_class_completeness_rights_and_group_then_approve_or_hold"))
            actions.append({"queue_id": r["queue_id"], "source_image_id": stem, "decision": r["decision"],
                            "applied": r["applied_to_new_dataset"], "recommended_action": action})
        write_csv(temp / "review_followup_actions.csv", actions, list(actions[0]))
        if digest(queue_path) != snapshot_hashes["queue"] or digest(history_path) != snapshot_hashes["history"] or any(
            digest(QUEUE_DIR / "reviews" / f"{queue_id}.json") != review_hashes[queue_id] for queue_id in review_hashes
        ):
            raise SystemExit("Reviews changed during reconciliation; retry with a new version")
        status = {
            "version": args.version, "status": "NOT_READY_FOR_TRAINING", "classes": list(CLASSES),
            "source_dataset": SOURCE.relative_to(ROOT).as_posix(),
            "stage7b_manifest_sha256": digest(SOURCE / "source_manifest.csv"),
            "review_queue_sha256": snapshot_hashes["queue"], "review_history_sha256": snapshot_hashes["history"],
            "images": len(source_manifest), "label_files": len(revised_manifest),
            "inherited_exact_duplicate_helmet_rows_removed": 244,
            "reviewed_images": summary["reviewed_images"],
            "review_decisions": {name: summary["decision_" + name] for name in ("Approve", "Correct", "Hold", "Reject")},
            "approved_images_applied": len(accepted_ledger), "unapproved_added_box_proposals": summary["unapproved_added"],
            "training_eligible_approved_images": sum(r["training_eligible"] for r in recon),
            "unapproved_removed_box_proposals": summary["unapproved_removed"],
            "unapproved_geometry_modified": summary["unapproved_geometry_modified"],
            "unapproved_class_changes": summary["unapproved_class_changed"],
            "redundant_duplicate_box_proposals": summary["unapproved_redundant_duplicate_proposal"],
            "classwise_saved_proposal_changes": {CLASSES[cid]: dict(changes) for cid, changes in class_changes.items()},
            "person_risk_train_images": 5098, "verified_negative_images": 0,
            "model_predictions_promoted": 0, "test_or_validation_labels_changed_from_stage7b": False,
            "training_yaml_created": False,
            "note": "Only explicit six-class Approve records alter copied labels. Training eligibility additionally requires rights and group evidence; Correct and Hold remain pending.",
        }
        (temp / "dataset_manifest.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (temp / "STATUS.txt").write_text(
            f"{args.version.upper()} — NOT READY FOR TRAINING\n"
            "Only explicit Approve reviews can change copied Stage 7B labels. Rights and group evidence additionally gate training eligibility. Saved Correct/Hold edits are proposals.\n"
            "The 244 exact duplicate helmet removals from Stage 7B remain. Six-class completeness and independent CCTV validation remain open.\n",
            encoding="utf-8")
        temp.rename(out)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
