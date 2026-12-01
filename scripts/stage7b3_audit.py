"""Read-only evidence audit; write a versioned, non-trainable Stage 7B.3 manifest."""
from __future__ import annotations

import csv
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/experimental/stage7b2_v2"
CLASSES = ["person", "helmet", "safety_vest", "backpack", "knife", "pistol"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def substantive(value: object) -> bool:
    # A bare separator/punctuation mark cannot document a license or identify a scene.
    return any(char.isalnum() for char in str(value or ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="stage7b3_clean_v1")
    args = parser.parse_args()
    if not re.fullmatch(r"stage7b3_clean_v[1-9][0-9]*", args.version):
        raise SystemExit("Version must be stage7b3_clean_vN")
    out = ROOT / "data/experimental" / args.version
    if out.exists():
        raise SystemExit(f"Refusing to overwrite {out}")
    manifest = csv_rows(SOURCE / "source_manifest.csv")
    recon = csv_rows(SOURCE / "review_reconciliation.csv")
    queue = json.loads((SOURCE / "review_snapshot/queue.json").read_text(encoding="utf-8"))["items"]
    by_id = {row["id"]: row for row in manifest}
    by_queue = {row["id"]: row for row in queue}
    component_sizes = Counter(row["provisional_component_id"] for row in manifest)
    if len(manifest) != 7680 or len(by_id) != 7680 or len(recon) != 12:
        raise SystemExit("Unexpected source size")
    approved = []
    for row in recon:
        if row["decision"] != "Approve":
            continue
        review_path = SOURCE / "review_snapshot/reviews" / f"{row['queue_id']}.json"
        review = json.loads(review_path.read_text(encoding="utf-8"))
        image = by_id[row["source_image_id"]]
        item = by_queue[row["queue_id"]]
        if sha(review_path) != row["review_sha256"] or review["image_sha256"] != image["image_sha256"]:
            raise SystemExit(f"Approval provenance mismatch: {row['queue_id']}")
        if (sha(ROOT / image["image_reference"]) != image["image_sha256"] or
                sha(ROOT / image["corrected_label_reference"]) != image["corrected_label_sha256"]):
            raise SystemExit(f"Applied image/label hash mismatch: {row['queue_id']}")
        if review["decision"] != "Approve" or row["applied_to_new_dataset"] != "True":
            raise SystemExit(f"Approval status mismatch: {row['queue_id']}")
        rights_text = review.get("rights_evidence", "")
        group_text = review.get("final_group_id", "")
        rights_substantive = substantive(rights_text)
        group_substantive = substantive(group_text)
        # Existing manifest facts are recovered, but neither a filename hint nor a
        # source-level license claim is elevated to final human evidence.
        approved.append({
            "queue_id": row["queue_id"], "image_id": row["source_image_id"],
            "source": row["source"], "image_sha256": image["image_sha256"],
            "review_sha256": row["review_sha256"], "applied_label_sha256": image["corrected_label_sha256"],
            "archive": image["archive"], "archive_member": image["image_path_in_zip"],
            "source_split": image["original_source_split"],
            "source_group_hint": image["source_group_hint"],
            "provisional_component_id": image["provisional_component_id"],
            "component_images_in_stage7b2": component_sizes[image["provisional_component_id"]],
            "rights_text_as_saved": rights_text, "final_group_id_as_saved": group_text,
            "stage7b2_training_approved_flag": image["training_approved"],
            "rights_evidence_substantive": rights_substantive,
            "final_group_id_substantive": group_substantive,
            "stage7b3_status": "EXCLUDED_RIGHTS_AND_GROUP_UNRESOLVED",
            "stage7b3_reason": "No image-specific rights chain or defensible final independent group in saved review",
        })
    if len(approved) != 5:
        raise SystemExit("Expected five approved reviews")
    if any(row["rights_evidence_substantive"] and row["final_group_id_substantive"] for row in approved):
        raise SystemExit("Evidence changed; reassess rights and grouping before releasing a new version")
    out.mkdir(parents=True)
    write_rows(out / "approved_evidence_audit.csv", approved, list(approved[0]))
    write_rows(out / "train.csv", [], ["image_id", "image_path", "label_path", "source", "final_group_id", "image_sha256", "label_sha256"])
    write_rows(out / "val.csv", [], ["image_id", "image_path", "label_path", "source", "final_group_id", "image_sha256", "label_sha256"])
    write_rows(out / "test.csv", [], ["image_id", "image_path", "label_path", "source", "final_group_id", "image_sha256", "label_sha256"])
    payload = {
        "version": args.version, "status": "NOT_READY_FOR_TRAINING",
        "classes": CLASSES, "source_version": "stage7b2_v2",
        "source_manifest_sha256": sha(SOURCE / "source_manifest.csv"),
        "review_history_sha256": sha(SOURCE / "review_snapshot/reviews/history.jsonl"),
        "available_provisional_images": len(manifest), "approved_annotation_records": len(approved),
        "training_eligible_images_under_substantive_evidence_gate": 0,
        "train_images": 0, "val_images": 0, "test_images": 0,
        "verified_background_negatives": 0, "training_yaml_created": False,
        "gate": "Substantive, image-applicable rights evidence; final independently verified source group; complete six-class human approval",
        "note": "The three empty split manifests intentionally make this snapshot non-trainable. Existing corrected labels remain in Stage 7B.2.",
    }
    (out / "dataset_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (out / "STATUS.txt").write_text(f"{args.version.upper()} — NOT READY FOR TRAINING\n0 eligible train, validation or test images. Do not train on this version.\n", encoding="utf-8")
    print(json.dumps({"approved": len(approved), "strict_eligible": 0, "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()
