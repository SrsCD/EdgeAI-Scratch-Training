"""Build an isolated Stage 7B label repair and focused human-review queue.

Only identical label rows are removed. Source images/labels, review decisions,
checkpoints, and historical evaluation files are read-only. No training YAML is
created because six-class review and independent validation are incomplete.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/experimental/stage3c_v1"
OLD_REVIEW = ROOT / "data/experimental/stage5c_v1/review_queue"
TRIAGE = ROOT / "data/experimental/stage5c_v1/training_audit_72.csv"
SUGGESTIONS = ROOT / "reports/stage7b/person_suggestions_72.csv"
SUGGESTION_META = ROOT / "reports/stage7b/person_suggestions_provenance.json"
BASE = ROOT / "data/experimental"
OUT = BASE / "stage7b_v1"
NAMES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")
MISSING_PERSON_SOURCES = {"construction_ppe_roboflow", "backpack_roboflow", "knife_source", "pistols_roboflow"}
HOLD_IDS = {"f74370649bf23e45af01": "P5CT1", "e4a11c4fcafff67184c3": "P5CT2"}
CARTOON_CANDIDATE = "8f0d309476055aec8cc0"  # Visually seen in old training contact sheet; still pending review.


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, entries: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(entries)


def boxes(path: Path) -> list[dict]:
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cid, cx, cy, w, h = line.split()
        result.append({"class_id": int(cid), "cx": float(cx), "cy": float(cy), "w": float(w), "h": float(h)})
    return result


@lru_cache(maxsize=3)
def image_index(split: str) -> dict[str, Path]:
    directory = SOURCE / "images" / split
    indexed = {}
    for path in directory.iterdir():
        if path.is_file():
            if path.stem in indexed:
                raise ValueError(f"Duplicate source image stem: {split}/{path.stem}")
            indexed[path.stem] = path
    return indexed


def image_path(record: dict[str, str]) -> Path:
    path = image_index(record["assigned_split"]).get(record["id"])
    if path is None:
        raise ValueError(f"Expected one source image: {record['id']}")
    return path


def label_counts(path: Path) -> tuple[Counter, set[int]]:
    classes = [int(line.split()[0]) for line in path.read_text(encoding="utf-8").splitlines()]
    if not classes or any(cid not in range(6) for cid in classes):
        raise ValueError(f"Invalid or empty label: {path}")
    return Counter(classes), set(classes)


def categories(rec: dict[str, str], label: Path, duplicate_count: int) -> list[str]:
    source = rec["source"]
    classes = {int(line.split()[0]) for line in label.read_text(encoding="utf-8").splitlines()}
    found = []
    if source in MISSING_PERSON_SOURCES and 0 not in classes:
        found.append("missing_person_candidate")
    if source in {"knife_source", "pistols_roboflow"}:
        found.append("weapon_identity_or_extent")
    if source in {"construction_ppe_roboflow", "construction_site_safety"}:
        found.append("helmet_vest_consistency")
    if source != "construction_site_safety":
        found.append("cooccurring_target_completeness")
    if duplicate_count:
        found.append("corrected_exact_duplicate_helmet_rows")
    if rec["id"] == CARTOON_CANDIDATE:
        found.append("visually_observed_cartoon_candidate_exclude_after_review")
    return found


def make_sheet(path: Path, selected: list[dict], records: dict[str, dict], suggestion_by_id: dict[str, list[dict]]) -> None:
    width, height = 1260, 1050
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 8), "STAGE 7B FIRST 12 — UNREVIEWED; red=original source boxes; amber=model suggestions", fill="#8b1d1d")
    for index, candidate in enumerate(selected):
        rec = records[candidate["id"]]
        with Image.open(image_path(rec)) as original:
            image = original.convert("RGB")
        image.thumbnail((300, 245))
        x, y = (index % 4) * 315 + 8, (index // 4) * 340 + 35
        sheet.paste(image, (x, y))
        for b in boxes(SOURCE / "labels/train" / f"{rec['id']}.txt"):
            bx1 = x + (b["cx"] - b["w"] / 2) * image.width
            by1 = y + (b["cy"] - b["h"] / 2) * image.height
            bx2 = x + (b["cx"] + b["w"] / 2) * image.width
            by2 = y + (b["cy"] + b["h"] / 2) * image.height
            draw.rectangle((bx1, by1, bx2, by2), outline="#d92323", width=2)
        for suggestion in suggestion_by_id.get(rec["id"], [])[:1]:
            cx, cy, bw, bh = (float(suggestion[k]) for k in ("cx", "cy", "w", "h"))
            draw.rectangle((x + (cx-bw/2)*image.width, y + (cy-bh/2)*image.height,
                            x + (cx+bw/2)*image.width, y + (cy+bh/2)*image.height), outline="#ec9b00", width=2)
        draw.text((x, y + 250), f"{candidate['queue_id']}  {candidate['source'].replace('_roboflow', '')}", fill="#151515")
        draw.text((x, y + 268), rec["id"] + "  " + candidate["primary_reason"], fill="#151515")
        draw.text((x, y + 286), f"model person: {candidate['max_model_person_confidence'] or 'none'} (unverified)", fill="#9a5100")
        draw.text((x, y + 305), "HOLD draft" if rec["id"] in HOLD_IDS else "No human approval", fill="#9b1d1d")
    sheet.save(path, quality=90)


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite versioned dataset or reviews: {OUT}")
    if not SUGGESTIONS.is_file() or not SUGGESTION_META.is_file():
        raise SystemExit("Run scripts/stage7b_person_candidates.py first")
    triage = read_csv(TRIAGE)
    if len(triage) != 72 or len({r["id"] for r in triage}) != 72:
        raise SystemExit("Expected 72 unique Stage 5C training candidates")
    ledger = [r for r in read_csv(SOURCE / "ledger.csv") if r["status"] == "included"]
    if len(ledger) != 7680:
        raise SystemExit("Unexpected Stage 3C ledger size")
    records = {r["id"]: r for r in ledger}
    if len(records) != len(ledger):
        raise SystemExit("Nonunique source IDs")
    if any(records[r["id"]]["assigned_split"] != "train" or records[r["id"]]["image_sha256"] != r["image_sha256"] for r in triage):
        raise SystemExit("Triage includes a non-train or mismatched source image")
    suggestion_meta = json.loads(SUGGESTION_META.read_text(encoding="utf-8"))
    if suggestion_meta["source_manifest_sha256"] != digest(TRIAGE) or suggestion_meta["checkpoint_sha256"] != digest(ROOT / suggestion_meta["checkpoint"]):
        raise SystemExit("Prediction provenance differs from current sources")
    suggestion_by_id = defaultdict(list)
    for row in read_csv(SUGGESTIONS):
        if row["id"] not in records or records[row["id"]]["assigned_split"] != "train":
            raise SystemExit("Suggestion targets non-training image")
        suggestion_by_id[row["id"]].append(row)

    # Build in an isolated temporary directory and publish by atomic rename only after checks.
    with tempfile.TemporaryDirectory(prefix="stage7b_build_", dir=BASE) as temp_name:
        temp = Path(temp_name)
        correction_rows, manifest, distribution = [], [], defaultdict(Counter)
        duplicate_by_id = Counter()
        hash_splits, group_splits = defaultdict(set), defaultdict(set)
        for rec in ledger:
            split, stem = rec["assigned_split"], rec["id"]
            source_label = SOURCE / "labels" / split / f"{stem}.txt"
            dest_label = temp / "labels" / split / f"{stem}.txt"
            dest_label.parent.mkdir(parents=True, exist_ok=True)
            original_lines = source_label.read_text(encoding="utf-8").splitlines()
            seen = {}
            kept = []
            for line_no, line in enumerate(original_lines, 1):
                fields = line.split()
                if len(fields) != 5 or int(fields[0]) not in range(6):
                    raise SystemExit(f"Invalid source label: {split}/{stem}:{line_no}")
                key = " ".join(fields)
                if key in seen:
                    if int(fields[0]) != 1 or rec["source"] != "construction_ppe_roboflow":
                        raise SystemExit(f"Unexpected duplicate class/source: {split}/{stem}:{line_no}")
                    duplicate_by_id[stem] += 1
                    correction_rows.append({
                        "id": stem, "split": split, "source": rec["source"],
                        "source_group": rec["source_group_hint"], "component_id": rec["provisional_component_id"],
                        "original_label_sha256": digest(source_label), "source_line_removed": line_no,
                        "source_line_kept": seen[key], "class_id": 1, "removed_row": key,
                        "change": "remove_exact_redundant_helmet_row", "basis": "same image and identical class/coordinates",
                        "review_status": "confirmed_mechanical_correction", "new_label_sha256": "",
                    })
                else:
                    seen[key] = line_no
                    kept.append(line)
            dest_label.write_text("\n".join(kept) + "\n", encoding="utf-8")
            before_boxes, before_present = label_counts(source_label)
            after_boxes, after_present = label_counts(dest_label)
            if before_present != after_present or any(before_boxes[cid] - after_boxes[cid] != (duplicate_by_id[stem] if cid == 1 else 0) for cid in range(6)):
                raise SystemExit(f"Unexpected label delta: {split}/{stem}")
            for cid in range(6):
                distribution[(split, rec["source"], cid)]["images_before"] += cid in before_present
                distribution[(split, rec["source"], cid)]["images_after"] += cid in after_present
                distribution[(split, rec["source"], cid)]["boxes_before"] += before_boxes[cid]
                distribution[(split, rec["source"], cid)]["boxes_after"] += after_boxes[cid]
            new_hash = digest(dest_label)
            for change in correction_rows[-duplicate_by_id[stem]:] if duplicate_by_id[stem] else []:
                if change["id"] == stem:
                    change["new_label_sha256"] = new_hash
            image = image_path(rec)
            hash_splits[rec["image_sha256"]].add(split)
            group_splits[rec["provisional_component_id"]].add(split)
            manifest.append({
                "id": stem, "split": split, "source": rec["source"], "archive": rec["archive"],
                "image_path_in_zip": rec["image_path_in_zip"], "image_sha256": rec["image_sha256"],
                "image_reference": image.relative_to(ROOT).as_posix(),
                "original_label_reference": source_label.relative_to(ROOT).as_posix(),
                "original_label_sha256": digest(source_label),
                "corrected_label_reference": (OUT / "labels" / split / f"{stem}.txt").relative_to(ROOT).as_posix(),
                "corrected_label_sha256": new_hash,
                "duplicate_helmet_rows_removed": duplicate_by_id[stem],
                "source_group_hint": rec["source_group_hint"],
                "provisional_component_id": rec["provisional_component_id"],
                "original_source_split": rec["original_source_split"],
                "annotation_completeness": "unverified_six_class", "rights_status": rec["rights_status"],
                "human_review": "No", "training_approved": "No",
            })
        if len(correction_rows) != 244 or len(duplicate_by_id) != 153:
            raise SystemExit(f"Duplicate total differs from Stage 7A: {len(correction_rows)} rows/{len(duplicate_by_id)} images")
        if any(len(s) > 1 for s in hash_splits.values()) or any(len(s) > 1 for s in group_splits.values()):
            raise SystemExit("Cross-split exact hash or provisional group")
        source_fields = list(manifest[0])
        write_csv(temp / "source_manifest.csv", manifest, source_fields)
        write_csv(temp / "correction_ledger.csv", correction_rows, list(correction_rows[0]))
        dist_rows = [
            {"split": split, "source": source, "class_id": cid, "class_name": NAMES[cid], **distribution[(split, source, cid)]}
            for source in sorted({r["source"] for r in ledger})
            for split in ("train", "val", "test")
            for cid in range(6)
        ]
        write_csv(temp / "class_distribution_before_after.csv", dist_rows,
                  ["split", "source", "class_id", "class_name", "images_before", "images_after", "boxes_before", "boxes_after"])

        # Full train-only risk inventory. No score or absent prediction certifies presence/absence.
        risk_rows = []
        for row in manifest:
            if row["split"] != "train" or row["source"] not in MISSING_PERSON_SOURCES:
                continue
            stem = row["id"]
            risk_rows.append({
                "id": stem, "source": row["source"], "source_group": row["source_group_hint"],
                "component_id": row["provisional_component_id"], "image_reference": row["image_reference"],
                "image_sha256": row["image_sha256"],
                "source_taxonomy": "person_class_absent", "suspected_person_count": "unknown",
                "triage_72": "Yes" if stem in {r["id"] for r in triage} else "No",
                "model_checked": "Yes" if stem in {r["id"] for r in triage} else "No",
                "max_model_person_confidence": max((float(x["confidence"]) for x in suggestion_by_id[stem]), default=0),
                "status": "UNVERIFIED_REVIEW_CANDIDATE",
            })
        if len(risk_rows) != 5098:
            raise SystemExit(f"Expected 5,098 train person-risk rows, got {len(risk_rows)}")
        write_csv(temp / "train_person_risk.csv", risk_rows, list(risk_rows[0]))

        triage_rows = []
        for r in triage:
            rec = records[r["id"]]
            stem = r["id"]
            label = SOURCE / "labels/train" / f"{stem}.txt"
            flags = categories(rec, label, duplicate_by_id[stem])
            model_score = max((float(x["confidence"]) for x in suggestion_by_id[stem]), default=0)
            # Scoring ranks a small review queue; it does not certify a label.
            score = int(r["triage_score"]) + (12 if stem in HOLD_IDS else 0) + (10 if stem == CARTOON_CANDIDATE else 0)
            score += (4 if duplicate_by_id[stem] else 0) + (4 if model_score >= 0.04 and rec["source"] in MISSING_PERSON_SOURCES else 0)
            triage_rows.append({
                "id": stem, "source": rec["source"], "source_group": rec["source_group_hint"],
                "component_id": rec["provisional_component_id"], "original_rank": r["rank"],
                "priority_score": score, "categories": ";".join(flags),
                "max_model_person_confidence": f"{model_score:.8f}" if model_score else "",
                "model_suggestion_count": len(suggestion_by_id[stem]),
                "draft_person_boxes_from_hold": 1 if stem == "f74370649bf23e45af01" else 2 if stem == "e4a11c4fcafff67184c3" else 0,
                "review_decision": "Hold" if stem in HOLD_IDS else "Pending",
                "recommended_action": "recheck_saved_hold_drafts_and_all_six_classes" if stem in HOLD_IDS else
                    "inspect_cartoon_and_reject_if_confirmed" if stem == CARTOON_CANDIDATE else
                    "inspect_entire_image_all_six_classes_and_source_identity",
                "primary_reason": "resolve_Hold_person_draft" if stem in HOLD_IDS else
                    "cartoon_pistol_candidate" if stem == CARTOON_CANDIDATE else flags[0],
                "priority_queue": "No", "queue_id": "",
            })
        # Reserve 12 first-pass slots across all source domains, with both existing Hold records.
        quotas = {"construction_ppe_roboflow": 5, "construction_site_safety": 2, "knife_source": 2,
                  "pistols_roboflow": 2, "backpack_roboflow": 1}
        chosen = [next(x for x in triage_rows if x["id"] == stem) for stem in HOLD_IDS]
        chosen.append(next(x for x in triage_rows if x["id"] == CARTOON_CANDIDATE))
        for source, quota in quotas.items():
            candidates = [x for x in triage_rows if x["source"] == source and x not in chosen]
            candidates.sort(key=lambda x: (-x["priority_score"], int(x["original_rank"])))
            chosen.extend(candidates[:quota - sum(x["source"] == source for x in chosen)])
        if len(chosen) != 12 or len({x["id"] for x in chosen}) != 12:
            raise SystemExit("Priority queue selection failed")
        # Put Hold records and the confirmed cartoon review candidate first.
        chosen.sort(key=lambda x: (0 if x["id"] in HOLD_IDS else 1 if x["id"] == CARTOON_CANDIDATE else 2,
                                   -x["priority_score"], int(x["original_rank"])))
        for index, item in enumerate(chosen, 1):
            item["priority_queue"] = "Yes"
            item["queue_id"] = HOLD_IDS.get(item["id"], f"P7B{index:02d}")
        write_csv(temp / "pending_review_72.csv", triage_rows, list(triage_rows[0]))
        shutil.copy2(SUGGESTIONS, temp / "model_person_suggestions_UNVERIFIED.csv")
        shutil.copy2(SUGGESTION_META, temp / "model_person_suggestions_provenance.json")

        queue_base = temp / "review_queue"
        (queue_base / "assets").mkdir(parents=True)
        (queue_base / "reviews").mkdir()
        old_queue = {x["id"]: x for x in json.loads((OLD_REVIEW / "queue.json").read_text(encoding="utf-8"))["items"]}
        queue_items = []
        for candidate in chosen:
            rec = records[candidate["id"]]
            queue_id = candidate["queue_id"]
            source_image = image_path(rec)
            asset = queue_base / "assets" / f"{queue_id}.jpg"
            shutil.copy2(source_image, asset)
            if digest(asset) != rec["image_sha256"]:
                raise SystemExit(f"Queue image hash mismatch: {queue_id}")
            corrected = temp / "labels/train" / f"{rec['id']}.txt"
            original_boxes = boxes(corrected)
            provisional_boxes = original_boxes
            if rec["id"] in HOLD_IDS:
                prior_id = HOLD_IDS[rec["id"]]
                prior_record = OLD_REVIEW / "reviews" / f"{prior_id}.json"
                saved = json.loads(prior_record.read_text(encoding="utf-8"))
                if saved["decision"] != "Hold" or saved["image_sha256"] != rec["image_sha256"]:
                    raise SystemExit(f"Hold record mismatch: {prior_id}")
                shutil.copy2(prior_record, queue_base / "reviews" / f"{prior_id}.json")
                provisional_boxes = saved["boxes"]
            queue_items.append({
                "id": queue_id, "source": rec["source"], "source_image_id": rec["id"],
                "asset_path": f"assets/{queue_id}.jpg", "image_sha256": rec["image_sha256"],
                "source_group_hint": rec["source_group_hint"], "component_id": rec["provisional_component_id"],
                "archive": rec["archive"], "image_path_in_zip": rec["image_path_in_zip"],
                "source_split": rec["original_source_split"], "assigned_split": "train",
                "source_license_claim": "Source-level claim only; underlying image rights unverified.", "source_url": "#",
                "original_label_sha256": digest(SOURCE / "labels/train" / f"{rec['id']}.txt"),
                "corrected_label_sha256": digest(corrected),
                "original_boxes": original_boxes, "provisional_boxes": provisional_boxes,
                "review_flags": candidate["categories"] + ";" + candidate["recommended_action"] +
                    ";MODEL_SUGGESTIONS_ARE_NOT_LABELS;see model_person_suggestions_UNVERIFIED.csv" +
                    (";IMPORTED_HOLD_BOXES_INCLUDE_DUPLICATE_HELMETS_REMOVE_BEFORE_APPROVAL" if queue_id == "P5CT1" else ""),
                "decision": "Hold" if rec["id"] in HOLD_IDS else "Pending",
            })
        old_history = OLD_REVIEW / "reviews/history.jsonl"
        with (queue_base / "reviews/history.jsonl").open("w", encoding="utf-8") as stream:
            for line in old_history.read_text(encoding="utf-8").splitlines():
                if json.loads(line).get("id") in HOLD_IDS.values():
                    stream.write(line + "\n")
        (queue_base / "queue.json").write_text(json.dumps({
            "version": "stage7b_v1_priority_12", "title": "Stage 7B · six-class review",
            "warning": "Corrected duplicate-only baseline; person/weapon suggestions unverified. Two imported records remain Hold.",
            "items": queue_items,
        }, indent=2) + "\n", encoding="utf-8")
        make_sheet(queue_base / "priority_contact_sheet.jpg", chosen, records, suggestion_by_id)
        write_csv(queue_base / "queue.csv", chosen, list(chosen[0]))

        split_images = Counter(r["split"] for r in manifest)
        removal_by_split = Counter(r["split"] for r in correction_rows)
        status = {
            "version": "stage7b_v1", "status": "NOT_READY_FOR_TRAINING", "classes": list(NAMES),
            "source_dataset": SOURCE.relative_to(ROOT).as_posix(), "source_ledger_sha256": digest(SOURCE / "ledger.csv"),
            "source_triage_sha256": digest(TRIAGE), "split_images": dict(split_images),
            "images_stored": "references to unchanged Stage 3C image files; priority queue assets copied",
            "label_files_copied": len(manifest), "exact_duplicate_helmet_rows_removed": len(correction_rows),
            "duplicate_affected_images": len(duplicate_by_id), "removed_by_split": dict(removal_by_split),
            "person_risk_train_images": len(risk_rows), "model_suggestions": len(read_csv(SUGGESTIONS)),
            "pending_training_review_candidates": len(triage_rows), "priority_queue_images": len(chosen),
            "imported_hold_records": 2, "human_approved_new_annotations": 0,
            "accepted_person_additions": 0, "verified_negative_images": 0,
            "provisional_group_cross_split": 0, "exact_hash_cross_split": 0,
            "test_not_used_for_model_candidate_detection": True,
            "test_not_used_for_training_selection": True, "test_protocol": "new label version; old Stage 4B results unchanged",
            "training_yaml_created": False,
        }
        (temp / "dataset_manifest.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        (temp / "STATUS.txt").write_text(
            "STAGE 7B V1 — NOT READY FOR TRAINING\n"
            "Only 244 exact duplicate helmet rows were removed in copied labels. All six-class labels remain provisional.\n"
            "No person proposals or Hold boxes were promoted. No reviewed negatives or independent CCTV validation exist.\n"
            "Image paths are references to unchanged Stage 3C images; no training data YAML exists.\n",
            encoding="utf-8",
        )
        temp.rename(OUT)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
