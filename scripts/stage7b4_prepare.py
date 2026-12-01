"""Build a fixed 580-image review batch from existing ZIPs, without approval."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/experimental/stage7b4_real_scene_v1"
LEDGER = ROOT / "data/experimental/stage3c_v1/ledger.csv"
NEW = ROOT / "reports/stage2e_unified/per_image_audit_ledger.csv"
OLD = ROOT / "reports/stage2d_manual/per_image_audit_ledger.csv"
ARCHIVES = ROOT / "data/raw/manual_imports"
RIGHTS = ROOT / "data/interim/stage3b_review_v1/source_rights_register.csv"
CLASSES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")
MAPPING = {
    "construction_site_safety": {8: 0, 2: 1, 11: 2},
    "knife_source": {0: 4}, "pistols_roboflow": {0: 5},
    "backpack_roboflow": {0: 3}, "ultralytics_construction_ppe": {5: 0, 0: 1, 2: 2},
}
TARGET = {"construction_site_safety": 150, "ultralytics_construction_ppe": 100,
          "knife_source": 100, "pistols_roboflow": 100, "backpack_roboflow": 100}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def box_rows(raw: bytes, mapping: dict[int, int]) -> tuple[list[dict], int, int]:
    boxes, ignored, bad = [], 0, 0
    for line in raw.decode("utf-8-sig").splitlines():
        p = line.split()
        if len(p) != 5:
            bad += 1
            continue
        try:
            original = int(p[0])
            cx, cy, w, h = map(float, p[1:])
            valid = 0 <= cx-w/2 < cx+w/2 <= 1 and 0 <= cy-h/2 < cy+h/2 <= 1
        except ValueError:
            bad += 1
            continue
        if not valid:
            bad += 1
        elif original in mapping:
            boxes.append({"class_id": mapping[original], "cx": cx, "cy": cy, "w": w, "h": h})
        else:
            ignored += 1
    if len({(b["class_id"], b["cx"], b["cy"], b["w"], b["h"]) for b in boxes}) != len(boxes):
        bad += 1
    return boxes, ignored, bad


def choose(rows: list[dict], count: int) -> list[dict]:
    # Prefer different provisional groups. This is triage, never final split evidence.
    selected, seen = [], set()
    for row in sorted(rows, key=lambda r: r["rank"], reverse=True):
        group = row["group_hint"]
        if group not in seen:
            selected.append(row)
            seen.add(group)
        if len(selected) == count:
            return selected
    for row in sorted(rows, key=lambda r: r["rank"], reverse=True):
        if row not in selected:
            selected.append(row)
        if len(selected) == count:
            return selected
    raise RuntimeError(f"Only {len(selected)} of {count} selectable")


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite {OUT}")
    eligible_hashes = {r["image_sha256"] for r in csv_rows(LEDGER) if r["status"] == "included"}
    source_rows = csv_rows(NEW) + csv_rows(OLD)
    pools: dict[str, list[dict]] = {name: [] for name in TARGET}
    negative_pool = []
    for row in source_rows:
        source = row["source"]
        if source == "construction_site_safety" and int(row["box_count"]) == 0 and row.get("issues") == "empty_label":
            negative_pool.append({"source": source, "archive": row["archive"],
                "image_member": row["image_path_in_zip"], "label_member": row["label_path_in_zip"],
                "source_split": row["split"], "image_sha256": row["image_sha256"],
                "group_hint": row["source_group"], "component_id": "", "phash": row["phash"],
                "near_pairs": int(row.get("near_duplicate_candidate_count") or 0),
                "rank": -int(row.get("near_duplicate_candidate_count") or 0),
                "real_scene_status": "unverified_visual", "negative_candidate": True})
        if source not in pools or source == "ultralytics_construction_ppe" or row["image_sha256"] not in eligible_hashes:
            continue
        counts = json.loads(row["source_class_counts"])
        if source == "construction_site_safety":
            person = counts.get("Person", 0)
            ppe = counts.get("Hardhat", 0) + counts.get("Safety Vest", 0)
            if not person or not ppe:
                continue
            score = 200 + 10 * min(person, 5) + 8 * min(ppe, 5)
        else:
            # Multi-gun/product catalogues are common in these exports; prefer
            # single-object frames as a more useful starting review batch.
            score = 20 - 5 * max(0, int(row["box_count"]) - 1)
        aspect = int(row["width"]) / max(1, int(row["height"]))
        score += 4 if 1.15 <= aspect <= 2.2 else 0
        score -= min(30, 3 * int(row.get("near_duplicate_candidate_count") or 0))
        if row.get("issues"):
            score -= 30
        score += int(hashlib.sha256(row["image_sha256"].encode()).hexdigest()[:6], 16) / 0xFFFFFF
        pools[source].append({"source": source, "archive": row["archive"],
            "image_member": row["image_path_in_zip"], "label_member": row["label_path_in_zip"],
            "source_split": row["split"], "image_sha256": row["image_sha256"],
            "group_hint": row["source_group"], "component_id": "", "phash": row["phash"],
            "near_pairs": int(row.get("near_duplicate_candidate_count") or 0), "rank": score,
            "real_scene_status": "unverified_visual"})

    ultra_archive = ROOT / "data/raw/stage2b_v1/construction-ppe.zip"
    with zipfile.ZipFile(ultra_archive) as z:
        for member in z.namelist():
            if not re.fullmatch(r"construction-ppe/images/(train|val)/source-[^/]+\.jpg", member):
                continue
            label = member.replace("/images/", "/labels/").removesuffix(".jpg") + ".txt"
            if label not in z.namelist():
                continue
            raw = z.read(label)
            _, _, bad = box_rows(raw, MAPPING["ultralytics_construction_ppe"])
            if bad:
                continue
            counts = Counter(int(line.split()[0]) for line in raw.decode().splitlines() if line.strip())
            if not counts[5] or not (counts[0] or counts[2]):
                continue
            image = z.read(member)
            score = 200 + min(counts[5], 5) * 10 + min(counts[0] + counts[2], 5) * 8
            score += int(hashlib.sha256(member.encode()).hexdigest()[:6], 16) / 0xFFFFFF
            name = Path(member).stem
            pools["ultralytics_construction_ppe"].append({"source": "ultralytics_construction_ppe",
                "archive": "construction-ppe.zip", "image_member": member, "label_member": label,
                "source_split": member.split("/")[2], "image_sha256": digest(image),
                "group_hint": f"ultralytics_construction_ppe:{name}", "component_id": "",
                "phash": "", "near_pairs": 0, "rank": score,
                "real_scene_status": "publisher_mixes_real_and_generated_unresolved"})

    picked = [r for name, target in TARGET.items() for r in choose(pools[name], target)]
    used_hints = {r["group_hint"] for r in picked}
    negative_pool = [r for r in negative_pool if r["group_hint"] not in used_hints]
    picked += choose(negative_pool, 30)
    OUT.mkdir(parents=True)
    (OUT / "assets").mkdir()
    (OUT / "reviews").mkdir()
    (OUT / "labels_candidate").mkdir()
    rights = {r["source"]: r for r in csv_rows(RIGHTS)}
    queue, manifest = [], []
    archive_handles: dict[str, zipfile.ZipFile] = {}
    try:
        for index, row in enumerate(picked, 1):
            archive_path = (ultra_archive if row["source"] == "ultralytics_construction_ppe"
                            else ARCHIVES / row["archive"])
            key = str(archive_path)
            if key not in archive_handles:
                archive_handles[key] = zipfile.ZipFile(archive_path)
            z = archive_handles[key]
            image_data, label_data = z.read(row["image_member"]), z.read(row["label_member"])
            if digest(image_data) != row["image_sha256"]:
                raise RuntimeError(f"Image hash changed: {row['image_member']}")
            with Image.open(io.BytesIO(image_data)) as im:
                width, height = im.size
                im.verify()
            boxes, ignored, bad = box_rows(label_data, MAPPING[row["source"]])
            if bad or (not boxes and not row.get("negative_candidate")):
                raise RuntimeError(f"Invalid selected annotation: {row['image_member']} ({bad} bad)")
            item_id = f"B4-{index:04d}"
            asset = f"assets/{item_id}.jpg"
            (OUT / asset).write_bytes(image_data)
            label_text = "".join(f"{b['class_id']} {b['cx']:.10f} {b['cy']:.10f} {b['w']:.10f} {b['h']:.10f}\n" for b in boxes)
            candidate_label_path = OUT / "labels_candidate" / f"{item_id}.txt"
            candidate_label_path.write_text(label_text, encoding="utf-8")
            claim = rights.get(row["source"], {}).get("archive_claim", "Publisher CC BY 4.0 claim")
            risk = ("Empty source label is NOT a verified negative. Inspect the entire frame for all six targets."
                    if row.get("negative_candidate") else
                    "Check every visible person and co-occurring target; source has only one target class"
                    if row["source"] in {"knife_source", "pistols_roboflow", "backpack_roboflow"}
                    else "Check person/PPE completeness; backpack, knife and pistol outside source taxonomy")
            item = {"id": item_id, "source": row["source"], "archive": row["archive"],
                "image_path_in_zip": row["image_member"], "label_path_in_zip": row["label_member"],
                "image_sha256": row["image_sha256"], "original_label_sha256": digest(label_data),
                "asset_path": asset, "width": width, "height": height,
                "source_split": row["source_split"], "source_group_hint": row["group_hint"],
                "provisional_component_id": row["component_id"], "phash": row["phash"],
                "near_duplicate_candidates": row["near_pairs"], "source_license_claim": claim,
                "real_scene_status": row["real_scene_status"], "review_flags": risk,
                "missing_box_candidates": risk, "non_target_source_boxes": ignored,
                "negative_candidate": bool(row.get("negative_candidate")),
                "provisional_boxes": boxes}
            queue.append(item)
            manifest.append({"id": item_id, "source": row["source"], "archive": row["archive"],
                "archive_member": row["image_member"], "original_label_member": row["label_member"],
                "image_sha256": row["image_sha256"], "original_label_sha256": digest(label_data),
                "candidate_label_sha256": digest(candidate_label_path.read_bytes()), "source_split": row["source_split"],
                "source_group_hint": row["group_hint"], "near_duplicate_candidates": row["near_pairs"],
                "real_scene_status": row["real_scene_status"], "source_license_claim": claim,
                "negative_candidate": bool(row.get("negative_candidate")),
                "candidate_boxes": len(boxes), "person_boxes": sum(b["class_id"] == 0 for b in boxes),
                "helmet_boxes": sum(b["class_id"] == 1 for b in boxes),
                "safety_vest_boxes": sum(b["class_id"] == 2 for b in boxes),
                "backpack_boxes": sum(b["class_id"] == 3 for b in boxes),
                "knife_boxes": sum(b["class_id"] == 4 for b in boxes),
                "pistol_boxes": sum(b["class_id"] == 5 for b in boxes),
                "decision": "Pending", "training_eligible": "No", "redistribution_eligible": "No",
                "exclusion_reason": "Six-class, real-scene, rights and final-group review pending"})
    finally:
        for z in archive_handles.values():
            z.close()
    write_csv(OUT / "candidate_manifest.csv", manifest, list(manifest[0]))
    (OUT / "queue.json").write_text(json.dumps({"version": "stage7b4_real_scene_v1",
        "title": "Stage 7B.4 · real-scene batch review", "classes": list(CLASSES), "items": queue}, indent=2) + "\n", encoding="utf-8")
    (OUT / "reviews/history.jsonl").write_text("", encoding="utf-8")
    (OUT / "STATUS.txt").write_text("STAGE 7B.4 CANDIDATE RELEASE — NOT READY FOR TRAINING\nAll candidates require human six-class and rights/group review.\n", encoding="utf-8")
    (OUT / "batch_summary.json").write_text(json.dumps({"images": len(picked),
        "sources": dict(Counter(r["source"] for r in picked)), "approved": 0,
        "unverified_negative_candidates": 30, "verified_negative": 0,
        "pretrained_training_weights_used": False}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"images": len(picked), "sources": dict(Counter(r["source"] for r in picked)), "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
