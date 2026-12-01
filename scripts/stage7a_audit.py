"""Read-only Stage 7A audit of provisional Stage 3C labels and split metadata.

Writes aggregate evidence under reports/stage7a. It does not infer object presence,
approve labels, inspect test images for model selection, or modify a dataset.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/experimental/stage3c_v1"
OUT = ROOT / "reports/stage7a"
NAMES = ("person", "helmet", "safety_vest", "backpack", "knife", "pistol")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    area = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - area
    return area / union if union else 0


def main() -> None:
    ledger = [r for r in rows(DATA / "ledger.csv") if r["status"] == "included"]
    manifest = rows(ROOT / "data/interim/stage3_candidates_v0/selection_and_conversion_manifest.csv")
    source_meta = {(r["source"], r["image_path_in_zip"]): r for r in manifest}
    by_split = Counter()
    by_source = Counter()
    dist = defaultdict(lambda: {"images": 0, "boxes": 0})
    boxes_by_class = Counter()
    images_by_class = Counter()
    no_person = Counter()
    no_person_with_ppe = Counter()
    no_person_with_knife = Counter()
    no_person_with_pistol = Counter()
    geometry = Counter()
    geometry_by_class = defaultdict(Counter)
    geometry_by_source_class = defaultdict(Counter)
    train_overlap_ids = set()
    train_large_box_ids = set()
    overlap_images = set()
    exact_duplicate_label_images = set()
    exact_hash_splits = defaultdict(set)
    group_splits = defaultdict(set)
    hint_splits = defaultdict(set)
    hashes = []
    invalid = []
    image_label_pairs = Counter()
    image_stems = {
        split: {p.stem for p in (DATA / "images" / split).iterdir() if p.is_file()}
        for split in ("train", "val", "test")
    }

    for rec in ledger:
        source, split, stem = rec["source"], rec["assigned_split"], rec["id"]
        by_split[split] += 1
        by_source[(source, split)] += 1
        exact_hash_splits[rec["image_sha256"]].add(split)
        group_splits[rec["provisional_component_id"]].add(split)
        hint_splits[rec["source_group_hint"]].add(split)
        meta = source_meta[(source, rec["image_path_in_zip"])]
        phash = meta["phash"]
        if phash:
            hashes.append((int(phash, 16), split, source, stem))
        label = DATA / "labels" / split / f"{stem}.txt"
        image_label_pairs[(stem in image_stems[split], label.is_file())] += 1
        if not label.is_file():
            invalid.append(f"missing label {split}/{stem}")
            continue
        parsed = []
        seen_lines = set()
        for line_no, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
            parts = line.split()
            canonical_line = " ".join(parts)
            if canonical_line in seen_lines:
                geometry["exact_duplicate_label_rows"] += 1
                exact_duplicate_label_images.add(stem)
            seen_lines.add(canonical_line)
            try:
                cid = int(parts[0])
                x, y, w, h = map(float, parts[1:])
                x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
                if len(parts) != 5 or cid not in range(6) or not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                    raise ValueError("invalid class or coordinates")
            except (ValueError, IndexError) as exc:
                invalid.append(f"{split}/{stem}:{line_no} {exc}")
                continue
            parsed.append((cid, (x1, y1, x2, y2)))
            key = (source, split, NAMES[cid])
            dist[key]["boxes"] += 1
            boxes_by_class[cid] += 1
            area = w * h
            for threshold, name in ((0.25, "area_ge_25pct"), (0.50, "area_ge_50pct"), (0.80, "area_ge_80pct")):
                if area >= threshold:
                    geometry[name] += 1
                    geometry_by_class[cid][name] += 1
                    geometry_by_source_class[(source, NAMES[cid])][name] += 1
                    if split == "train" and threshold == 0.80:
                        train_large_box_ids.add(stem)
            if min(x1, y1, 1 - x2, 1 - y2) < 0.00001:
                geometry["touches_image_edge"] += 1
                geometry_by_class[cid]["touches_image_edge"] += 1
        present = {cid for cid, _ in parsed}
        for cid in present:
            dist[(source, split, NAMES[cid])]["images"] += 1
            images_by_class[cid] += 1
        if 0 not in present:
            no_person[(source, split)] += 1
            if 1 in present or 2 in present:
                no_person_with_ppe[(source, split)] += 1
            if 4 in present:
                no_person_with_knife[(source, split)] += 1
            if 5 in present:
                no_person_with_pistol[(source, split)] += 1
        for (cid_a, box_a), (cid_b, box_b) in combinations(parsed, 2):
            if cid_a == cid_b and iou(box_a, box_b) >= 0.90:
                geometry["same_class_iou_ge_90_pairs"] += 1
                if box_a != box_b:
                    geometry["same_class_iou_ge_90_nonidentical_pairs"] += 1
                geometry_by_class[cid_a]["same_class_iou_ge_90_pairs"] += 1
                geometry_by_source_class[(source, NAMES[cid_a])]["same_class_iou_ge_90_pairs"] += 1
                overlap_images.add(stem)
                if split == "train":
                    train_overlap_ids.add(stem)

    # Candidate perceptual matches, not adjudicated duplicate or leakage evidence.
    # The source-derived pHash was recorded before Stage 3C splitting.
    near_pairs = Counter()
    near_pair_examples = []
    for index, (ha, sa, srca, ida) in enumerate(hashes):
        for hb, sb, srcb, idb in hashes[index + 1 :]:
            if (ha ^ hb).bit_count() <= 4:
                near_pairs["all"] += 1
                if sa != sb:
                    near_pairs["cross_split"] += 1
                    if len(near_pair_examples) < 20:
                        near_pair_examples.append({"a": ida, "b": idb, "split_a": sa, "split_b": sb, "source_a": srca, "source_b": srcb})
    distribution = [
        {"source": source, "split": split, "class_id": cid, "class_name": name,
         "positive_images": dist[(source, split, name)]["images"], "boxes": dist[(source, split, name)]["boxes"]}
        for source in sorted({r["source"] for r in ledger})
        for split in ("train", "val", "test")
        for cid, name in enumerate(NAMES)
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "class_source_split_counts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(distribution[0]))
        writer.writeheader()
        writer.writerows(distribution)
    summary = {
        "ledger_sha256": hashlib.sha256((DATA / "ledger.csv").read_bytes()).hexdigest(),
        "included_images": len(ledger), "split_images": dict(by_split),
        "source_split_images": {f"{src}/{split}": n for (src, split), n in sorted(by_source.items())},
        "class_positive_images": {name: images_by_class[cid] for cid, name in enumerate(NAMES)},
        "class_boxes": {name: boxes_by_class[cid] for cid, name in enumerate(NAMES)},
        "no_person_label_by_source_split": {f"{src}/{split}": n for (src, split), n in sorted(no_person.items())},
        "no_person_label_with_helmet_or_vest_by_source_split": {f"{src}/{split}": n for (src, split), n in sorted(no_person_with_ppe.items())},
        "no_person_label_with_knife_by_source_split": {f"{src}/{split}": n for (src, split), n in sorted(no_person_with_knife.items())},
        "no_person_label_with_pistol_by_source_split": {f"{src}/{split}": n for (src, split), n in sorted(no_person_with_pistol.items())},
        "box_geometry": dict(geometry),
        "box_geometry_by_class": {NAMES[cid]: dict(stats) for cid, stats in geometry_by_class.items()},
        "box_geometry_by_source_class": {f"{src}/{name}": dict(stats) for (src, name), stats in sorted(geometry_by_source_class.items())},
        "same_class_iou_ge_90_affected_images": len(overlap_images),
        "exact_duplicate_label_affected_images": len(exact_duplicate_label_images),
        "train_same_class_iou_ge_90_affected_images": len(train_overlap_ids),
        "train_same_class_iou_ge_90_example_ids": sorted(train_overlap_ids)[:12],
        "train_area_ge_80pct_affected_images": len(train_large_box_ids),
        "train_area_ge_80pct_example_ids": sorted(train_large_box_ids)[:12],
        "image_label_pair_presence": {str(pair): n for pair, n in image_label_pairs.items()},
        "invalid_label_lines": invalid[:20], "invalid_label_line_count": len(invalid),
        "exact_hash_duplicate_extra_images": len(ledger) - len(exact_hash_splits),
        "cross_split_exact_hash_groups": sum(len(s) > 1 for s in exact_hash_splits.values()),
        "cross_split_component_groups": sum(len(s) > 1 for s in group_splits.values()),
        "cross_split_source_group_hints": sum(len(s) > 1 for s in hint_splits.values()),
        "phash_le_4_candidate_pairs": dict(near_pairs),
        "phash_cross_split_examples_unverified": near_pair_examples,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("phash_cross_split_examples_unverified", "box_geometry_by_class", "box_geometry_by_source_class")}, indent=2))


if __name__ == "__main__":
    main()
