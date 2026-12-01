# Stage 7B — versioned dataset repair report

**28 November 2026. Implementation complete; training blocked.** Work remains on `improvement/stage7-accuracy`. The fixed class map is `0 person, 1 helmet, 2 safety_vest, 3 backpack, 4 knife, 5 pistol`. Stage 3C source images/labels, the scratch checkpoint, Stage 4B evaluation and confusion matrices, Stage 5G webcam, Stage 5H SQLite, and the pretrained Model A project were not modified. No dataset was downloaded and no training ran.

## What was built

The local [Stage 7B v1 dataset](../data/experimental/stage7b_v1) has a `NOT_READY_FOR_TRAINING` marker. It contains **7,680 copied label files** and a [source manifest](../data/experimental/stage7b_v1/source_manifest.csv) with read-only references to unchanged Stage 3C images, original/new label hashes, source archive/member, original source split, provisional component, source-group hint, and explicit `training_approved=No`. Images are referenced rather than copied into a YOLO-ready tree; the 12 review assets are copies for the UI. There is **no Stage 7B training data YAML**.

Repository `.gitignore` keeps `data/experimental` local, as it did for Stage 3C. The reports and scripts are branch files; the corrected dataset and reviewer records are local artifacts that must be preserved with the workspace or deliberately packaged under a later approved data-distribution process.

The [correction ledger](../data/experimental/stage7b_v1/correction_ledger.csv) records every removed line, the identical earlier line in the same image, original/new label hashes, class, split, and source group. The [before/after distribution](../data/experimental/stage7b_v1/class_distribution_before_after.csv), [5,098-row train person-risk inventory](../data/experimental/stage7b_v1/train_person_risk.csv), [72-row pending-review ledger](../data/experimental/stage7b_v1/pending_review_72.csv), [unverified model suggestions](../data/experimental/stage7b_v1/model_person_suggestions_UNVERIFIED.csv), and [12-item review queue](../data/experimental/stage7b_v1/review_queue/queue.json) keep corrected labels separate from uncertain candidates. The [dataset manifest](../data/experimental/stage7b_v1/dataset_manifest.json) records hashes, counts, split safeguards, and readiness status.

## Confirmed mechanical correction

**244 redundant helmet rows were removed from 153 image labels** in this separate version: **155 train, 48 validation, 41 test**. The builder removes a row only when the *same image* already contains the same class ID and identical normalized coordinates; it refuses an unexpected class or source. All removed rows came from Construction PPE. For example, source member `train/labels/r236_jpg.rf.17fb2ed98bbe5a32f0a93dff7bc13a5c.txt` labels identical helmet geometry as source IDs `Helmet` (0) and `hardhat` (1); the old provisional mapping turns both into target ID 1. The new copy keeps one target row. It does not remove merely overlapping boxes. No person or weapon box was inserted or deleted.

| Split | Images | Person images / boxes | Helmet images / boxes, before → after | Safety vest images / boxes | Backpack images / boxes | Knife images / boxes | Pistol images / boxes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 5,417 | 318 / 649 | 979 / 1,555 → 979 / 1,400 | 988 / 1,571 | 673 / 702 | 749 / 749 | 2,078 / 2,432 |
| Validation | 790 | 44 / 87 | 129 / 231 → 129 / 183 | 174 / 300 | 91 / 93 | 82 / 82 | 324 / 364 |
| Test | 1,473 | 80 / 156 | 278 / 448 → 278 / 407 | 302 / 483 | 198 / 215 | 149 / 149 | 557 / 623 |
| **All** | **7,680** | **442 / 892** | **1,386 / 2,234 → 1,386 / 1,990** | **1,464 / 2,354** | **962 / 1,010** | **980 / 980** | **2,959 / 3,419** |

Positive-image counts are unchanged. These are still **provisional source labels**, not six-class verified ground truth. The val/test copies received only deterministic duplicate-row correction; model inference was run on train candidates only. Any future score against the revised test labels is a **new protocol** and must not overwrite or be silently compared to Stage 4B's old provisional-label metrics.

## Person triage and review workload

The four source taxonomies without a person class account for **5,098 train images**. The risk inventory records each image, source and group, without declaring that a person is present. The existing scratch checkpoint was used only for **inference on the 72 Stage 5C train candidates**, with class 0, `imgsz=640`, confidence floor `0.01`, NMS IoU `0.7`, and at most three suggestions saved per image. It produced **89 saved person suggestions across 36 images**; 26 of the 62 candidates from person-absent source taxonomies had at least one. The remaining 36 images are **not verified person-free**. In the contact sheet, some suggestions cover background instead of a person, showing why predictions cannot become labels automatically. Model and source hashes/settings are in the [suggestion provenance](../data/experimental/stage7b_v1/model_person_suggestions_provenance.json). **Automated person additions: zero.**

The 72 candidates are grouped by nonexclusive issues: **62** missing-person risk, **50** helmet/vest consistency, **18** weapon identity or extent, **62** co-occurring-target completeness, **40** with mechanically corrected duplicate helmets, and **one** visually observed cartoon-pistol candidate. The [first 12 contact sheet](../data/experimental/stage7b_v1/review_queue/priority_contact_sheet.jpg) and [queue CSV](../data/experimental/stage7b_v1/review_queue/queue.csv) prioritize **5 PPE, 2 Site Safety, 2 knife, 2 pistol, and 1 backpack** images. Red rectangles are original source boxes; amber rectangles are **unverified** model suggestions. This first pass asks for **12 image reviews**, not all 72. At 2.5–5 minutes per image, allow roughly **30–60 minutes**, with extra time for crowded scenes and rights/group checks. Expand only after measuring accepted correction yield.

The two existing training-image records, `P5CT1` and `P5CT2`, were imported **as Hold** into a separate Stage 7B review store with their saved boxes and original history entries. Their three drafted person boxes remain proposals; the original Stage 5C reviews/history are unchanged. The saved `P5CT1` Hold record still displays three repeated helmet boxes, so the reviewer must remove those before approval; the Stage 7B label copy is already deduplicated. The interface rejects an Approve decision containing identical duplicate boxes. The other ten first-pass items start Pending. The local interface supports drawing, moving, resizing and deleting boxes, then saving Hold, Correct, Reject or gated Approve decisions:

```powershell
.\.venv\Scripts\python.exe scripts\stage7b_review_server.py --port 8767
```

Open `http://127.0.0.1:8767/`. Inspect the entire image and all six classes. Approve requires taxonomy, six-class completeness, rights and final-group checks plus specific rights evidence; a correction saved as `Correct` is still **not** incorporated into the dataset automatically. Review decisions append to `review_queue/reviews/history.jsonl`; a future reconciler must verify the source image/original label hashes and explicitly version any accepted label change.

## Dataset composition and remaining defects

Training source images remain **2,078 pistol, 1,598 PPE, 749 knife, 673 backpack and 319 Site Safety**. Only Site Safety provides person labels: **318 positive train images / 649 boxes**, versus **2,078 pistol-positive images / 2,432 boxes**. The confirmed duplicate repair reduces excess helmet box weight but does not add people, scene diversity, complete co-occurring labels or independent positives. All source labels still carry unverified six-class completeness and rights status.

The [review sheet](../data/experimental/stage7b_v1/review_queue/priority_contact_sheet.jpg) shows real construction workers, a worker collage, a backpack product photo, knife demonstrations, and pistol scenes. Item `P7B03` (`8f0d309476055aec8cc0`) visibly depicts a cartoon gun and is **recommended for exclusion after explicit review**; it remains in the provisional copied labels for now. The backpack product image `P7B10` illustrates why a person-absent taxonomy does not imply a missing person in every image. The held knife image `P5CT2` and some PPE scenes visibly contain people but lack accepted person boxes. Product close-ups and mixed weapon depictions still need an identity/domain check; no revolver subtype can be recovered from source labels. The source has **zero verified target-free background images**. The four frames from `cctv_test.gif` remain one Hold scene, not an independent CCTV validation set.

## Reproduce and verify

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\stage7b_person_candidates.py
.\.venv\Scripts\python.exe scripts\stage7b_prepare.py
.\.venv\Scripts\python.exe scripts\stage7b_preflight.py
```

`stage7b_prepare.py` refuses to overwrite an existing `stage7b_v1` directory or review history. To create another version, use a new version name and explicitly carry forward its provenance; do not delete the current review records. The preflight rechecks every image and label hash, recomputes exact-duplicate-only changes, validates the correction ledger and class distribution, checks the 12 queue assets and split groups, and confirms that no unverified suggestion was promoted. Its result is [local readiness evidence](../reports/stage7b/readiness_check.json). It passed for this version; training readiness did **not** pass.
