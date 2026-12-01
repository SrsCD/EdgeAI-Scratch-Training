# Stage 7B.1 — dataset improvement and validation

**28 November 2026. New local version: `data/experimental/stage7b1_v1`.** The [source manifest](../data/experimental/stage7b1_v1/source_manifest.csv) references all 7,680 unchanged Stage 3C image files and 7,680 copied Stage 7B.1 label files. It retains original archive/member, hashes, source group, provisional component and split. The [dataset manifest](../data/experimental/stage7b1_v1/dataset_manifest.json) records the frozen Stage 7B review queue/history hashes and accepted-change counts. The original Stage 3C and Stage 7B datasets, review history, checkpoint, confusion matrices and metrics remain untouched. No pretrained Model A file, webcam code or SQLite code was modified, and no training ran. Like Stage 7B, `data/experimental` is Git-ignored and must be preserved locally or deliberately packaged later.

Only explicit `Approve` records with complete six-class, taxonomy, rights and group evidence may alter a copied label. This review snapshot has **zero Approve records**, so [accepted_corrections.csv](../data/experimental/stage7b1_v1/accepted_corrections.csv) has **zero rows** and every Stage 7B.1 label is byte-identical to Stage 7B. The **244 mechanically confirmed duplicate helmet removals** from Stage 7B remain present; their full ledger is copied as [inherited corrections](../data/experimental/stage7b1_v1/inherited_duplicate_helmet_corrections.csv). Saved `Correct` boxes are isolated in the review snapshot and change ledger; no model proposal or unverified weapon/person box entered a training label.

## Exact before and after statistics

Cells are **positive images / boxes**. Stage 7B → Stage 7B.1 has **no change** in any cell. Stage 3C is included to show the already completed duplicate correction. Totals are provisional labels, not verified six-class ground truth.

| Class | Train Stage 3C → Stage 7B → Stage 7B.1 | Val Stage 3C → Stage 7B → Stage 7B.1 | Test Stage 3C → Stage 7B → Stage 7B.1 |
|---|---|---|---|
| 0 person | 318 / 649 → 318 / 649 → 318 / 649 | 44 / 87 → 44 / 87 → 44 / 87 | 80 / 156 → 80 / 156 → 80 / 156 |
| 1 helmet | 979 / 1,555 → 979 / 1,400 → 979 / 1,400 | 129 / 231 → 129 / 183 → 129 / 183 | 278 / 448 → 278 / 407 → 278 / 407 |
| 2 safety_vest | 988 / 1,571 → 988 / 1,571 → 988 / 1,571 | 174 / 300 → 174 / 300 → 174 / 300 | 302 / 483 → 302 / 483 → 302 / 483 |
| 3 backpack | 673 / 702 → 673 / 702 → 673 / 702 | 91 / 93 → 91 / 93 → 91 / 93 | 198 / 215 → 198 / 215 → 198 / 215 |
| 4 knife | 749 / 749 → 749 / 749 → 749 / 749 | 82 / 82 → 82 / 82 → 82 / 82 | 149 / 149 → 149 / 149 → 149 / 149 |
| 5 pistol | 2,078 / 2,432 → 2,078 / 2,432 → 2,078 / 2,432 | 324 / 364 → 324 / 364 → 324 / 364 | 557 / 623 → 557 / 623 → 557 / 623 |

Image split sizes remain **5,417 train / 790 validation / 1,473 test**. Total boxes were **10,889 Stage 3C → 10,645 Stage 7B → 10,645 Stage 7B.1**. Stage 7B.1 train/val/test box totals are **7,503 / 1,109 / 2,033**. Positive-image counts are unchanged. The saved proposals would add three person and two knife boxes, remove two vest boxes and reintroduce three duplicate helmet copies; all remain unapplied. The [class/source/split CSV](../data/experimental/stage7b1_v1/class_distribution_before_after.csv) permits exact source-domain reconciliation.

## Person and six-class completeness

The inherited [5,098-image train risk inventory](../data/experimental/stage7b1_v1/train_person_risk.csv) lists images from sources whose original taxonomy has no person class. This is a review-risk count, not a count of actual missing people. Source ZIP labels for those sources cannot recover person boxes that were never annotated. We checked the **187 locally extracted Stage 2B pilot JPEGs** against these 5,098 image hashes: **zero exact matches**. Their annotations therefore cannot be directly copied onto these same images; transformed near matches and full six-class completeness remain unproven. The three person drafts in `P5CT1/P5CT2` are still unapproved, and `P7B09`, `P7B11` and `P7B12` show visible people without saved person boxes. The correct action is targeted completion or exclusion after explicit review, not guessing boxes for all 5,098 images.

Source balance also remains unchanged: train has **2,078 pistol-source images**, **1,598 PPE**, **749 knife**, **673 backpack**, and only **319 Site Safety** images, the sole current source of person labels. Backpack product photos and PPE collages are limited CCTV proxies. `P7B03` is a cartoon-pistol candidate still on Hold; it is recommended for exclusion after an explicit reject/identity decision, while real contextual pistol and knife examples should be retained only with complete six-class annotation. `P7B11` has two additional *proposed* knife boxes but lacks visible-person annotations; no unverified weapon label was promoted. There are **zero reviewed target-free negative images** and no independent reviewed CCTV validation scene.

## Integrity and leakage checks

Run:

```powershell
.\.venv\Scripts\python.exe scripts\stage7b1_preflight.py
```

The [preflight result](../reports/stage7b1/preflight.json) passed: 7,680 image hashes and copied label hashes match their manifest, every box has a legal class and normalized extent, no identical duplicate boxes remain in the label copies, and no unapproved label differs from Stage 7B. It rechecks the 244 inherited duplicate removals, the 12 review/history snapshots, class distribution, **zero exact-image hash overlaps**, **zero recorded provisional-component overlaps**, and **zero recorded source-group-hint overlaps** across splits. These are checks of known relationships; camera/original-scene independence is not yet established. Validation and test labels are byte-identical to Stage 7B and were not changed using model predictions or the Stage 7B.1 reviews. The old Stage 4B test results remain a separate historical protocol.

The new version is marked [NOT READY FOR TRAINING](../data/experimental/stage7b1_v1/STATUS.txt). There is no `configs/stage7b1_data.yaml` because the copied labels still contain incomplete and unapproved six-class annotations.
