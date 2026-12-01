# Stage 7B.1 — review reconciliation

**28 November 2026.** The 12 saved records in [Stage 7B priority reviews](../data/experimental/stage7b_v1/review_queue/reviews) were reconciled against the queue's image hashes, the Stage 7B deduplicated labels, and the append-only history. All **12 have saved records** and each equals its latest history entry. The history has **14 entries**: two earlier imported Hold records plus one newer save for each of the 12 images. Every saved box has a valid class ID (0–5) and finite normalized coordinates inside its image. The saved files and history were not changed.

**Decisions:** **0 `Approve`**, **11 `Correct`**, **1 `Hold`**, **0 `Reject`**. The Stage 7B workflow defines `Correct` as a saved proposal; only `Approve` with all required evidence can change training labels. Therefore **0 reviewed images and 0 reviewed boxes were accepted or applied**. The user's edits are preserved in the [frozen review snapshot](../data/experimental/stage7b1_v1/review_snapshot), [per-image reconciliation](../data/experimental/stage7b1_v1/review_reconciliation.csv), and [box-change ledger](../data/experimental/stage7b1_v1/saved_review_box_changes.csv), ready for final review without redrawing unchanged boxes.

## Saved box changes versus the Stage 7B label baseline

Exact class/coordinate matches were paired first, then remaining boxes were checked for likely moves or class changes at IoU ≥0.5. The saved records contain **0 changed box geometries**, **0 class changes**, **5 distinct proposed additions** (**3 person**, **2 knife**), and **2 proposed removals** (**safety_vest**). A saved record also contains **3 redundant helmet copies** already removed from the Stage 7B baseline. These are not three new helmet objects. **Applied changes in Stage 7B.1: zero for every class.**

| Review ID | Decision | Baseline → saved boxes | Saved difference; none applied |
|---|---|---:|---|
| `P5CT1` | Correct | 6 → 10 | +1 drafted person; +3 duplicate helmet copies inherited from the earlier Hold record. |
| `P5CT2` | Correct | 1 → 3 | +2 drafted person boxes inherited from the earlier Hold record. |
| `P7B03` | Hold | 1 → 1 | No box change; cartoon pistol identity remains unresolved in the decision record. |
| `P7B04` | Correct | 65 → 65 | No box change. |
| `P7B05` | Correct | 58 → 58 | No box change. |
| `P7B06` | Correct | 4 → 4 | No box change. |
| `P7B07` | Correct | 2 → 2 | No box change. |
| `P7B08` | Correct | 2 → 2 | No box change. |
| `P7B09` | Correct | 8 → 6 | −2 proposed `safety_vest` boxes, not helmet boxes. |
| `P7B10` | Correct | 1 → 1 | No box change. |
| `P7B11` | Correct | 1 → 3 | +2 proposed knife boxes. |
| `P7B12` | Correct | 1 → 1 | No box change. |

The two `P7B09` source vest boxes were near the image bottom; their removal is saved but needs final reviewer confirmation. The `P7B11` image visibly contains two people as well as knives, yet the saved record has **zero person boxes**. `P7B12` also visibly contains a person with **zero person boxes**. The PPE collage in `P7B09` visibly contains a person without a saved person box. These are concrete all-six-class completeness concerns, even if the saved knife or weapon boxes themselves are plausible. We did not add or remove annotations based on this inspection.

## Approval evidence and follow-up

All 12 latest records lack nonempty `rights_evidence` and `final_group_id`. Most `Correct` records also lack the taxonomy, complete-six-class, rights and group checkboxes. `P5CT2` has those checkboxes set but no written rights/group evidence, and its `verified_negative` flag is **true despite three positive boxes**. This is logically inconsistent and cannot be approved unchanged. `P5CT1` still displays three exact duplicate helmet boxes in its saved review; the review UI and reconciler reject such an `Approve` record. `P7B03` remains Hold and was not treated as an accepted exclusion. The [focused follow-up list](../data/experimental/stage7b1_v1/review_followup_actions.csv) maps every item to its next action.

Use the existing review UI, which loads each saved record, so unchanged boxes need not be redrawn:

```powershell
.\.venv\Scripts\python.exe scripts\stage7b_review_server.py --port 8767
```

At `http://127.0.0.1:8767/`, resolve only the necessary content and evidence, then save an explicit `Approve`, `Hold` or `Reject`. For `P5CT1`, remove the three repeated helmets and check all visible people. For `P5CT2`, clear the negative flag and supply actual rights/group evidence. For `P7B09`, verify the two vest removals and person completeness; for `P7B11`, verify the two added knives and annotate visible people; for `P7B12`, check the visible person and pistol. Confirm or reject the cartoon `P7B03`. If rights or object identity cannot be established, keep the image on Hold or reject it. An `Approve` also requires the six-class and group checks and written evidence; checkbox state alone is insufficient.
