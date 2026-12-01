# Stage 7B — training readiness decision

**Decision: Stage 7C training cannot begin.** The [repair report](stage7b_dataset_repair_report.md) documents the implemented duplicate-label correction and review tools. [Stage 7B preflight](../scripts/stage7b_preflight.py) passed the mechanical integrity check of all 7,680 image/label references and the corrected copy. Its output is `reports/stage7b/readiness_check.json`. The dataset is explicitly [NOT READY](../data/experimental/stage7b_v1/STATUS.txt), and `configs/stage7b_data.yaml` was not created.

| Gate | Measured state | Consequence |
|---|---|---|
| Exact duplicate labels | **244 helmet rows removed** in a new version (155 train, 48 val, 41 test); no other label rows changed. | Definite mechanical improvement, but it does not repair weak classes. |
| Human-accepted annotations | **0 accepted person additions**; `P5CT1` and `P5CT2` remain Hold with three unverified drafted person boxes. | Cannot claim better person supervision. |
| Pending targeted work | **72** train candidates inventoried; **12** in the first-pass UI, including two Hold and ten Pending. | Ask for this bounded review before expanding. |
| Person-source completeness | **5,098** train images from sources without a person class; actual missing-person box count unknown. | Training on all copied labels could still teach people as background. |
| Other six-class completeness | PPE, knife, pistol and backpack source annotations omit possible co-occurring targets; semantics of some weapons and helmet/vest boxes remain uncertain. | The copied 5,417 train labels are not a fully reviewed training set. |
| Negatives and scene transfer | **0 verified target-free images**; no reviewed independent CCTV scene beyond a four-frame single-scene Hold queue. | False-positive rate and real video improvement cannot be validated credibly. |
| Leakage | No exact-image hash, provisional component or recorded group hint crosses existing splits. | Known recorded relationships are isolated; original-scene independence is not yet proved. |
| Provenance | All included source rows remain rights-unverified; image/origin group checks are incomplete. | No approved distributable or fully auditable six-class training subset exists. |

The new labels are **measurably cleaner in one narrow way**: helmet boxes fall from 2,234 to 1,990 overall while positive-image counts remain fixed. Person, knife, pistol, vest and backpack counts do not change. That alone does not justify checkpoint continuation or a new accuracy claim. The historic Stage 4B test scores remain tied to the old labels. The Stage 7B test-label copy is a distinct protocol and must stay frozen from model-based selection and tuning.

## Exact next actions

1. Open the [first 12 review queue](../data/experimental/stage7b_v1/review_queue/queue.csv) with `.\.venv\Scripts\python.exe scripts\stage7b_review_server.py --port 8767`. Resolve `P5CT1` and `P5CT2` deliberately; review the cartoon-pistol item, worker scenes, knife/pistol identity, and the backpack product example. Record all six classes, object extents, rights evidence and final source groups. Keep uncertain items on Hold or Reject. The 12-image first pass is about **30–60 minutes** plus complex-scene checks.
2. Measure the first-pass yield: accepted complete images by source and class, new person boxes, weapon/helmet/vest corrections, rejected product/cartoon/game images, time per image and independent groups. The current **244** duplicate removals are the only safe automated corrections; model suggestions are not accepted labels. Expand from 12 toward the remaining **60** candidates only where the review yield shows meaningful omissions or taxonomy errors.
3. Implement a hash-checked reconciliation step that takes only explicit `Approve` records into **another versioned dataset**, preserving before/after boxes and reviewer evidence. Do not automatically interpret `Correct` or Hold as approval. Resolve the 72-candidate queue and then sample additional productive source strata until a credible six-class training subset exists; do not assume all 5,098 risk images need manual review.
4. Assemble reviewed, group-separated validation images and target-free negatives, plus a different CCTV scene from the current GIF. Freeze scene/origin groups and a new independent test manifest before model selection. If labels or membership change, state a new evaluation protocol and keep Stage 4B unchanged.
5. Re-run the Stage 7B preflight and a new acceptance-data check on the reconciled version. Only when those gates pass, create its data YAML and start the bounded scratch-checkpoint fine-tune described in the [Stage 7A training plan](stage7a_training_plan.md). Use validation for checkpoint and threshold selection; reserve the independent test and CCTV clips for final assessment.

No Stage 7C run, test retuning, new checkpoint, or claimed accuracy gain occurred in Stage 7B.
