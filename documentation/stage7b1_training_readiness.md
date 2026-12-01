# Stage 7B.1 — Stage 7C readiness

**Decision: Stage 7C cannot begin.** The [review reconciliation](stage7b1_review_reconciliation.md) found **12 saved reviews, 0 Approve, 11 Correct, 1 Hold and 0 Reject**. The [new dataset](stage7b1_dataset_improvement_report.md) preserves the 244 earlier duplicate helmet fixes but has **zero newly accepted annotation changes**. Person train support remains **318 labeled images / 649 boxes**, and knife remains **749 / 749**, both from provisional labels. The source data still risk missing people and co-occurring targets. Training on this copy would largely repeat the same supervision that produced the weak person/knife model.

The [Stage 7B.1 preflight](../scripts/stage7b1_preflight.py) passed mechanical checks and confirmed **0 label files changed** from Stage 7B, **0 verified target-free negatives**, **0 independent reviewed CCTV scenes**, and no recorded exact-hash/component/group-hint crossing of existing splits. These checks do not certify six-class completeness or true scene independence. Validation/test labels remain provisional. No Stage 7C training configuration or runnable data YAML was created, and no benchmark or accuracy gain is claimed.

## Highest-impact actions without redrawing completed work

1. Open the saved Stage 7B reviews with `.\.venv\Scripts\python.exe scripts\stage7b_review_server.py --port 8767` and `http://127.0.0.1:8767/`. The UI loads saved boxes. Resolve the **four changed-box records** first: `P5CT1` (remove three redundant helmet copies and check all people), `P5CT2` (clear the contradictory verified-negative flag and provide rights/group evidence), `P7B09` (confirm two vest removals and complete person labels), and `P7B11` (confirm two added knives and annotate visible people). Also inspect `P7B12`'s visible person with no person box. These are targeted corrections to existing reviews, not a request to repeat the 72-image triage.
2. For each image intended for training, verify **all six classes**, record defensible image/source rights evidence and a final group ID, then save an explicit `Approve`. If complete labels or rights cannot be established, leave it Hold or Reject. The unchanged `Correct` records can be reopened and approved without redrawing boxes once their checks are genuinely satisfied. Resolve the cartoon `P7B03` by an explicit reject or Hold decision; do not use it as a real pistol example.
3. Reconcile a **new** version after decisions are saved; existing versions and history are immutable snapshots:

   ```powershell
   .\.venv\Scripts\python.exe scripts\stage7b1_reconcile.py --version stage7b1_v2
   .\.venv\Scripts\python.exe scripts\stage7b1_preflight.py --version stage7b1_v2
   ```

4. Measure the accepted yield by class and independent source group. Expand beyond the 12 reviewed images only where that yield shows it will fix person, knife, pistol or helmet coverage. Build a separately reviewed validation set with verified negatives and a different CCTV camera/scene before selecting a longer run. Freeze a new independent test manifest; keep the Stage 4B results intact.

The scratch-origin checkpoint remains the candidate starting point described in the [Stage 7A training plan](stage7a_training_plan.md). Once an actually reviewed train/validation dataset and independent video protocol exist, specify the bounded RTX 3050 run with checkpoint saving, resume and early stopping, then evaluate person/knife recall, pistol localization and false positives, helmet, all-class mAP, and end-to-end webcam/CCTV FPS. Until then, the exact training config is intentionally withheld because it would point at unapproved labels.
