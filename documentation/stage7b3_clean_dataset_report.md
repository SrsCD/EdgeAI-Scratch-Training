# Stage 7B.3 — clean dataset evidence report

**Decision: no meaningful clean six-class dataset is available.** The original 7,680-image provisional dataset and 244 duplicate helmet removals are preserved. Five human `Approve` records and their corrected labels remain applied in `stage7b2_v2`, but approval of boxes is distinct from permission and source-group evidence. No pseudo-labels or unreviewed source labels were promoted.

## Why Stage 7B.2 reported two training-eligible images

The Stage 7B.2 reconciler tests `rights_verified`, `group_resolved`, and whether the two text fields are nonempty after whitespace removal. `P5CT2` and `P7B09` had both checkboxes true and a single literal `.` in **each** text field. That passed the mechanical nonempty test, producing the count **2**. A period supplies neither license provenance nor a scene identity. The other three approved records had `group_resolved=false` and an empty final group ID; their rights text was `.` or `..`. All five therefore fail a substantive evidence audit. The two historical flags are **false positives of the evidence gate**, not two rights-cleared training examples. The Stage 7B.2 preflight passed its specified mechanical checks, not this stronger semantic check.

| Approved review | Applied box edit; saved evidence | Existing provenance recovered | Stage 7B.3 training decision |
|---|---|---|---|
| `P5CT1` | +1 person; rights `..`; final group blank | Construction PPE archive/member, hash, filename hint `r220_jpeg_jpg`, component `C01651` (1 image in Stage 7B.2) | Exclude: rights and final independent group unproven. |
| `P5CT2` | +2 person; rights `.`, final group `.`; historical flag Yes | Knife archive/member, original source split `valid`, hint `knifedefensetechnique`, component `C02599` (10 Stage 7B.2 images) | Exclude: punctuation cannot identify permissions or group. The shared component also rules out treating this as independently grouped by itself. |
| `P7B09` | −2 safety vests; rights `.`, final group `.`; historical flag Yes | Construction PPE archive/member, hint `r236_jpg`, component `C01662` (2 images) | Exclude: no valid rights/group evidence; collage/product context also limits surveillance relevance. |
| `P7B11` | +2 person and +2 knife; rights `..`; final group blank | Knife archive/member, hint `knife_1185`, component `C02682` (51 Stage 7B.2 images) | Exclude: rights and final group unproven. |
| `P7B12` | +1 person; rights `.`; final group blank | Pistols export/member, hash, provisional component `C03791` (1 image) | Exclude: rehosted-photo rights and original scene unproven. |

The exact fields, review hashes, applied-label hashes and recovered source identifiers are in [approved_evidence_audit.csv](../data/experimental/stage7b3_clean_v1/approved_evidence_audit.csv). An archive member identifies the **imported file**; a filename hint or provisional duplicate component can help keep possible relatives together, but cannot prove the original photographer/video, permission, or independence. Source-level CC BY/Public Domain badges are publisher claims, not proof for every underlying image. No reliable existing manifest repairs these five missing human assertions.

The review server now rejects punctuation-only text when a **new** approval marks rights or grouping verified. The reconciler and preflight use the same minimal substantive-text check for **new** snapshots. This mechanical safeguard does not validate a written rights claim or a group's independence; a reviewer must still substantiate both. The frozen Stage 7B.2 files are unchanged, and rerunning the strengthened preflight against their historical `Yes` flags will correctly report an eligibility mismatch.

## Versioned clean subset

[stage7b3_clean_v1](../data/experimental/stage7b3_clean_v1/dataset_manifest.json) is a separate, deliberately non-trainable evidence snapshot. It has **0 train, 0 validation, 0 test**, and **0 verified six-class background negatives**; its CSV split manifests are empty by design and no data YAML exists. It does not copy or overwrite images, labels, historical evaluations, or the Stage 7B.2 snapshot. The versioned manifest pins the Stage 7B.2 source manifest and review history hashes. The audit script refuses to overwrite its output and checks each approved review's hash and image identity.

| Candidate pool | Images | Usable for Stage 7C now | Reason |
|---|---:|---:|---|
| Eight original ZIPs | 9,441 | 0 | Source taxonomies omit co-occurring target classes, rights and scene groups unresolved. |
| Stage 3C/7B.2 provisional copy | 7,680 | 0 | Derived from ZIPs; 7,675 lack complete approval, five approved lack substantive rights/group evidence. |
| Separate Stage 2B pilot | 187 | 0 | Source labels and some provenance exist, but no six-class sign-off or final independent groups. |
| Verified target-free negatives | 0 | 0 | Empty source labels and unlabeled frames do not prove target absence. |

The most useful local correction work is **bulk, source-level triage**, not another twelve-image review. Start with the 717 Site Safety images and 150 pilot Construction-PPE images for real person/PPE coverage, retaining only genuine photographic scenes after a complete six-class pass. Their maximum combined file count is 867 before overlaps and rejection; it is **not** an accepted count. Review realistic multi-person knife/pistol images with person and weapon boxes together, then backpack-in-scene candidates. Exclude or quarantine game frames, cartoons, toy/long-gun ambiguity, retail-only images for surveillance validation, and any photo with unresolved rights. A source can remain useful for discovery even when none of its labels can be bulk imported as final ground truth.

## Reproduce the evidence audit

From the repository root, run `./.venv/Scripts/python.exe scripts/stage7b3_audit.py` **only for a new version path**; the script intentionally refuses to overwrite `stage7b3_clean_v1`. The generated manifest reports zero clean images, with all six class IDs preserved. This is an evidence/preflight gate result, not a runnable dataset preflight. The existing Stage 7B.2 mechanical preflight remains historical and is not reinterpreted as training readiness.
