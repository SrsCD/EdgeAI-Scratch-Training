# Stage 7B.4 — first real-scene candidate release and readiness

**28 November 2026, branch `improvement/stage7-accuracy`.** This stage materialized a **580-image local review batch** and a separate strict, non-trainable vetted snapshot. It used the five existing ZIP sources and made no download or training run. The six IDs remain `0 person, 1 helmet, 2 safety_vest, 3 backpack, 4 knife, 5 pistol`.

## What was built

| Batch | Images | Selection and current use |
|---|---:|---|
| Construction Site Safety v30 | 150 positive candidates | Original `Person` plus `Hardhat` or `Safety Vest` labels; varied construction scenes and object sizes. Original IDs 8/2/11 map to target 0/1/2. |
| Local Ultralytics Construction-PPE archive | 100 positive candidates | Original `Person` plus helmet/vest labels; original IDs 5/0/2 map to target 0/1/2. **72 selected images were not in the earlier extracted 150-image pilot**, demonstrating use of the remaining local archive. Publisher says real and generated images are mixed, without a per-image flag; all remain pending visual classification. |
| Existing knife ZIP | 100 investigation candidates | Original class ID 0 maps provisionally to target knife 4. Full people/co-occurrence labeling is required. |
| Existing Pistols ZIP | 100 investigation candidates | Original class ID 0 maps provisionally to target pistol 5. Single-box frames were favored over multi-gun catalogues, but the contact sheet still shows real people, product shots, illustrations and revolvers. Revolvers are **not automatically accepted** as target pistols; taxonomy must explicitly include them or the boxes must be removed. |
| Existing backpack ZIP | 100 investigation candidates | Original class ID 0 maps provisionally to target backpack 3. Predominantly product images; prioritize the few worn/in-scene examples during review. |
| Site Safety empty-label files | 30 **unverified negative candidates** | Original files have no source boxes, which does **not** prove absence of any target. Contact-sheet inspection already shows some possibly relevant people/objects; every frame needs a full six-class check. |
| **Total** | **580** | **No candidate was silently accepted.** |

The [candidate release](../data/experimental/stage7b4_real_scene_v1/queue.json) contains image bytes, original mapped candidate labels, source archive/member, image and original-label hashes, license **claims**, source splits, filename group hints, near-pair flags, a 580-row [candidate manifest](../data/experimental/stage7b4_real_scene_v1/candidate_manifest.csv), triage sheets, and an append-only review-history location. Original ZIPs and prior data versions remain unchanged. Selection favored person/PPE co-occurrence in the 250 PPE frames, varied aspect ratios and provisional groups; the weapon and backpack batches are representative **investigations**, not claimed clean real-scene training data. Among selected files, **11** have recorded pHash near-pair candidates; visual review found further apparent related scenes beyond those flags. All **580** group hints are distinct strings, but **0 final independent scene groups are certified**.

Provisional source-label counts, before any six-class completion, are:

| Class | Candidate positive images | Candidate boxes | Complete, eligible images now |
|---|---:|---:|---:|
| person | 250 | 1,184 | **0** |
| helmet | 229 | 838 | **0** |
| safety_vest | 218 | 904 | **0** |
| backpack | 100 | 100 | **0** |
| knife | 100 | 100 | **0** |
| pistol | 100 | 100 | **0** |

These **3,226 boxes** are mapped source annotations, not verified final labels. The full-resolution reviewer can retain, move, resize, delete, reclassify and add boxes. Missing target classes, ambiguous helmets/vests, product imagery and depicted weapons must be corrected or rejected, not inferred as negatives. The 30 empty-label frames are excluded from these positive counts.

## Working batch reviewer

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\stage7b4_review_server.py --port 8768
Start-Process 'http://127.0.0.1:8768/'
```

The interface loads the **original mapped boxes**, filters by source/status/group hint, opens related images together, displays original filename/hash/source claim, and saves drafts, Holds, Rejects or explicit annotation Approves to per-image JSON plus append-only `reviews/history.jsonl`. Reopening a record restores its boxes and fields, so unchanged images need no redraw. It separately records six-class/taxonomy, photographic scene, exact-image rights, final group, verified-negative, and redistribution checks. Punctuation-only rights/group/redistribution fields are rejected. The server binds to `127.0.0.1`.

The existing scratch-origin checkpoint produced [47 **unverified** person-box suggestions across 21 of the 300 single-class source images](../data/experimental/stage7b4_real_scene_v1/person_suggestions_UNVERIFIED.json). Dashed suggestion boxes appear in the reviewer; clicking **Adopt** only copies a box into the working draft. A reviewer must inspect and correct it before approval. Missing suggestions are not verified person absence. No suggestion entered candidate labels or the vetted release automatically. No pretrained weights were used to initialize training.

## Rights, groups and release gate

Source-level [CC BY 4.0 or Public Domain claims](../data/interim/stage3b_review_v1/source_rights_register.csv) are displayed as supporting context, not exact-image clearance. Ultralytics' archive README states image/annotation CC BY 4.0 and also states that its 1,000 images mix collected and generated content. For every image promoted to training, a reviewer must record a substantive, image-applicable rights basis, complete six-class annotation approval, a real-photographic-scene check and a defensible final original-image/video/camera group. Redistribution evidence is a **separate** field; training eligibility never implies redistribution permission. Related frames, crops and duplicate originals must share one final group. Source split names are retained only as historical metadata.

The [vetted snapshot](../data/experimental/stage7b4_vetted_v1/dataset_manifest.json) contains a [complete decision manifest](../data/experimental/stage7b4_vetted_v1/decision_manifest.csv) with **0 accepted, 0 rejected and 580 quarantined** rows. The [mechanical preflight](../data/experimental/stage7b4_vetted_v1/preflight.json) hashed all 580 selected image/label pairs and passed review-history/geometry consistency, but reports **NOT_READY_FOR_TRAINING**: **0 eligible images**, **0 complete images per class**, **0 final independent groups**, **0 verified negatives**, and no train/validation/test assignments. Its image/label split directories are empty and no training YAML was created. The earlier Stage 7B.2 approvals were not repurposed as Stage 7B.4 approvals.

After real decisions are saved, make a **new** immutable vetted snapshot, for example:

```powershell
.\.venv\Scripts\python.exe scripts\stage7b4_materialize.py --version stage7b4_vetted_v2
```

The materializer refuses overwrites, validates image/label hashes and geometry, matches each review to the latest history event and source image, retains rejected/quarantined entries, and only copies eligible accepted images and corrected labels. It assigns whole recorded final groups to one split and checks exact group/hash crossing. A machine check cannot independently prove the truth of a human rights assertion, six-class visual completeness or that two differently named groups are unrelated; these remain final human/preflight responsibilities. Do not treat a future `READY_FOR_DATASET_REVIEW` status as permission to train without the independent-scene audit.

## Actual workload and practical decision

The remaining **batch review workload is 580 full-image six-class checks**, of which 250 have source person/PPE boxes, 300 single-class weapon/backpack images need particular attention to missing people, and 30 empty-source-label frames need true-negative checks. Review the apparent repeated PPE scenes as families, not independent validation examples. The 21 images with person suggestions may save drawing time; the other **279** single-class frames have no model-proposed person box and still require inspection. Record exact source-video/creator IDs and image-applicable rights wherever possible; leave unresolved records quarantined. The observed pistol/backpack product and depiction mix may make the yield far below 100 usable images each, so count approved real-scene yield before expanding those sources.

**Bounded diagnostic training is not scientifically useful yet:** there are no eligible images or independent validation groups. **Full Stage 7C training is unjustified.** Readiness depends on substantial approved, diverse real-scene coverage in **all six classes**, verified target-free groups, and truly independent camera/source-group validation and test sets, rather than an arbitrary image count alone. No final CCTV test sequence was taken from the previous diagnostic footage.

## Verification

`scripts/stage7b4_prepare.py` rebuilt the 580-file batch from local archives, `scripts/stage7b4_materialize.py` produced the 580-row decision manifest and passed its mechanical preflight, and `tests/test_stage7b4_workflow.py` passed three review/API/gate checks. JavaScript syntax and all new Python scripts compiled. The local server route was exercised directly in the tests; a separate localhost HTTP connection in this sandbox timed out, so browser interaction has not been visually confirmed here. No checkpoint, Stage 4B report, webcam code, SQLite code, Model A, or `main` was modified.
