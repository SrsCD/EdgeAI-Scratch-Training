# Known limitations

- All Stage 3C training, validation, and historical test annotations are provisional. Some people or co-occurring objects are missing from labels; validation precision may therefore count real unlabeled objects as false positives. Continued training cannot repair the labels.
- The 580 Stage 7B.4 images have no six-class human approval. They were excluded from this continuation and cannot support a clean-data Stage 7C claim.
- Original source groups are provisional. Similar images or scene families may cross splits, so historical test and new validation metrics do not establish independent generalization.
- The original historical test had person recall 0.038 and knife recall 0.074 at confidence 0.25. Pistol detections include oversized or misplaced boxes. All six classes are configured, but reliability varies sharply.
- The 22-frame CCTV clip shows people and a knife but the original model returned no boxes at confidence 0.25. This is an actual detection failure, not a negative scene.
- The original model's robbery clip detections include large incorrect backpack boxes over close-up revolver imagery. The pistol boxes in that clip are also broad; detection counts are not localization success.
- The **historical A continuation** removes those backpack labels but still produces broad pistol boxes on the revolver clip. In its fixed validation sample it produced three visually false pistol boxes covering at least 80% of backpack/knife images, compared with one such original false box. It also produced a full-frame pistol at confidence 0.33 on a blank synthetic gradient. These are A observations, not Model C's held-out result. A true negative rate cannot be estimated without reviewed negative scenes.
- The selected Model C held-out test still has person recall 0.0449 and knife recall 0.3154 at confidence 0.25. Improved aggregate scores do not establish reliable person or weapon detection.
- No clean, realistic person/PPE video without prior model overlays or phone-displayed still images was found locally. The existing webcam recording is useful only as a supplementary, confounded spot check.
- A physical webcam was unavailable to this run. Synthetic startup, inference, display-frame construction, and MP4 recording were checked; a local camera run is still required to verify camera hardware, onscreen boxes, and live SQLite events on the final machine.
- The SQLite event history records **unverified model detections**, not confirmed incidents. Camera videos, database files, and annotated outputs can contain private content and are kept under ignored local `runs/` paths.
- Model-only GPU latency, CPU video processing FPS, and webcam FPS measure different scopes and devices. Do not compare them as interchangeable throughput figures.
