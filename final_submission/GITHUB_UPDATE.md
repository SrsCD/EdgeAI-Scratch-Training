# GitHub submission and review guide

The `improvement/stage7-accuracy` branch contains the final Model C aggregate evaluation and comparison with the original 12-epoch scratch model, application and dashboard source, SQLite and Supabase migration source, tests, and documentation. The final Model C checkpoint remains local at `runs/final_second_hour_continuation/weights/best.pt` (SHA-256 `e3e0709714e20a6849eeb3d08c80e87b6f2877f7bf855d0c0385bf98bbeb38d6`). Its embedded workstation paths and unresolved source-image rights make the original binary unsuitable for public distribution. The existing original 12-epoch checkpoint remains in Git LFS at `models/distribution/best.pt`.

To review the branch before a pull request:

```powershell
git fetch origin
git checkout improvement/stage7-accuracy
git diff --stat origin/main...HEAD
git diff --check origin/main...HEAD
git lfs ls-files
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
node --test tests\test_stage9_admin.js tests\test_stage9_dashboard_flow.js
```

The branch excludes raw data, personal captures, live SQLite records, actual credentials, local cloud configuration, and generated dashboard builds. Run [the setup guide](../documentation/stage9_setup_guide.md) to deploy your own cloud instance; no live deployment is included. Read [the held-out test report](model_c_final_test/evaluation_report.md) and [limitations](known_limitations.md) before using the metrics.

Open a GitHub pull request with base `main` and compare `improvement/stage7-accuracy`. In the description, cite the Model C checkpoint digest, the 1,473-image provisional test protocol, the original-versus-C comparison, and the fact that pretrained-assisted hybrid predictions are separate. Review the changed-file list, test output, and source rights before merging. No force push or direct `main` update is required.
