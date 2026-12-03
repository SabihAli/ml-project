# Calibration improvement plan (started 2026-11-23)

Pitch position is the largest remaining GS-HOTA loss (`docs/results/CALIBRATION_IMPROVEMENT.md` §1). Goal: better
positions from the NBJW networks we already run, at almost no latency cost, then fine-tune the network.

Rules: settings chosen on `select`, frozen, reported on `test` and on `test` without SNGS-050.
Live budget (user, 2026-11-23): 24 fps stream, **41.7 ms per frame end to end**, plus the fixed 2-frame delay.
**[GPU]** marks steps that need the GPU; they wait until the user frees it. Full trainings are launched by the user.

| # | step | GPU? | status |
|---|---|---|---|
| 0 | Diagnose the position loss; compare with the GSR winner's calibration | partly | **done 2026-11-23**: 2 clips per frame, 15 clips on CPU |
| 1 | Sub-pixel keypoints + pixel offset correction | no | **done 2026-11-23** (offline replay) |
| 2 | Point + line refinement with the line network's output | no | **done 2026-11-23** (offline replay); nothing on its own on `test`, but the camera fit (3) uses it |
| 3 | One camera centre per clip, from past anchors only | no | **done 2026-11-23** (offline replay) |
| 4 | Average anchors over time: past 25 frames (live), +-25 (stored / batch) | no | **done 2026-11-23** (offline replay) |
| 5 | Smooth each track's positions, +-8 frames (stored / batch only) | no | **done 2026-11-23** (offline replay) |
| 6 | Reject or refit bad anchors (impossible or far camera) | no | **done 2026-11-24** (offline replay): batch test 75.05 -> 76.60 with the whole-clip centre, select unchanged; results §9 |
| 7 | Wire 1-4 into `LiveCalibrator` behind config, off by default; pure-logic tests | no | **needs sign-off** |
| 8 | Wire 5 into the batch path, with its own config key | no | **needs sign-off** |
| 9 | Parity: rerun the replay on keypoints from the TensorRT NBJW engines | **[GPU]** | not started |
| 10a | CPU half of 10: late anchors and CPU cost (`live_budget_check.py`) | no | **done 2026-11-23**: fits the budget, see results §5 |
| 10 | Whole adopted stack (1920 student, T2, crop model, calibration) against 41.7 ms; live latency of 7 on the RTX 3090 (`profile_latency.py`), K=5 async, with the real anchor delay | **[GPU]** | not started |
| 11 | End-to-end `process_stream` validation with 7 on | **[GPU]** | not started |
| 12 | Fine-tune NBJW on GSR `train` human pitch lines: data builder + smoke test | builder no; smoke test **[GPU]** | not started |
| 13 | Full fine-tuning run of 12 | **[GPU]**, user launches | not started |
| 14 | Re-export the fine-tuned NBJW to ONNX, rebuild TensorRT engines, rerun 9-11; replacing models is a deliberate reviewed decision | **[GPU]** | not started |
| 15 | Winner's calibration on the remaining 19 clips, per-frame NBJW on the remaining 22 | **[GPU]** | dropped: 2 clips showed neither is the lever |

Related GPU work outside this plan: crop model c1 latency (`docs/architecture/BEST_PIPELINE.md` §6), still unmeasured.

Ceilings (batch, before track smoothing): a camera fitted to human-drawn pitch lines 74.64, the dataset's own camera
78.89. Fine-tuning (12-14) targets the keypoint error, 7-10 px median against the dataset camera on 3 clips.

Codabench submission status: `docs/results/CALIBRATION_IMPROVEMENT.md` section 8.
