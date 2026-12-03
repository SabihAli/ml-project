# Pipeline Improvement 1 -- Phase 3c: distillation into the live students (2026-11-21)

Teachers (Phase 3b ball teacher, Phase 3c athlete teacher) labelled 396 one-minute SoccerNet windows (594k frames,
1080p, 25 fps) and relabelled GSR train + pool. Students trained on teacher labels only. Scored on GSR `select`
(thresholds chosen, frozen) and `test` (15 sequences) against GSR's own labels. Scripts:
`scripts/pipeline_improvement_1/phase3c/`, runner `run_phase3c.py`. Evals: `data/outputs/pipeline_improvement_1/phase3c/eval/`.

## Athlete teacher (YOLO26s, 1920, athlete class only)

| test (IoU 0.5, conf 0.30 from select) | recall | precision | F1 |
|---|---|---|---|
| live detector (1280) | 95.08% | 95.63% | 95.35% |
| athlete teacher (1920) | 96.28% | 97.51% | 96.89% |

## Detector student `runs/student/d1_s1280_c5` (YOLO26s, 1280, 5 ch: BGR t + grey t-2, t-1; past frames only)

Batch 6, early-stopped after 6 epochs; best.pt = epoch 1 (Ultralytics fitness on select).

| test | ball R / P / F1 (15 px, thr at select P >= 90%) | athletes R / P / F1 (IoU 0.5, best select F1) |
|---|---|---|
| live detector | 56.19 / 86.68 / 68.18% (thr 0.22) | 95.08 / 95.63 / 95.35% |
| **student** | **68.23 / 91.12 / 78.03%** (thr 0.29) | **95.98 / 97.51 / 96.74%** |
| student, test w/o SNGS-050 | 67.71 / 91.41 / 77.80% | 95.88 / 97.39 / 96.63% |

Ball +12.0 pp recall and +4.4 pp precision on test; athletes +1.4 pp F1.

## c5c student `runs/student/b1_c5c_pseudo` (warm start from c5c, same recipe)

Crops: 560 sequences (GSR 164 + 396 windows; pseudo easy every 9th, hard every 2nd), 27,643 from the windows
(4,440 hard). Only 27% of window frames carry a ball at >= 0.4, and many live-detector misses fall in the ignored
0.06-0.4 band, so the windows add few hard crops. Early-stopped after 7 epochs; best = epoch 1.

Gate 3, every test frame, the live detector's cache (main alone 59.36% / 85.29%):

| | recall | precision | threshold (select) |
|---|---|---|---|
| main + c5c | 69.47% | 86.51% | 0.70 |
| **main + c5c student** | **71.64%** | **86.60%** | 0.65 |

Crops (test): hard 53.84% vs 54.46%, easy 98.56% vs 96.93%, negatives firing 5.54% vs 3.62%.
+2.2 pp system recall at the same precision: small; the gain is on easy crops, not hard ones.

## Rerun with teacher ball cutoff 0.3 (`--tag _t03`, 3 epochs each)

Window and GSR-relabel ball labels kept at teacher score >= 0.3 instead of 0.4 (select: the 0.3-0.4 band is 80.6%
on GSR's ball, 19.9% of balls). Runs `runs/student/d1_s1280_c5_t03`, `runs/student/b1_c5c_pseudo_t03`.
c5c crops grew from 2,435 to 3,832 batches per epoch.

| test | ball R / P (thr from select) | athletes F1 |
|---|---|---|
| detector student, cutoff 0.4 | 68.23% / 91.12% (0.29) | 96.74% |
| detector student, cutoff 0.3 | 66.66% / 94.68% (0.38) | 96.82% |

c5c student select score (per crop) by epoch: cutoff 0.4: 70.55, 70.41, 66.59 ... (best epoch 1); cutoff 0.3:
68.66, **74.10, 74.15** (still rising, no drift). Gate 3 on test:

| crop specialist | thr (select) | recall | precision | longest miss max |
|---|---|---|---|---|
| c5c (live) | 0.70 | 69.47% | 86.51% | 9.9 s |
| c5c student, cutoff 0.4 | 0.65 | 71.64% | 86.60% | |
| c5c student, cutoff 0.3 | 0.80 | 70.81% | 86.67% | 9.9 s |
| ball teacher T2 on 640 crops, untrained (`eval_t2_crop_specialist.py`; t-1, t, t+1) | 0.30 | 69.42% | 86.70% | 8.8 s |

At equal select system precision (~88.0-88.5%) the order is T2 76.48% (thr 0.05), c5c student 0.3 74.29%, c5c
73.11%, c5c student 0.4 72.63%; the specialist-precision rule pushes T2 (confidences top out ~0.7 on crops) to
a high threshold. Every specialist lands within ~2 pp on test: the crop chain itself (detector misses only,
<= 15 frames from the last sighting, a 640 window there, one box) is the ceiling. This led to Phase 3d
(`docs/results/PIPELINE_IMPROVEMENT_1_PHASE3D.md`).

## Notes

- Both students peaked at epoch 1 and the select loss then rose: the longer they fit teacher labels, the further
  they drift from GSR's labels, which the scores use (GSR lags fast balls; boxes differ). Part of the drop may be
  real overfitting; unseparated.
- Not measured yet: the detector student + c5c (student) chain with the plausibility gate, i.e. the live system
  number to compare with 76.3% / 90.2%. Needs a main-detector cache from the 5-channel student.
- Not adopted: nothing under `runs/` that the pipeline loads was replaced; running the 5-channel detector live
  needs runtime work (sidecar, frame ring, TensorRT).
