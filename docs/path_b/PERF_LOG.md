# Path B — Performance and Accuracy Log

One dated entry per phase, per `IMPLEMENTATION_PLAN.md` §10.4: hardware, numbers, what
changed. Numbers from a machine that is not the production host are tagged as such and do
**not** count against the §1.4 targets.

## Hardware tags

| Tag | Machine | Notes |
|---|---|---|
| `dev-cpu` | 13th Gen Intel Core i5-1335U, Intel Iris Xe (no NVIDIA GPU) | torch 2.13.0+**cpu**, `torch.version.cuda = None`. Cannot run tiers 1–2, NVDEC, CUDA events or NVML. Useful only for correctness and for A/B against other `dev-cpu` runs. |
| `kaggle-t4` | Kaggle notebook, Tesla T4, 2 vCPU | torch 2.11.0+cu128, ORT 1.22.0, TensorRT 10.16.1.11. Real CUDA, but not the production card, and stages run back to back on one thread. Doesn't count against §1.4. |
| `rtx-3090` | Local desktop, NVIDIA RTX 3090 24 GB, driver 610.88, Windows 11 | torch 2.6.0+cu124, Ultralytics 8.4.176, Python 3.11. A 30-series card, so it can be compared with the `prod-gpu` targets, but it isn't the provisioned production host. |
| `prod-gpu` | RTX 30-series, not yet provisioned | Every §1.4 target is written against this. See plan §16 item 2. |

---

## 2026-11-15: offline ball teacher T2 (pipeline improvement plan 1, Phase 3b)

Tag: `rtx-3090`. Accuracy only; the teacher is offline, its latency does not count against §1.4. Details:
`docs/results/PIPELINE_IMPROVEMENT_1_PHASE3B_TEACHER.md`.

| test (15 seq) | recall @15 px | precision | F1 |
|---|---|---|---|
| live system (Phase 1) | 76.29% | 90.21% | |
| teacher T2: YOLO26s, 1920, 5 ch (BGR + grey t-1, t+1), live-detector init | **84.93%** | **93.49%** | 89.00% |

| T2 + offline trajectory pass (temporal support + gap fill <= 10 frames) | **88.06%** | **93.89%** | 90.88% |
| T1 (5-frame ResNet-34 heatmap net) + trajectory pass | 83.79% | 92.04% | 87.72% |
| **T2 + T1 fused (0.7 / 0.3) + trajectory pass** | **88.41%** | **93.83%** | 91.04% |
| YOLO26m, 7 ch, COCO init, fused with T1 + pass (2026-11-16, not adopted) | 86.82% | 94.43% | 90.47% |
| **T2 + T1 fused + global trajectory decode (2026-11-16)** | **89.44%** | **93.51%** | 91.43% |
| same + TTA (flip, upscale) (2026-11-17, not adopted: select tie) | 90.16% | 93.66% | 91.87% |

2026-11-17 label audit: GSR ball labels lag fast balls (mean +0.2 frames); lag-tolerant recall of the adopted teacher
on test 92.94% (strict 89.43%).

T2 threshold 0.05 from `select` (83.21% / 90.07%), not at the gate alone; with the trajectory pass (knobs and
threshold from `select`) the gate (88% at >= 90%) is met at the margin, 87.72% without SNGS-050. 16 epochs x ~34 min, batch 4,
14.5 GB. ~28 fps eval at 1920.

---

## 2026-11-14: CUDA streams, c5c GPU preprocessing, gated NBJW, motion at 480 px (pipeline improvement plan 1, Phase 3)

Tag: `rtx-3090`. `profile_latency.py`, SNGS-021, 600 frames, async calibration. Details:
`docs/results/PIPELINE_IMPROVEMENT_1_PHASE3_LATENCY.md`.

| ms | async (entry below) | now |
|---|---|---|
| detector p95 | 37.13 | 14.26 |
| c5c per call p50 | 9.47 | 3.05 |
| camera motion p50 | 7.1 | 4.8 |
| calibrator p95 | 8.96 | 6.69 |
| **e2e p50 / p95** | **24.69 / 56.27** | **21.59 / 28.73** (44.0 fps) |

Per-engine CUDA streams; c5c flip/stack/cast on the GPU (identical input); async NBJW launches one network per frame
tick, in the GPU gap after detector + c5c; `motion.work_width` 480 (vs-GT within +-0.02 m on 10 sequences). p95 is
inside the 40 ms ceiling, 3.7 ms over the 25 ms target.

---

## 2026-11-14: async calibration on the RTX 3090 (pipeline improvement plan 1, Phase 3)

Tag: `rtx-3090`. `profile_latency.py --calib_mode inline|async`, SNGS-021, same setup as the baseline below.
Details: `docs/results/PIPELINE_IMPROVEMENT_1_PHASE3_LATENCY.md`.

| ms | inline | async |
|---|---|---|
| calibrator incl. NBJW, p95 | 45.81 | 8.96 |
| detector, p95 | 10.14 | 37.13 |
| **e2e p50 / p95** | **24.19 / 63.52** | **24.69 / 56.27** |

Accuracy holds on 10 GSR valid sequences (async K=5 vs inline K=5: <= +0.09 m mean, +0.12 m p95 vs GT with
results 5 frames late). `calibration.mode: async` is now the live default; batch stays inline. The detector
p95 rise is default-stream contention with NBJW (all TensorRT engines enqueue on the default stream); a
non-default stream per engine is next.

---

## 2026-11-14: live-path latency baseline on the RTX 3090 (pipeline improvement plan 1, Phase 3)

Tag: `rtx-3090`. `scripts/pipeline_improvement_1/phase3/profile_latency.py` (`make profile`), SNGS-021,
600 frames after 50 warm-up, frames preloaded, stages back to back on one thread. torch 2.6.0+cu124,
TensorRT 10.16.1.11; detector and c5c on TensorRT; calibration backend auto, K=5, **inline**.

| stage | mean | p50 | p95 | per frame |
|---|---|---|---|---|
| detector | 8.42 | 8.12 | 9.97 | 8.42 |
| c5c, per call (armed on 78/600 frames) | 9.97 | 9.88 | 10.83 | 1.30 |
| NBJW, per run (120 runs) | 35.94 | 36.76 | 39.97 | 7.19 |
| calibrator incl. NBJW | 14.45 | 7.41 | 46.14 | 14.45 |
| tracker | 2.15 | 2.13 | 2.58 | 2.15 |
| roles | 2.65 | 2.41 | 2.84 | 2.65 |
| **e2e** | **31.94** | **23.89** | **63.73** | 31.3 fps |

Against §1.4: detector inside its 12 ms; c5c 2x its 5 ms; NBJW inline and over 25 ms; camera motion
7.4 ms vs 2 ms; e2e p95 63.7 ms vs 25 ms target / 40 ms ceiling. JPEG decode (cv2.imread) 8.7 ms, not
included. Next: async calibration, faster camera motion, c5c preprocessing on the GPU
(`docs/plans/HANDOFF_PIPELINE_IMPROVEMENT_1.md`).

---

## 2026-11-12: pipeline improvement plan 1, Phase 3a (replay on every split, mining, multi-peak)

Tag: `kaggle-t4`. `phase3a_mining.ipynb` (`phase3a_mine.py`). Raw: `data/outputs/pipeline_improvement_1/phase3a/`.
Details: `docs/results/PIPELINE_IMPROVEMENT_1_PHASE3A.md`.

- Phase 1 replayed: train 93.6%, pool 92.2-93.7% (c5c's training clips) vs select 76.8%, test 76.3% recall.
- Multi-peak c5c selection on test: 76.14% / 90.27% vs Phase 1 76.29% / 90.21%. Reverted; runtime unchanged.

---

## 2026-11-11: pipeline improvement plan 1, Phase 4 (ball tracker) — reverted

Tag: `kaggle-t4`. `phase4_tracker.ipynb` (`phase4_sweep.py`) and `phase4b_sort.ipynb`
(`sort_compare.py`, boxmot 26.0.0). Knobs chosen on `select`, frozen for `test`.
Raw: `data/outputs/pipeline_improvement_1/phase4/`. Details: `docs/results/PIPELINE_IMPROVEMENT_1_PHASE4.md`.

| test | recall @15 | precision | longest miss |
|---|---|---|---|
| **Phase 1 (live)** | **76.29%** | **90.21%** | 248 |
| robust tracker (IMM + camera + occlusion) | 73.88% | 88.84% | 310 |
| ByteTrack | 73.86% | 90.18% | 252 |
| OC-SORT | 69.57% | 89.20% | 252 |
| BoT-SORT (no re-id) | 68.23% | 90.40% | 586 |

Nothing kept; the runtime is unchanged.

---

## 2026-11-10: pipeline improvement plan 1, Phase 1 (plausibility gate + c5c threshold)

Tag: `kaggle-t4`. `notebooks/pipeline_improvement_1/phase1_gate_threshold.ipynb`
(`phase1_sweep.py`), replay of Phase 0's main cache. Chosen on `select`, frozen for `test`.
Raw: `data/outputs/pipeline_improvement_1/phase1/`.

| test | gate | thr | recall @15 | precision | recall w/o SNGS-050 |
|---|---|---|---|---|---|
| baseline | off | 0.70 | 69.44% | 86.49% | 68.80% |
| threshold only | off | 0.40 | 73.04% | 86.02% | 72.32% |
| gate only | r30 v80 c0.6 k15 | 0.70 | 72.30% | 90.38% | 71.53% |
| **gate + threshold** | **r30 v50 c0.6 k15** | **0.45** | **76.29%** | **90.21%** | **75.56%** |

- All three pass the kill criterion. Gate + threshold is now the default (`default.yaml`
  `ball_specialist.threshold` / `.gate`).
- The gate rejected 340 top balls on test, 24 of them actually correct.
- Test misses, as % of ball frames: main false 10.2 -> 6.6, false sighting 7.7 -> 5.5, below
  threshold 7.4 -> 7.0, long gap 4.7 -> 3.6. Recall @5 px 56.5% -> 61.4%; < 10 px balls 52.0% -> 59.8%.
- Specialist calls 2,986 -> 3,485 on test (+17%), 21.4 ms mean each in PyTorch on the T4.
- Longest miss unchanged (248 frames): the long gaps still need the tracker (Phase 4).

---

## 2026-11-09: pipeline improvement plan 1, Phase 0 baseline and miss breakdown

Tag: `kaggle-t4`. `notebooks/pipeline_improvement_1/phase0_baseline.ipynb`: main `best.pt`
(Ultralytics, imgsz 1280) + `c5c` (threshold 0.70) replayed as wired on `select` and `test`. Full
write-up: `docs/results/PIPELINE_IMPROVEMENT_1_PHASE0.md`.

| | main alone | **fused** |
|---|---|---|
| test recall / precision @15 px | 59.3% / 85.3% | **69.4% / 86.5%** (reproduces 69.47 / 86.51) |
| test recall @5 / @10 px | 48.2% / 56.3% | 56.5% / 65.8% |

- Test misses, as % of ball frames: main false 10.2, false sighting 7.7, c5c below threshold 7.4,
  long gap 4.7, outside window 0.0.
- Clip overlap test SNGS-050 / pool SNGS-039 is worth at most 0.6 pp (68.80% without SNGS-050).

---

## 2026-10-16: ball temporal plan step 4c, `c5c` (more clips + motion blur)

Tag: `rtx-3090`. `train_ball_temporal.py --channels 5 --motion_blur 0.25`, 51,866 training crops
(80.7k samples per epoch), 30 epochs at 15 min (7.5 h); stopped at the epoch cap, best at epoch 30.
`select` score 74.0% (hard 57.9%, easy 95.6%), up from `c5b`'s 71.3%; still rising by about 0.1
per epoch at the end, with the learning rate at its floor. Gates with the fixed `spec_precision`
rule (no re-tuning). Report: `data/outputs/ball_temporal/eval/c5c/report.md`.

| | `c5b` | **`c5c`** |
|---|---|---|
| crop recall, all / hard (5% `select` negative FPR) | 72.6% / 58.5% | 69.9% / 54.5% |
| negative crops firing at that threshold | 5.4% | 3.6% |
| system threshold (`select`, >= 90% specialist outputs on the ball) | 0.75 | 0.70 |
| **system recall (main alone 59.36%)** | 68.56% (+9.2) | **69.47% (+10.1)** |
| **system precision (main alone 85.29%)** | 86.52% (+1.2) | **86.51% (+1.2)** |
| gate 3 | FAIL | **PASS** (by 0.1 points) |

- Crop numbers are at different operating points (the 5% threshold sits higher for `c5c`, which
  fires on fewer negatives), so they are not a like-for-like drop.
- Recall by gap since the last sighting: 66% at 1 frame (`c5b` 60%), then 18%, 9%, 9%, 4%, 1%.
- Longest miss unchanged (2.7 s mean / 9.9 s max).

---

## 2026-10-15: ball temporal plan step 5 (export) and step 4c data

Tag: `rtx-3090`.

- **Export (`c5b`):** `scripts/ball_temporal/export_ball_specialist.py` →
  `runs/ball_temporal/c5b/ball_specialist_c5b.onnx` (57.9 MB, opset 17, static 1×9×640×640,
  preprocessing in the graph) + sidecar. Parity against PyTorch FP32 on 64 test crops, ORT CPU:
  max point diff 0.0000 px, max confidence diff 1.2e-6, **PASS**. ORT GPU not checked: the CUDA
  execution provider did not activate in `.ball_venv` (CUDA/cuDNN runtime libraries not found).
- **Engine build at startup:** `trt_runner.ensure_engine`, used by `select_backend` and NBJW.
  8 new pure-logic tests; `pytest tests/` 59 passed. No engine built (tensorrt not installed).
- **More clips:** the 49 GSR `test` sequences added to `pool` (plan §10 item 15). Main detector
  over them: 12 min, 16 ms/frame. Cache summary now:

| split | sequences | frames with GT ball | main recall | hard frames |
|---|---|---|---|---|
| train | 57 | 40,234 | 84.32% | 6,238 |
| pool | 82 | 56,991 | 69.60% | 16,853 |
| select | 10 | 7,074 | 63.95% | 2,492 |
| test | 15 | 10,178 | 59.36% | 4,013 |

  The main detector does better on the new clips (pool recall 61.6% → 69.6%), but still far
  below its 84% on the clips it trained on.
- **Dataset rebuilt:** 66,999 samples (11.3 min); `pool` hard positives 7,563 → **14,432**;
  51,866 training crops (was 32,364).

---

## 2026-10-15: ball temporal plan step 4b, gate 3 second look (`c5b`)

Tag: `rtx-3090`. Same evaluator and settings as step 4, new threshold rule fixed before the run
(plan §10 item 14): the lowest `select` threshold at which >= 90% of the specialist's own outputs
on ball-labelled frames are on the labelled ball. Report: `data/outputs/ball_temporal/eval/c5b_rule2/report.md`.

- The rule picks **0.75**, the same threshold as the first rule, so the result is unchanged:
  recall 68.56% (+9.2), precision 86.52% (+1.2). **Gate 3: FAIL by 0.8 points.**
- On `select`, specialist outputs are 84–87% on the labelled ball from 0.45 to 0.70 and reach 90%
  only at 0.75 (on `test` at 0.75: 95.4%). Some "misses" on `select` may be real but unlabelled
  balls (spare balls; see the step 2 correction), so this share is a lower bound.
- The rule is not changed again: a third rule chosen after seeing this would be tuning on test.
  Both rules are recorded; the diagnostic test sweep (step 4 entry) stays diagnostic.

---

## 2026-10-15: ball temporal plan step 4, test gates 1-3

Tag: `rtx-3090`. Script: `scripts/ball_eval/eval_ball_temporal.py`. 15 test sequences, 15 px
centre match, main detector from the step 1 cache (imgsz 1280, conf >= 0.15; the plan's gate 1
names the 416 runtime scale, so this baseline is the stronger one). System simulated frame by
frame: specialist runs only when main misses, on a window centred on the last sighting, for up
to 15 frames. `fused` = the runtime (a specialist hit re-centres the window); `main` = only main
sightings place it. System threshold rule: highest `select` recall with precision >= main's on
`select`; frozen for test. Reports: `data/outputs/ball_temporal/eval/<run>/report.md`.

**Gates 1-2 (test crops, threshold at 5% `select` negative FPR):**

| crops | main | `c5b` | `c9b` |
|---|---|---|---|
| all positives (5,551) | 36.4% | **72.6%** | 68.1% |
| hard (3,533) | 0% | **58.5%** | 52.1% |
| easy (2,018) | 100% | 97.3% | 96.2% |
| negatives fire (1,463) | 3.1% | 5.4% | 5.8% |

Gate 1: PASS for both.

**Gate 3 (system, every test frame; main alone: recall 59.36%, precision 85.29%, longest miss
2.9 s mean / 9.9 s max):**

| run | chain | `select` threshold | recall | precision | gate 3 |
|---|---|---|---|---|---|
| `c5b` | fused | 0.75 | 68.56% (+9.2) | 86.52% (+1.2) | FAIL (by 0.8 points) |
| `c9b` | fused | 0.55 | 70.24% (+10.9) | 86.41% (+1.1) | **PASS** |
| `c5b` | main | 0.70 | 68.49% (+9.1) | 86.37% (+1.1) | FAIL |

- **Diagnostic test sweep (not used to choose):** `c5b` fused beats `c9b` at every threshold, and
  keeps precision above main's 85.29% from 0.20 to 0.80 (e.g. 0.40: recall 73.99%, +14.6;
  precision 86.16%). `c5b`'s failure is the threshold rule: main's precision is 88.3% on
  `select` but 85.3% on `test`, so ">= main on select" picks a conservative threshold.
- Specialist outputs are 93-95% on the labelled ball, above main's own precision, so adding them
  raises system precision.
- Fused chain: recall by gap since the last sighting falls from 60-69% at 1 frame to under 20%
  at 2+ (frames at gap 2+ are ones the specialist already missed). Main chain holds 26-48% across
  gaps 1-15 but ends at the same total.
- Longest miss max stays 9.9 s: long gaps exceed the 15-frame window, the tracker's job (§7).
- PyTorch FP16, batch 1: about 8 ms per specialist call on the 3090 (not gate 4; TensorRT is step 5).
- Compare v1 (2026-10-12): best system setting +4.7 recall for −6.2 precision.

---

## 2026-10-15: ball temporal plan step 3, first heatmap specialist runs

Tag: `rtx-3090`. Scripts: `scripts/ball_temporal/heatmap_model.py`, `train_ball_temporal.py`.
Trained on `train` + `pool` (32,364 crops, `outside` excluded; hard `pool` positives ×3, 47,490
samples per epoch), batch 32, AdamW 5e-4, AMP, patience 8. Scored on `select` (5,016 crops).
Score = distance recall (15 px) averaged over the thresholds at which 1–10% of negative crops
fire. These are `select` numbers, not the test gates (step 4).

| run | input | best epoch / stopped | score (hard / easy) | recall at 5% neg FPR (hard / easy) | s/step | min/epoch |
|---|---|---|---|---|---|---|
| `c9b` | 9 ch (3 RGB) | 18 / 26 | **71.1%** (55.0% / 92.8%) | 72.6% (56.7% / 94.0%) | 0.56 | 14.3 |
| `c5b` | 5 ch (RGB + 2 diffs) | 23 / 30 (resumed at 11 with patience 16) | **71.3%** (54.8% / 93.4%) | 73.1% (56.7% / 95.2%) | 0.36 | 9.3 |

- Both plateau at about 70% (`c9b` from epoch 13, `c5b` from epoch 11); select loss rose while
  recall held (overconfidence, not lost recall). 5 and 9 channels are tied on `select`; 5 channels
  is about 1.6× cheaper per step, so it is the default candidate for step 4 unless the test gates
  separate them.
- `outside fire` stayed at 25–43%: windows centred on a main-detector sighting often contain a
  real ball the specialist finds, whether or not it is the labelled one.
- Earlier runs `c9`/`c5` (2026-10-13/14) are superseded: their selection metric was unstable and
  `outside` crops taught them to suppress real balls (see the step 2 correction above).

---

## 2026-10-13: ball temporal plan step 2, temporal crop dataset

Tag: `rtx-3090` machine, CPU only (8 workers). Script: `scripts/ball_temporal/build_ball_temporal_dataset.py`,
from the step 1 cache. 46,170 samples, 16 GB (one 640×1920 JPEG per sample: crops t−2 | t−1 | t,
quality 95), 6.4 min. Spot-checked by eye on preview sheets from a 2-sequence smoke run (SNGS-024,
SNGS-060): labels sit on the ball, hard positives are blur, balls in the air and balls in a
goalkeeper's hands, and negatives contain no ball.

| split | samples | hard | easy | outside | neg_hard | neg_random | hard frames sampled (any kind) | sum of repeat | GT-centred |
|---|---|---|---|---|---|---|---|---|---|
| train | 16669 | 0 | 13306 | 83 | 2438 | 842 | 61 | 16669 | 256 |
| pool | 16972 | 7563 | 4783 | 1194 | 2541 | 891 | 8692 | 32098 | 1806 |
| select | 5016 | 2006 | 1494 | 507 | 749 | 260 | 2486 | 5016 | 453 |
| test | 7513 | 3533 | 2018 | 499 | 1095 | 368 | 3994 | 7513 | 675 |

- **Hard-example set:** 7,563 hard positives from `pool` (×3 in training via `repeat`), out of
  8,719 hard frames. The rest are frames with no sighting in the last 15 frames (no crop), a
  ball cut ambiguously by the window (dropped), or the ball **outside** the runtime window.
- **`outside`:** about 13% of hard frames in `pool`, `select` and `test` put the labelled ball
  outside a window centred like the runtime. **Correction (2026-10-14):** many of these windows
  are centred on a *real* but unlabelled ball (a spare ball by the advertising boards; SNGS-038
  frames 124–150 are a long run of them), because the main detector's last sighting was that
  ball. Labelled empty, they taught the first training runs to suppress real balls and made the
  selection score count correct detections as false positives. Training now excludes them and
  scores false positives on `neg_hard`/`neg_random` only. They are a fusion/tracker problem
  (which ball is the match ball), not a specialist one.

---

## 2026-10-13: ball temporal plan step 1, main-detector cache

Tag: `rtx-3090`. Ultralytics 8.4.176, PyTorch 2.6.0+cu124. Guide: `docs/guides/BALL_TEMPORAL_GUIDE.md`.
Detector `runs/yolo26s_athlete_ball/best.pt`, imgsz 1280, FP16, batch 32, 4 decode threads. Source:
the extracted GSR `train` and `valid` splits in `data/datasets/SoccerNetGS/` (the guide's
`data/gsr/` was not used; the guide still says `--src data/gsr`).

- **Smoke test:** SNGS-021, 32 frames: output shape correct, no ball detected (kickoff frames,
  which every model misses). 111 ms/frame, mostly warm-up. A second check on SNGS-024, 480
  frames, gave **26 ms/frame**; 435 of 480 frames had a detection and the top one was within
  15 px of GT in 392.
- **Full run:** 115 sequences, 86,250 frames, about **30 min** wall time (first to last cache
  file timestamp).
- **Sanity checks:** split counts 57/33/10/15 as expected. `test` recall 59.36% against the
  ~59% measured on Kaggle 2026-10-12. `train` recall is clearly above the other splits, so
  hard examples come from `pool` only (plan decision A holds).

| split | sequences | frames | frames with GT ball | main recall (top ball) | hard frames | hard share |
|---|---|---|---|---|---|---|
| train | 57 | 42750 | 40234 | 84.32% | 6238 | 15.50% |
| pool | 33 | 24750 | 23187 | 61.63% | 8719 | 37.60% |
| select | 10 | 7500 | 7074 | 63.95% | 2492 | 35.23% |
| test | 15 | 11250 | 10178 | 59.36% | 4013 | 39.43% |

The hard-example set before oversampling is the `pool` count: **8,719 frames**.

---

## 2026-10-03 / 2026-10-05: first GPU runs, Path B batch end to end

Tag: `kaggle-t4`. Runner: `notebooks/path_b_eval.py`, 3 valid sequences × 100 frames. Full
report: `docs/results/PATH_B_EVAL_T4_2026-10-05.md` (the 2026-10-03 report had the same
detection and role numbers and was removed; its one extra figure, calibrate 479.9 ms/frame, is
recorded below). Latency work
since then is tracked in `docs/path_b/plans/OPTIMIZATION_PLAN.md`.

- **Phase 1b, tier 2 parity:** ORT GPU vs Ultralytics `.pt`, rectangular 736×1280: PASS,
  worst min IoU 0.999982, worst conf delta 2.0e-6, no count mismatches. The square variant
  was skipped (no valid reference, see 2026-09-26). The tier 1 detector engine is **not
  built**, so FP16 detector accuracy is still unmeasured.
- **Detection (pooled):** athlete R/P 97.94% / 94.71%; ball R/P **60.00% / 66.91%**, ball
  frame recall 60%, longest miss 4.0 s. Ball recall by GT box size: 10–20 px 56.4% (n=275),
  ≥20 px 100% (n=25). The small-ball gap is the case for the plan §5 ball specialist.
- **Roles on GT:** role accuracy 95.52%, team 98.22%; referee recall 81.77%.
- **GS-HOTA (jersey ignored, no refinement):** persons 58.95%, with_ball 57.75%.
- **Latency, sequential (2026-10-05):** 85.9 ms mean / 178.1 ms p95 per frame (11.65 fps).
  Detector 24.3 ms (ORT GPU, inference 17.6 ms). Calibration 37.5 ms mean with NBJW on
  TRT FP16 and K=5, down from 479.9 ms on 2026-10-03 once camera-parameter voting was turned
  off and propagation turned on.

---

## 2026-09-26 — Phase 1a: detector runtime, export, backend fallback

Tag: `dev-cpu`. Scope: plan §12 Phase 1a — everything that can be closed without a GPU.
**No latency numbers are recorded in this entry**, deliberately: §1.4's budget is a GPU
budget, and CPU timings would not be comparable to it in any direction. Phase 0 (`perf.py`,
CUDA events, NVML) has not been built, so there is also no instrumentation to record them
with yet.

### What was built

| Artifact | Status |
|---|---|
| `scripts/path_b/detector/export_athlete_detector.py` | working; both variants exported |
| `scripts/path_b/detector/build_trt_engine.py` | written; **unverified** (no GPU) — exits 2 with an actionable message |
| `scripts/path_b/detector/parity_gate.py` | working |
| `gsr_pipeline/runtime/{postprocess,ort_runner,trt_runner,backend}.py` | tiers 2–3 working; tier 1 unverified |
| `gsr_pipeline/detect_athlete.py` (`AthleteBallDetector`) | working |
| `evaluate_detection.py` 2-class mode, `--start_frame`, `--backend` | working |
| `tests/` (28 tests) | all passing |

Exported artifacts (`runs/yolo26s_athlete_ball/`):

| File | Input | Output tensor |
|---|---|---|
| `best_736x1280.onnx` | 1×3×736×1280 | `(1, 6, 19320)` |
| `best_1280x1280.onnx` | 1×3×1280×1280 | `(1, 6, 33600)` |

`6 = 4 box + 2 classes`; 19320 = 92·160 + 46·80 + 23·40, i.e. strides 8/16/32 over
736×1280, which confirms the head layout rather than assuming it.

### Correction: the head is not NMS-free

The plan claimed an "NMS-free end-to-end head (`nms: null`)". Loading the checkpoint shows
`Detect`, `end2end=False`, `reg_max=1`, `max_det=300`. `nms: null` in `args.yaml` is an
unset export argument, not evidence. NMS is therefore required and runs host-side in torch
(`torchvision.ops.batched_nms`), shared by every backend tier — decision 7 of 2026-09-26.
Plan §3, §3.2, §3.3, §3.5 and §1.4 were corrected.

### Preprocessing: the parity-critical finding

Matching Ultralytics' letterbox is not a formality. Measured on SNGS-021 frame 200 against
Ultralytics `.pt` at 736×1280 — 17 boxes on both sides in every variant:

| Resize path | mean IoU | min IoU | max conf delta |
|---|---|---|---|
| torch bilinear, `antialias=True` | 0.98840 | 0.95707 | 0.011980 |
| torch bilinear, `antialias=False` | 0.99709 | 0.97848 | 0.032877 |
| **`cv2.resize` INTER_LINEAR on uint8** | **1.00000** | **1.00000** | **0.000001** |

The intuition is backwards here: `cv2.INTER_LINEAR` does **not** antialias when
downscaling, so enabling antialiasing moves *away* from the reference. `preprocess` now
takes the cv2 path for numpy input (exact) and `antialias=False` for tensor input (the
GPU path, 0.997 — to be re-gated in Phase 2 when GPU preprocessing actually exists).

### Parity gate (§3.5) — tier 3, ORT CPU

**SNGS-021, open play (frames 168–749, 582 frames), scored end-to-end through
`evaluate_detection.py --path b`:**

| Metric | Ultralytics `.pt` (reference) | runner + ORT CPU | delta |
|---|---|---|---|
| athlete recall / precision | 96.24% / 94.26% | 96.24% / 94.26% | **0.0000 pts** |
| ball recall / precision | 78.60% / 71.27% | 78.60% / 71.27% | **0.0000 pts** |
| ball frame recall | 78.87% | 78.87% | 0.0000 |
| longest consecutive ball miss | 22 frames (0.88 s) | 22 frames | 0 |
| athlete TP/FP/FN | 8729 / 532 / 341 | 8729 / 532 / 341 | identical |
| ball TP/FP/FN | 459 / 185 / 125 | 459 / 185 / 125 | identical |

Not "within 1 point" — **identical counts**. Gate passes with the entire tolerance unused.

This also reproduces `DETECTOR_AND_DATA_BLOCKERS.md` §2, which reported 79% / 71%
open-play ball recall/precision and a 22-frame longest gap for this model at conf 0.15.
Reproducing it required the new `--start_frame 168`: the kickoff (frames 0–167, ball
static, white-on-white, occluded) is missed by every model at every threshold and drags
whole-sequence ball recall down by roughly 20 points, hiding the difference the gate exists
to measure.

The reference side runs at the **training config's** `iou=0.7`, `max_det=300`, not
`detect.py`'s Path A `iou_threshold=0.45`. Scoring against the wrong NMS setting would have
measured the setting rather than the runner.

**Box-for-box, 5 sequences, rectangular 736×1280, ORT CPU** (`scripts/path_b/detector/parity_gate.py`;
thresholds min IoU ≥ 0.99, max conf delta ≤ 0.01, zero count or class disagreements):

| Sequence | boxes | count mismatches | min IoU | max conf delta | class disagreements |
|---|---|---|---|---|---|
| SNGS-021 | 102 | 0 | 0.999994 | 0.00000095 | 0 |
| SNGS-022 | 141 | 0 | 0.999993 | 0.00000137 | 0 |
| SNGS-033 | 44 | 0 | 0.999990 | 0.00000113 | 0 |
| SNGS-047 | 134 | 0 | 0.999987 | 0.00000215 | 0 |
| SNGS-090 | 88 | 0 | 0.999991 | 0.00000077 | 0 |

**The square 1280×1280 variant has no valid reference, and cannot be parity-tested this
way.** Ultralytics' predictor uses `LetterBox(auto=True)`, which pads only to a stride
multiple: asked for `imgsz=(1280, 1280)` on a 1920×1080 frame it still feeds the model
`(1, 3, 736, 1280)`. Verified directly — `(736,1280)`, `(1280,1280)` and `1280` all produce
the same 736×1280 tensor.

A first run of the gate did not check this and reported the square variant as FAIL (up to
19 count mismatches per sequence, one min IoU of 0.000000). That failure was **an artifact
of comparing a 1280-tall ONNX against a 736-tall reference**, not a defect in the runner.
`parity_gate.py` now probes the reference's actual input shape and skips the variant with
an explanation rather than emitting a FAIL that implicates the runner.

Consequence for plan §3.4: **square vs. rectangular is an accuracy question, not a parity
one.** It has to be settled by scoring both against ground truth with
`evaluate_detection.py`, plus a speed comparison on a GPU. Neither is done. Phase 1a
establishes only that the rectangular export is numerically faithful to the reference.

### Backend fallback

Verified live on `dev-cpu`: tier 1 rejected (`no CUDA device`), tier 2 rejected
(`no CUDA device`), tier 3 selected, with a WARNING naming the degraded mode. Every
rejection carries its reason, so a host that silently lands on CPU is diagnosable from the
log rather than from a stopwatch.

The paths that need a real GPU are covered by fake-backend unit tests instead
(`tests/test_backend_selection.py`): TensorRT preferred when present, sidecar mismatch
demoting to ORT GPU without taking the service down, a missing engine reported with the
command that fixes it, warm-up failure rejecting a tier that loaded but cannot infer, and a
pinned tier raising rather than silently falling back.

Artifact contract refusals, all tested: wrong class list, embedded NMS (would
double-suppress), ONNX/sidecar checksum drift, missing sidecar, unknown output layout.

### Not done — carried to Phase 1b (needs a CUDA host)

1. Build a TensorRT engine and run `scripts/path_b/detector/build_trt_engine.py` for real.
2. Parity gate on tier 1 (TRT FP16) and tier 2 (ORT GPU). **FP16 is the one still-open
   accuracy risk**: it is the first thing that would damage ball recall, and it is
   completely unmeasured. Tier 3 parity says nothing about it.
3. Force each fallback live, including a genuinely mismatched sidecar.
4. Decide square vs. rectangular. Two separate measurements, neither done: **accuracy**
   (score both exports against GT — the square variant cannot be parity-tested against
   Ultralytics at all, see above) and **speed** (the ~44% padding saving is a GPU claim).
   Phase 1a establishes only that the *rectangular* export is faithful to the reference.

### Notes

- CPU inference is ~2 s/frame at 736×1280 on `dev-cpu`, consistent with the blockers doc's
  0.73 s/frame on a different CPU. This is why the box-level gate runs on frame subsets
  while the scored gate runs the full open-play span of one sequence.
- Phase 1a ran **before** Phase 0, at the user's direction. Nothing here imports `perf.py`,
  so the reordering is safe, but it means this entry carries no perf baseline.

### Code review and fixes (2026-09-27), before closing Phase 1a

Six findings against the Phase 1a diff (`evaluate_detection.py`'s Path B additions,
`gsr_pipeline/runtime/`, `detect_athlete.py`, the three `scripts/*.py`); the other three
findings from the same pass were on unrelated pre-existing code outside Phase 1's scope and
are not addressed here. All six verified against the actual code before fixing, then
re-verified after (28/28 tests pass; the parity gate re-run below reproduces the same
numbers as the original run).

1. **`evaluate_detection.py` F1 truthiness bug.** `if recall and precision else None` used
   truthiness instead of `is not None`, so a total miss (`recall=0.0, precision=0.0` — a
   real, computable F1 of 0.0) printed "n/a" instead of "0.0%", silently hiding a class
   that was missed entirely. Confirmed by direct evaluation: the fixed code correctly
   distinguishes "undefined" (no GT and no predictions) from "zero" (a genuine miss).
   Fixed with explicit `is None` checks and an explicit 0.0 case for the 0/0 harmonic mean.
2. **`evaluate_detection.py` no check on `cv2.imread` failure.** A missing or corrupt
   frame file silently became `None`, which would fail inside `preprocess()` on Path B with
   a confusing `AttributeError` instead of naming the bad file. Now raises
   `FileNotFoundError` naming the exact path.
3. **`parity_gate.py` used per-row `argmax` instead of Hungarian (one-to-one) matching.**
   `evaluate_detection.py`'s own `match()` already uses `linear_sum_assignment` for the
   documented reason — two nearby boxes (routine on a soccer pitch) can both have their
   highest IoU against the same counterpart under argmax, stealing a true match and
   producing a spuriously low `min_iou` / high `max_conf_delta`, i.e. a false FAIL on
   numerically identical detectors. Fixed by importing `_iou_matrix` from
   `evaluate_detection.py` (removing a duplicate local copy — finding 4) and matching with
   `linear_sum_assignment`. Re-run on 3 sequences after the fix: identical PASS, identical
   min IoU/max conf-delta figures to before, confirming this was a robustness fix rather
   than a behaviour change on this clean data.
4. **Duplicate `iou_matrix` in `parity_gate.py`** vs. `evaluate_detection.py`'s `_iou_matrix`
   — the two could drift independently. Removed in favour of the shared one (see 3).
5. **`build_trt_engine.py --fp32` wrote to the same filename `select_backend()` always
   loads as the FP16 tier** (`ModelArtifact.engine_path` is hardcoded to `..._fp16.engine`).
   An operator debugging an FP16 accuracy issue with `--fp32` would get an FP32 engine
   silently served as "tensorrt, FP16" with no indication in the logs. Fixed: `--fp32`
   without an explicit `--engine` now writes to a `_fp32.engine` name instead, with a
   printed note that this file is deliberately outside what `select_backend()` will find.
6. **`ort_runner.py`'s `_infer_bound` allocated a fresh output tensor (`torch.empty`) on
   every call**, unlike `TrtRunner`, which preallocates once — a CUDA allocation on every
   frame of a live stream on the ORT-GPU tier, against the codebase's stated "allocate
   once" design (plan principle 4). Fixed: the output buffer is now allocated once in
   `__init__` and reused. **Unverified on real hardware** (no GPU on this machine, same as
   the rest of tier 2) — reviewed and compiled, not executed.

All fixes re-verified: `pytest tests/` 28/28 pass; `evaluate_detection.py --path b` spot
check shows a correct non-"n/a" F1; `parity_gate.py` re-run on 3 sequences reproduces PASS
with the same figures as the pre-fix run.

**Phase 1a is closed as of 2026-09-27.** Everything CPU-verifiable in plan §12's Phase 1a
scope is built, gated, tested and reviewed. The Phase 1b items above (a CUDA host) remain
open and are unaffected by this review — findings 5 and 6 touch that code but could only be
reviewed, not run, here.

## 2026-11-21 -- Phase 3c students (docs/results/PIPELINE_IMPROVEMENT_1_PHASE3C.md)

| test | ball R / P | athletes F1 |
|---|---|---|
| live detector | 56.19% / 86.68% | 95.35% |
| detector student (5 ch, teacher labels) | 68.23% / 91.12% | 96.74% |
| main + c5c (gate 3) | 69.47% / 86.51% | |
| main + c5c student (gate 3) | 71.64% / 86.60% | |
| detector student, teacher cutoff 0.3 | 66.66% / 94.68% | 96.82% |
| main + c5c student, cutoff 0.3 (gate 3) | 70.81% / 86.67% | |
| main + T2 on 640 crops, untrained (gate 3) | 69.42% / 86.70% | |

## 2026-11-21 -- Phase 3d step 1: live decode ceiling (docs/results/PIPELINE_IMPROVEMENT_1_PHASE3D.md)

CPU, Phase 3b's cached teacher candidates. test ball R / P: whole-clip decode 89.44% / 93.51%; live window
(25 past + 2 ahead) 88.68% / 93.26%; past only 86.65% / 94.07%; 10 ahead 89.37% / 93.36%. Ball within the
top 5 candidates: 93.7%; top 1: 87.5%.

## 2026-11-22 -- Phase 3d steps 1b-2 (docs/results/PIPELINE_IMPROVEMENT_1_PHASE3D.md)

`rtx-3090`. Live decode knob tuning: no gain (test 88.68%); live decode lag-tolerant 92.26% (whole clip 92.94%).
Detector student t-1, t+1 at 1280: ball 69.88% / 94.00%, top-5 candidates 79.4% (T2 at 1920: 93.3%), through the
live decode 71.14% / 94.10%. At 1920 (2 epochs): ball 70.86% / 94.40%, top-5 83.8%, live decode 67.92% /
94.97%. Live detector through the live decode: 62.94% / 85.99%. TRT FP16 network latency: 5-ch 1280 3.35 ms median / 3.42 p95; 5-ch 1920 3.45 /
5.75-6.31 ms.

## 2026-11-22 -- Phase 3d: end-to-end GS-HOTA, T2 live ball + 1920 student (docs/results/PIPELINE_IMPROVEMENT_1_PHASE3D.md)

Tag: `rtx-3090`. Accuracy only. 15 `test` seqs, jersey off, batch role vote, calibration K 5 inline.
GS-HOTA with ball: today 50.39%; live detector + T2 ball 50.74%; 1920 student + T2 ball **54.16%** (DetA 57.13%,
AssA 53.64%). Without SNGS-050: 52.90% -> 56.58%.

## 2026-11-22 -- Phase 3d: identity loss in GS-HOTA (docs/results/PIPELINE_IMPROVEMENT_1_PHASE3D.md)

Tag: `rtx-3090`, accuracy only. 1920 student + T2 ball, 15 test seqs. Perfect role + team per track: 54.16% ->
65.05% (jersey ignored). Jersey scored (official): 25.03%; perfect jersey 65.41%. Detection improvement closed
tentatively (user).


## 2026-11-22 — Crop model c1 (OSNet x1.0, 256x128) end to end, official GS-HOTA

Tag: `rtx-3090`, accuracy only. Variant C detections/tracks; settings chosen on select, frozen for test.
Crop roles + teams + jersey: test 60.60%. + larger-margin side naming + track merge on role/team/jersey (batch):
select 71.93%, **test 69.45%** (w/o SNGS-050 69.71%; DetA 69.00%, AssA 70.08%). Today 31.58%, step-2 colour +
EasyOCR 32.15%. Report: data/outputs/downstream/crop_model/e2e/c1_osnet_256_best/report.md. Not wired into the pipeline.

## 2026-11-22 — Crop model c2 (OSNet x1.0, 384x192) end to end

Tag: `rtx-3090`, accuracy only. Best setting (larger-margin sides + track merge): select 72.15%, test 69.26% (w/o SNGS-050
69.51%); c1 at 256x128: 71.93% / 69.45%. Tie; the larger input buys nothing end to end.

## 2026-11-23 — Crop model c1, online (causal) side naming + track merge

Tag: `rtx-3090`, accuracy only. Test, official: live feed 53.71%; stored record after corrections 65.60% (online
merge) / 63.84% (no merge); batch 69.45%. Report: data/outputs/downstream/crop_model/e2e/c1_osnet_256_best/online_report.md.

## 2026-11-23 — Downstream work closed; best live pipeline documented

Best live-capable configuration (offline replay, not built into gsr_pipeline): official test GS-HOTA 65.60% stored
record, 53.71% emitted feed; batch 69.45%; today 31.58%. docs/architecture/BEST_PIPELINE.md,
docs/results/DOWNSTREAM_CROP_MODEL.md. Next: tracker (downstream plan step 5).

## 2026-11-23 — Tracker replay (downstream step 5)

Tag: `rtx-3090`, accuracy only. 24 trackers on variant C's saved raw detections, c1 downstream, chosen on select.
ByteTrack match_thresh 0.8 -> 0.9 wins all outputs. Test, official: online stored 65.60% -> 67.03%, live feed
53.71% -> 54.48%, batch 69.45% -> 70.30%. Camera-motion compensation from calibrator H hurts (-4 to -7 pp).
Reports: data/outputs/downstream/tracker/report_round{1,2}.md. Config not changed (needs sign-off).

## 2026-11-23 — Calibration replay (calibration plan steps 0-5)

Tag: CPU only, accuracy only. Sub-pixel keypoints + offset, point + line refinement, shared camera centre, anchor
smoothing (+ tracks +-8 for stored / batch). Chosen on select, frozen. Test, official: batch 70.30% -> 75.05% (w/o 050
70.65 -> 74.91), online stored 67.03% -> 71.49% (67.35 -> 71.31), live feed 54.48% -> 56.99% (54.52 -> 56.61). Anchor
fit 11 ms median, 37 ms worst p95 (Python, CPU). Not wired in. docs/results/CALIBRATION_IMPROVEMENT.md.

## 2026-11-23 — Live budget set to 24 fps (41.7 ms); calibration CPU check

Tag: CPU only. Anchor smoothing 0.17 / 0.32 ms p50 / p95 per frame; camera fit 7.5 / 12.5 ms per anchor (every 5th frame,
worker); camera-centre refit 115 / 160 ms (worker, early in a clip). Live feed with anchors 3 frames late: test 56.77%
(0 late: 56.99%, today 54.48%). The full adopted stack is not yet profiled on the GPU.

## 2026-11-23 — SoccerNet's scorer (sn-trackeval) on our 15 test clips

Tag: CPU only. Batch, same predictions: 70.30 -> 64.03 (before calibration work), 75.05 -> 68.27 (after). Earlier
"official" numbers are the repo scorer. GSR test clips are training data for student, T2 and c1: no valid benchmark
score on them. docs/results/CALIBRATION_IMPROVEMENT.md section 6.

## 2026-11-24 — Blank-jersey rule, clean submission prep

Tag: CPU scoring, `rtx-3090` smoke tests. Blank-jersey rule: select 75.98 -> 77.30, test 68.27 -> 67.56 (sn-trackeval), not
adopted. Submission inference 119 s per 750-frame clip. Detector training at 1920 batch 6 does not fit beside a 7.6 GB process.

## 2026-11-24: full-match inference (Barcelona 4-0 Man City 2016), mock dataset

`scripts/mock_data/infer_match.py` + `compile_match.py` -> `data/mock_dataset` (predictions, no ground truth, so no accuracy number).
145,958 frames, 80,856 labelled (55%). Failures of the 75.05 pipeline on this unseen match: crop-model roles wrong (repaired per match),
70.7% of jersey boxes repeat a team-mate's number (blanked), 23% of keyframes with >= 8 athletes implied a camera centre > 15 m off
(21.5% physically impossible: `calib_replay.build` skips `fit_cam` when `decompose` fails). compile_match fixes the centre for the whole
match, fits rotation + zoom only and rejects keyframes that disagree with the keypoints: labelled 70,633 -> 80,856 frames, off-pitch
objects dropped 47,647 -> 1,071, objects outside the pitch 1.66% -> 0.25%. Not tried on the GSR clips.

## 2026-11-24: calibration repair + whole-clip centre, batch test 75.05 -> 76.60 (repo scorer)

Offline replay, CPU. select 78.36 -> 78.35; test w/o SNGS-050 74.91 -> 76.37. Live 56.99 -> 57.28. `docs/results/CALIBRATION_IMPROVEMENT.md` §9.

## 2026-11-25: track-id ceiling of the 76.60 batch pipeline

CPU, offline, repo scorer. Perfect ids before the votes: test 76.60 -> 84.34, select 78.35 -> 84.71. Swaps fixed only: 80.35 / 80.63;
breaks fixed only: 78.32 / 81.03. `docs/results/DOWNSTREAM_CROP_MODEL.md` step 6.1.

## 2026-11-25: OC-SORT / compensation / pitch-metre tracking, batch replay

CPU, offline, repo scorer. Test: today 76.60; OC-SORT 77.30; + optical-flow compensation 77.51 (ByteTrack 77.54); ByteTrack in pitch metres 79.77 (select
80.01, strict select pick is OC-SORT 80.15). Not adopted yet. `docs/results/DOWNSTREAM_CROP_MODEL.md` step 6.3.

## 2026-11-29: pitch-metre tracking adopted for the batch pipeline; not for the full match

`run_submission.py` write: calibration first, then ByteTrack in pitch metres (4 m, match 0.9, memory 3); SNGS-027 end to end 69.31 vs the
old saved output's 60.01 (people only, repo scorer; the old output also predates the calibration fix). Tried in `compile_match.py`
(Barcelona-Man City): ids 27,338 -> 72,025, boxes in 250+ frame tracks 54% -> 27%, because the merge is off when jerseys are untrusted
(67.9% duplicates); reverted there. Full-match diagnosis: the crop model's role head calls City's kit goalkeeper (~390k boxes,
repaired by the kit rule), jersey digits fail on the kit fonts, ~3 of 12 sampled dropped live frames are normal wide shots
(201 of 369 live shots dropped; 18.6 of 72.5 min lost inside kept shots). All GSR data is 9 Swiss Super League games: domain shift.

## 2026-11-30: role auto-labeller on GSR (training labels for unlabelled footage)

CPU. Colour-only kit clustering, test (box level): players 99.5% P / 95.6% R, team split 97.8%; goalkeeper 84.3 / 82.8, referee
66.2 / 89.7. Goalkeeper vs referee needs a person (few tracks per clip). `docs/results/ROLE_AUTOLABEL.md`.

## 2026-11-30: jersey labeller (SoccerNet legibility + PARSeq), checked on GSR

GPU, 2 min. Per crop 39-67% precision (fixed torso crop instead of the paper's pose crop); with a per-track majority filter: test 98.7%
precision on 12.6% of crops, 154 of 248 numbered tracks. `docs/results/JERSEY_OCR_LABELLER.md`.

## 2026-11-30: jersey labeller with a pose-guided torso crop

yolo11n-pose torso crop: per crop test 66.5% -> 71.2%; with the track filter at the strictest select target, test 99.4% precision on
10.0% of crops (132 of 248 numbered tracks); fixed box 97.0%. `docs/results/JERSEY_OCR_LABELLER.md`.

## 2026-12-03: goalkeeper / referee per kit group (full-match plan step 4)

GSR mini-matches (one per game and split), CPU + a GPU jersey pass. Test, box level: goalkeeper 84.3/83.1 -> 84.2/89.6 (P/R),
referee 67.2/94.0 -> 82.8/93.6, players 99.5/96.1 -> 99.5/98.1. Crowd rule (>= 4 at once = a team) carries most of it; jersey
numbers add nothing on GSR. `docs/results/ROLE_AUTOLABEL.md` step 4.

## 2026-12-04: Ultralytics VLM (vlm-4b) pilot on GSR

Hosted API, per frame. Roles on 200 frames (P / R): player 92.3 / 91.3, goalkeeper 78.4 / 86.6, referee 91.6 / 78.2, ball 88.9 / 72.3.
Jersey numbers via 99 prompts: 45.1% right on matched boxes: not usable. `docs/results/VLM_PILOT.md`.

## 2026-12-04: why SNGS-023 is the worst test clip (54.66 vs 79.77 mean)

CPU, oracle decomposition over the adopted batch chain. Pure calibration: the location oracle alone gives +26.5 pp (54.7 -> 81.2);
role / team / id / box oracles move it under 1 pp. Pitch error median 1.31 m (p90 3.05 m) against 0.28-0.51 m on the other 14, while
its image-space detection is the best of the set (athlete 97.5 R / 99.0 P, ball 97.5 R, roles 100%). Present in the raw NBJW H
(1.53 m) — repair and smoothing only reach 1.33 m. Cause: a tight zoom with almost no line intersections; keypoints are 16.9 px off
(7-9 px on good clips) and span 668 px of image width (1060-1568 px elsewhere). `docs/results/SNGS023_DIAGNOSIS.md`.

## 2026-12-04: Qwen3-VL-8B-Instruct (local) pilot on GSR crops

RTX 3090, 5.8 min, 3,173 crops. Roles (P / R): player 98.1 / 96.1, goalkeeper 72.7 / 77.6, referee 75.4 / 88.7. Numbers: 44.3% right
where answered. Not adopted. `docs/results/VLM_PILOT.md`.

## 2026-12-04: Grad single-stage jersey model vs Koshkina readers on GSR

RTX 3090, 4.2 min, 54,347 crops. Per crop at uncertainty <= 0.3: 93.2% right (Koshkina 71.2%). Track filter, test: Grad 98.1% on 17.4%
of crops (223 tracks); Koshkina 99.4% on 10.0% (132); both agree 99.1% on 13.8% (208), adopted. `docs/results/JERSEY_OCR_LABELLER.md`.

## 2026-12-05: footage labeller on 330 SoccerNet windows (full-match plan step 5)

RTX 3090. Inference + calibration with the 79.77 chain: about 2.8 min per window. Split by match: train 49 / val 6; 11 Barcelona or City matches held out.

- **Roles and teams** (GSR test unless noted):
  - Shade-normalised kit histogram: equal to the old one (select F1 84.0 vs 84.5, test 87.4 vs 86.0).
  - One referee in open play, extra referees left unlabelled: referee precision 78.8 → 90.2%, players 99.2%.
  - Goalkeeper / referee by motion (≥ 20% of positions in a box and ≤ 40 m covered): 94.4% of boxes right. Kept only where it agrees with kit groups: 100% on select and test, 85% kept.
  - Graphics corners: 1.85% of boxes.
  - Windows (train + val): 84% of boxes labelled. Checks: > 4 referees 0.00%, > 12 per team 0.96%, > 3 goalkeepers 0.05% of frames.
- **"Other"** = off the pitch + kit unlike everyone on it + Qwen3-VL-8B asked what the person wears (bib or clothes on ≥ 4 of 5 crops). Val: 19 of 32 candidates kept, all right by eye.
- **Jersey labels:**
  - Looser thresholds + the track's number copied to crops with legibility ≥ 0.5: GSR test 99.1 → 96.9% precision, 4,603 → 7,416 crops, 208 → 246 of 248 tracks.
  - Qwen check (≥ 2 answers on another number → track dropped) queued.

`docs/architecture/FOOTAGE_LABELLER.md`.

## 2026-12-05: jersey decision over a track: pooled crop model, Qwen as a second reader

GSR boxes and tracks, every 5th frame, crop model c1_osnet_256; settings chosen on select. Test track F1:

| decision | F1 | precision | recall |
|---|---|---|---|
| today (confidence vote) | 83.9% | 74.8% | 95.6% |
| digit log-probabilities pooled over crops with legibility ≥ 0.3, legibility-weighted | 90.7% | 87.3% | 94.4% |
| pooled + Qwen veto (select prefers pooled alone) | 93.0% | 95.3% | 90.7% |
| number only when pooled and Qwen agree | 91.3% | 98.6% | 85.1% |

The crop model's own "no number" output does not help as a weight: its digit heads never saw unnumbered crops. Not wired into the pipeline yet. `docs/architecture/FOOTAGE_LABELLER.md` §7.

## 2026-12-05: footage labels finished (330 windows)

- **Jersey v1** (looser thresholds + copy): 157,682 of 777,877 crops read (20.3%), 19,769 numbered tracks.
- **Jersey v2** (Qwen check, ≥ 2 answers on another number → track dropped): 141,315 crops, 18,205 tracks (7.9% vetoed).
- **"Other"** on train: 20 of 161 candidates kept, about 18 right by eye. With val that is 39 tracks: too few, so GSR has to carry the class.

Qwen check ran in about 40 min on an RTX 3090. `docs/architecture/FOOTAGE_LABELLER.md`.
