# Calibration: diagnosis and offline improvement (2026-11-23)

Plan: `docs/plans/CALIBRATION_IMPROVEMENT_PLAN.md`. Scripts: `scripts/downstream/calibration/`. Reports:
`data/outputs/downstream/calibration/replay_*.md`. Official GS-HOTA (jersey scored, with ball), best tracker and crop
model c1 (`docs/architecture/BEST_PIPELINE.md`). **Offline replay on CPU; nothing is wired into `gsr_pipeline`.**

## Headline (`test`)

| output | before | after | w/o SNGS-050 before | after |
|---|---|---|---|---|
| batch | 70.30 | **75.05** | 70.65 | **74.91** |
| stored record | 67.03 | **71.49** | 67.35 | **71.31** |
| live feed | 54.48 | **56.99** | 54.52 | **56.61** |

`select` (used to choose): batch 73.16 -> 78.36, stored 68.76 -> 73.54, live feed 56.61 -> 59.60.

## 1. Where the score was lost

Replacing one thing at a time by the labels (`test`, stored record): positions +12.1, track ids +3.1, jersey and team
labels +1.3, missed people +1.2, ball +0.6. Live feed: positions +9.3, team +7.8, ids +3.8. Athlete position error: mean
1.16 m, 27% above 1 m, 10% above 2 m.

What did not explain it (2 test clips, batch, today 69.42): NBJW on every frame 69.43; tighter RANSAC 20 / 10 / 5 px
68.92 / 68.01 / 66.10; the GSR winner's network 68.00. The dataset's own camera gave 79.35.

Ceilings on all 15 test clips (batch): camera fitted to human-drawn pitch lines 74.64; dataset camera 78.89. The dataset
camera fits the human lines worse than ours does (median 0.21 m vs 0.16 m), so some of that gap looks like label error.
The labelled positions are a moving average over about +-8 to 10 frames, which is why smoothing positions scores.

## 2. What changed

1. **Sub-pixel keypoints and pixel offset.** Keypoints sat on a 4-px grid. Peaks are refined and shifted by
   (1.5, 3.5) px in 1080p. 1.5 px is the heatmap cell centre; the rest of the vertical shift is empirical, and `select`
   is flat from 2.5 to 3.5 px. Our box bottoms match the labels to about 1 px, so the boxes are not the cause.
2. **Refinement on points + lines**, only on observations within 50 px of the RANSAC fit. Without that gate mislabelled
   points drag the fit away (SNGS-027: 58.8 -> 44.0).
3. **One camera centre per clip.** The broadcast camera does not move, so rotation and zoom are fitted around a
   shared centre (soft, 0.5 m), re-estimated after 8, 16, 32, 64 and 128 anchors from past anchors only.
4. **Anchor smoothing.** Nearby anchors, carried to frame t by camera motion, are averaged with outliers rejected.
5. **Track smoothing** +-8 frames, stored and batch only.

| step, cumulative (batch) | select | test |
|---|---|---|
| today | 73.16 | 70.30 |
| replay's refit of today's method (every 5th frame, CPU) | 73.23 | 70.52 |
| sub-pixel + 1.5 px offset | 73.94 | 71.36 |
| + lines | 74.32 | 71.32 |
| + camera centre, offset (1.5, 3.5) | 76.63 | 72.32 |
| + smoothing, past 25 frames (**live setting**) | 77.45 | 73.42 |
| smoothing +-25 instead | 77.65 | 74.48 |
| + tracks +-8 (**stored / batch setting**) | 78.36 | 75.05 |

Smoothing alone (+-25, tracks +-8) on today's fit: 75.46 select, 73.31 test (w/o SNGS-050 73.50). So about 60% of the
batch gain on `test` is smoothing. Not adopted: whole-clip camera centre (equal), other line weights, tighter centre
prior. Track smoothing without anchor smoothing loses 2 pp on `test` with the camera fit, probably because single bad
anchors leak into neighbouring frames (not checked further).

## 3. Per clip and cost

Batch, before -> after: 050 65.3 -> 76.9, 047 82.7 -> 92.2, 054 75.9 -> 83.5. Two clips lose: **026 74.5 -> 72.5** (live
feed 50.7 -> 46.9) and 030 78.4 -> 77.8 (live feed 51.2 -> 50.4). Cause not diagnosed; plan step 6.

Fit time per anchor (CPU, Python, 10 processes in parallel): median 11 ms, p95 up to 37 ms; today 0.2 ms. Once every
5 frames, on the calibration worker. Five anchors per clip also re-estimate the camera centre; the same step over the
whole clip took about 0.4 s, so live it must run off the fast path. Quiet-machine timing: §5.

## 4. Caveats

- About 0.2 of the batch gain comes from the replay (fixed every-5th-frame CPU NBJW), not the method.
- The live replay treats the anchor at frame t as available at t. Async NBJW takes about 2 frames; the fixed 2-frame live
  delay may cover it, unmeasured.
- Roles, teams, jerseys, ids and side naming stay as saved; better positions could also change side naming.
- `test` was diagnosed (§1) before this work. Settings came from `select` only, over 30+ variants there; the frozen
  settings were then run once on `test`, with the ablations above for reporting only.

## 5. Live budget, CPU half (2026-11-23)

Budget: 24 fps, 41.7 ms per frame, plus the fixed 2-frame delay. `live_budget_check.py`, frozen live setting, one thread, no
other load; CPU only.

| cost | p50 | p95 | max | how often |
|---|---|---|---|---|
| anchor smoothing | 0.17 ms | 0.32 ms | 1.5 ms | every frame, in the loop |
| camera fit | 7.5 ms | 12.5 ms | 22.1 ms | every 5th frame, worker |
| camera-centre refit | 115 ms | 160 ms | 190 ms | 5 times in the first 128 anchors (~27 s), worker |

Live feed GS-HOTA when the newest usable anchor is L frames old (a calibration taking D frames with the 2-frame delay gives
L = D - 2):

| L | select | test | test w/o SNGS-050 |
|---|---|---|---|
| today | 56.61 | 54.48 | 54.52 |
| 0 | 59.60 | 56.99 | 56.61 |
| 1 | 59.59 | 56.95 | 56.58 |
| 2 | 59.58 | 56.86 | 56.49 |
| 3 | 59.57 | 56.77 | 56.39 |
| 5 | 59.54 | 56.57 | 56.19 |

Not covered: interference with the frame loop's Python thread (the fit holds the interpreter lock for part of its time), a centre refit
delaying the next anchors, and everything on the GPU (plan step 10).

## 6. SoccerNet's own scorer (sn-trackeval), 2026-11-23

**Correction:** "official GS-HOTA" above and in earlier documents means this repo's `evaluate.py` with the jersey scored. SoccerNet's scorer
gives lower numbers on the same predictions (15 `test` clips, batch, `scripts/downstream/submission/make_codabench.py`):

| | repo scorer | sn-trackeval |
|---|---|---|
| before calibration work | 70.30 | **64.03** |
| after | 75.05 | **68.27** (DetA 58.11, AssA 80.23) |

Differences in rules: sn-trackeval pools the clips, ignores the ball, scores a player's jersey even when the label has none (predicting
a number is then a miss), and counts frames we leave empty; the repo scorer does none of these. The split between them was not measured. We
output a jersey for 99% or more of player boxes; labels have none for 50% (021), 44% (033), 29% (044), 4% (047).

The 49 GSR test clips (the codabench test phase) are in the training data of the 1920 student (10,879 training images), T2
(12,250) and crop model c1 (`pool` -> train). Scores on them from these weights are not a valid benchmark result.

## 7. Blank jerseys (2026-11-24, not adopted)

`scripts/downstream/submission/jersey_abstain.py`, sn-trackeval's HOTA (harness reproduces 68.27). Rule chosen on select among
840 (vote confidence >= 0.97, winner >= 20 and >= 0.2 per crop): select 75.98 -> 77.30, **test 68.27 -> 67.56** (w/o
SNGS-050 67.42 -> 66.64; 047 90.0 -> 81.9, 040 74.6 -> 70.2). Does not transfer; today's vote stays.

## 8. Clean codabench submission (2026-11-24)

Games: train 4, 6, 9; valid 2, 3, 5; GSR test 7, 8, 11. GSR test shares no game with train or valid. **Our select / test clips share games
with the valid clips in the training pool, so they are not match-disjoint and are optimistic for a new match.**

Clean retraining without the 49 clips: detector student from `runs/yolo26s_athlete_ball` (trained on GSR train) on GSR
labels, 22,500 images / 90 clips, no pseudo-labels (their teachers trained on the 49 clips); crop model `--exclude_gsrtest`, 220,569
crops / 90 clips. `scripts/downstream/submission/run_submission.py` generates the zip (its write step tracks in pitch metres since
2026-11-29, `DOWNSTREAM_CROP_MODEL.md` step 6.3; the fidelity check below predates that); with the old weights it reproduces the
saved boxes on SNGS-027 exactly (60.92 vs 60.93). About 119 s per clip.

| step | status |
|---|---|
| clean dataset, exclusion flags, generator, fidelity check | done |
| smoke tests (detector, crop model) | done |
| full detector and crop training | **user launches** |
| student confidence on select, frozen; sn-trackeval on select / test clips | after training |
| infer 49 clips, write zip, score once | after training |

## 9. Repair of impossible cameras, and one centre from the whole clip (2026-11-24, plan step 6)

Found on a full unseen match (PERF_LOG 2026-11-24): `build` skipped the shared-centre fit whenever `decompose` failed. Repair
(`fit_fixed` / `repair`): a keyframe whose camera is impossible or > 15 m from the shared centre is refitted with the centre fixed
(rotation + zoom, several starts); dropped if it disagrees with the raw keypoints. Batch, smoothing +-25, tracks +-8, repo scorer:

| variant | select | test | test w/o SNGS-050 |
|---|---|---|---|
| previous (centre from past frames) | **78.36** | 75.05 | 74.91 |
| + repair only | 78.33 | 75.37 | 75.04 |
| whole-clip centre only | 78.36 | 76.32 | 76.27 |
| **whole-clip centre + repair (`fix-clip bad15`)** | 78.35 | **76.60** | **76.37** |

`select` does not separate them (33 bad keyframes of ~1,500), so this is not a choice made by score on `select`: among the repair variants
`fix-clip bad15` was the best on select and was frozen for one test run; the two single-change rows were run on test afterwards as an ablation.
Test gain is concentrated: SNGS-026 +11.82, 036 +4.08, 050 +2.90, 021 +1.91; 040 -0.42, 086 -0.17. Adopted for the offline batch scripts (`make_codabench.CFG`) as a bug fix.

Live (`online_emitted`, past frames only, smoothing 25 past): repair 59.60 -> 59.56 select, 56.99 -> 57.28 test (w/o SNGS-050 56.61 -> 56.76).
Repair cost ~21-30 ms per repaired keyframe on the worker, on top of the fit; not wired into `LiveCalibrator`.
Full match, wide frames of the main camera: live frames with a camera within 15 m and >= 4 athletes on the pitch 50.2% -> 59.5% (repair) /
63.5% (all keyframes through the fixed-centre fit). The 15 m figure is measured on averaged homographies and is strict.
Centre is per shot there; `compile_match.py` uses one centre for the match.

SoccerNet's scorer (sn-trackeval), batch test: 68.27 -> **69.46** (DetA 59.25, AssA 81.45).
