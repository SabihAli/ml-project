# Why SNGS-023 is the worst of the 15 held-out test clips (2026-12-04)

Clip scores under the adopted batch chain (`byte_pitch_S4.0_m0.9_b3`, test mean 79.77%, `oc_replay_test.json`):

| rank | clip | GS-HOTA |
|---|---|---|
| 15 | **SNGS-023** | **54.66** |
| 14 | SNGS-044 | 67.11 |
| 13 | SNGS-080 | 70.18 |
| 1 | SNGS-047 | 93.47 |

SNGS-023 is 12.4 pp below the next worst and 25 pp below the mean.

**Answer: calibration. Not detection, not tracking, not roles, teams or jersey.** The pitch coordinates the
homography produces are wrong by a median 1.3 m (p90 3.1 m) where every other clip is 0.3-0.5 m, and GS-HOTA's
LocSim (`exp(ln0.05 * d^2 / 25)`, tau 5 m) collapses on that. The root cause is upstream of the pipeline's
calibration repair and smoothing: NBJW's keypoints themselves, on a camera view that gives them nothing to work
with.

## 1. Oracle decomposition (all 15 clips, labels substituted one attribute at a time)

Each column replaces one thing with ground truth on matched boxes and rescores (the repo scorer, `calib_replay.score`).

| clip | actual | **location** | role | team | jersey | track ids | all boxes |
|---|---|---|---|---|---|---|---|
| **SNGS-023** | **54.7** | **81.2 (+26.5)** | 54.7 | 54.4 | 59.1 | 54.3 | 55.5 |
| SNGS-044 | 67.1 | 79.9 (+12.8) | 67.0 | 67.2 | 73.1 | 68.6 | 70.3 |
| SNGS-080 | 70.2 | 81.3 (+11.1) | 70.2 | 69.5 | 69.5 | 71.0 | 71.4 |
| SNGS-047 | 93.5 | 95.7 (+2.2) | 93.5 | 93.3 | 94.2 | 93.2 | 94.9 |

Giving SNGS-023 ground-truth positions alone recovers 26.5 pp, more than twice any other clip's gain and more
than everything else in the pipeline put together (`ALL BUT location` only reaches 67.2). Role, team, id and
box oracles each move it by under 1 pp.

## 2. Everything else on this clip is already the best in the set

| clip | DetA | AssA | athlete recall | athlete precision | ball recall | role acc | team acc | jersey acc | pitch err med | err p90 | err > 2 m |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **SNGS-023** | **44.7** | 67.0 | **97.5%** | **99.0%** | **97.5%** | **100.0%** | 96.5% | 80.9% | **1.31 m** | **3.05 m** | **23.1%** |
| SNGS-047 | 92.5 | 94.4 | 98.9% | 99.2% | 90.9% | 100.0% | 99.9% | 97.7% | 0.30 m | 0.70 m | 0.3% |
| 15-clip range | 44.7-92.5 | 65.6-94.4 | 88-99% | 91-99% | 68-98% | 98-100% | 93-100% | 81-99% | 0.28-1.31 | 0.65-3.05 | 0.0-23.1% |

In image space SNGS-023 is the *easiest* clip in the set: the highest athlete precision, near-top recall, the
best ball recall (97.5%), perfect roles. Its DetA is nevertheless the lowest, because DetA is computed on pitch
coordinates: correct boxes land in the wrong place and fail the LocSim gate. 23.1% of its matched detections are
more than 2 m out, against at most 11.8% anywhere else.

## 3. The error is the homography, and it is not fixable downstream

Pure calibration error, GT box bottom-centre projected to pitch and compared with the GT pitch position
(median / p90 metres), for three stages of the calibration chain:

| clip | raw NBJW (every 5th frame) | + repair (fix-clip bad15) | + smoothing (the chain) |
|---|---|---|---|
| **SNGS-023** | **1.53 / 4.46** | 1.33 / 3.21 | **1.33 / 3.12** |
| SNGS-080 | 0.41 / 1.45 | 0.50 / 1.40 | 0.48 / 1.13 |
| SNGS-047 | 0.43 / 1.28 | 0.32 / 0.78 | 0.30 / 0.67 |
| SNGS-026 | 0.50 / 2.00 | 0.38 / 1.22 | 0.39 / 1.13 |
| SNGS-044 | 0.57 / 2.12 | 0.33 / 2.15 | 0.32 / 2.13 |
| SNGS-021 | 0.53 / 2.01 | 0.34 / 1.60 | 0.34 / 1.47 |

The 3x error is present in the raw NBJW homography. Repair and smoothing take it from 1.53 to 1.33 m and stop
there — they fix jitter and outlier anchors, not a homography that is consistently wrong.

Nor is it a single global offset that a whole-clip correction could absorb: fitting the best whole-clip
translation to the ground truth leaves 1.37 m, affine 1.26 m, homography 1.31 m (from 1.31 m). A per-frame
translation only reaches 0.92 m. The shape of the mapping is wrong, frame by frame.

## 4. Root cause: the view gives NBJW a ~670 px baseline of inaccurate keypoints

Reference homography fitted per frame from the GT (box bottoms <-> GT pitch positions), then NBJW's detected
keypoints compared with where that reference puts their world coordinates:

| clip | keypoint pixel residual (med / p90) | keypoints per frame | keypoint image spread |
|---|---|---|---|
| **SNGS-023** | **16.9 / 33.6 px** | 12 | **668 x 232 px** |
| SNGS-080 | 11.1 / 22.3 px | 12 | 1164 x 372 px |
| SNGS-026 | 9.5 / 17.6 px | 13 | 1160 x 356 px |
| SNGS-044 | 9.0 / 17.9 px | 16 | 1568 x 452 px |
| SNGS-047 | 8.7 / 14.6 px | 11 | 1060 x 452 px |
| SNGS-021 | 7.0 / 11.5 px | 16 | 1336 x 294 px |

Two things compound, and SNGS-023 is worst on both: its keypoints are twice as inaccurate as the best clips'
(16.9 px vs 7-9 px), and they are crammed into a third of the image width (668 px vs 1060-1568 px). A homography
fitted from a 668 x 232 px patch of points that are each ~17 px off has to be extrapolated across the whole
1920 x 1080 frame; small angular errors there become metres on the pitch.

The clip is a tight zoom on the stretch of grass between the centre circle and one penalty area
(`data/gsr/valid/SNGS-023/img1`). For most of it the only pitch markings in frame are the centre-circle arc at
one edge, the far touchline, and later the penalty-box edge — hardly any line *intersections*, which are what
NBJW's keypoints are. Its keypoints cover only pitch x 32..52 m over the whole clip (17 distinct world points),
while the players it has to localise sit at x 4..51 m.

Error grows accordingly with distance from that support:

| distance from nearest keypoint world position | SNGS-023 | SNGS-047 |
|---|---|---|
| 0-2 m | 0.80 m (5% of boxes) | 0.26 m |
| 2-5 m | 0.95 m (30%) | 0.24 m |
| 5-10 m | 1.28 m (43%) | 0.30 m |
| 10-20 m | 2.32 m (17%) | 0.43 m |
| > 20 m | 2.68 m (6%) | 0.50 m |

Extrapolation amplifies the problem but is not all of it: even at 0-2 m from a keypoint, SNGS-023 is 0.80 m
against 0.24-0.42 m everywhere else. The base fit is bad.

## 5. What would actually help

In rough order of expected return:

1. **More keypoint support in poor views.** The lines NBJW does see (centre-circle arc, touchline, box edge) are
   long and well spread even when intersections are not. The fit currently uses points (`fit_points`); using the
   line evidence as line constraints, or the circle as a conic constraint, would brace a fit that is now
   determined by a small cluster.
2. **Cross-frame calibration for a static camera.** This clip barely pans. Anchors are averaged over +-25 frames
   today; accumulating keypoint observations over the whole clip in a single fit (as the whole-clip-centre step
   already does for the camera centre) would pool far more of the pitch than any one frame shows.
3. **A confidence signal.** Keypoint image spread is a cheap, label-free predictor of this failure (668 px here
   vs 1060+ on every good clip). Worth exposing on the live path so downstream consumers know the positions are
   soft, and worth using to trigger (1) or (2).

Not worth pursuing for this clip: detector, tracker, role/team/jersey work. They are all at or above the set's
best here.

## Reproducing

Diagnosis scripts are not committed; they are short drivers over the cached dumps
(`data/outputs/downstream/tracker/run_test/`, `data/outputs/downstream/calibration/nbjw_k5/`) reusing
`oc_replay.track`, `id_ceiling.downstream`, `calib_replay.{build,smooth,score}` and `diagnose_losses.{match,edit}`.
CPU, ~2 min per clip.
