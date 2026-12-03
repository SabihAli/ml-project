# Pipeline Improvement 1 -- Phase 3d: the ball pass, live (results, started 2026-11-21)

Plan: `docs/plans/PIPELINE_IMPROVEMENT_PLAN_1.md`, Phase 3d. Goal: live ball recall ~90% on `test` within a fixed
2-frame delay (today 76.3% / 90.2%). Scripts `scripts/pipeline_improvement_1/phase3d/`, outputs
`data/outputs/pipeline_improvement_1/phase3d/`. Every number: 15 px match, settings on `select`, frozen for `test`.

## Step 1: live decode ceiling (`live_decode_ceiling.py`, CPU)

Phase 3b's cached teacher candidates (top 5 per frame, 1920). For each frame t the global decode (knobs frozen from
Phase 3b.2) runs on frames [t-W, t+L] only and frame t takes that window's output. The global row reproduces
Phase 3b's 89.44% / 93.51% exactly.

| test, R / P | T2 + T1 fused 0.7 | T2 alone |
|---|---|---|
| whole clip (offline) | 89.44% / 93.51% | 88.70% / 93.89% |
| live, look-ahead 2 | **88.68% / 93.26%** | 87.00% / 94.13% |
| live, look-ahead 1 | 88.05% / 93.59% | 86.03% / 94.26% |
| live, past only | 86.65% / 94.07% | 84.02% / 94.50% |

W = 25, 50, 100 past frames score the same (within 0.1 pp on select); W = 25 is enough. Without SNGS-050:
0.1-0.3 pp lower. Every live setting chose the lowest threshold in the grid (0.002): the decode, not the
threshold, holds precision.

Look-ahead 3-10 (the user's question, 2026-11-21; beyond today's 2-frame budget), W = 25,
`live_decode_ceiling_L3_10/`. Test R / P:

| look-ahead (frames, ms at 25 fps) | T2 + T1 | T2 alone |
|---|---|---|
| 0 (0 ms) | 86.65% / 94.07% | 84.02% / 94.50% |
| 1 (40) | 88.05% / 93.59% | 86.03% / 94.26% |
| 2 (80) | 88.68% / 93.26% | 87.00% / 94.13% |
| 3 (120) | 88.85% / 93.48% | 87.60% / 94.04% |
| 4 (160) | 88.82% / 93.59% | 88.11% / 93.98% |
| 6 (240) | 89.10% / 93.46% | 88.65% / 93.92% |
| 8 (320) | 89.28% / 93.36% | 88.95% / 93.86% |
| 10 (400) | 89.37% / 93.36% | 88.70% / 93.87% |
| whole clip | 89.44% / 93.51% | 88.70% / 93.89% |

Most of the gain is in the first 2 frames (+2.0 pp two models, +3.0 pp T2 alone). Frames 3-10 add +0.7 pp
(two models) or +1.7-2.0 pp (T2 alone): a longer delay mainly substitutes for the second model.

## The candidates' ceiling

Share of labelled ball frames where the ball (15 px) is among a frame's candidates, no threshold, no decode:

| | top 1 | top 3 | top 5 |
|---|---|---|---|
| T2 + T1, select / test | 86.19% / 87.47% | 93.10% / 92.61% | 94.03% / 93.66% |
| T2 alone, select / test | 85.31% / 87.95% | 91.70% / 92.73% | 92.41% / 93.31% |

The live decode (88.7%) adds ~1 pp over the top candidate and leaves ~5 pp of the top-5 ceiling (93.7%): frames
where the ball is candidate 2-5 and the decode picks another or none. More candidates add little (top 3 -> 5:
~1 pp). About 6% of ball frames have no candidate on the ball: detector work (step 2) and reacquisition (step 4).

## Step 1b: live decode tuning and its misses

**Knob tuning** (`tune_live_decode.py`, coordinate descent over the 10 knobs on select, T2 + T1 candidates, W 25,
L 2): select 87.46% -> 87.60%; test 88.73% / 93.13% -> 88.68% / 92.91%. No gain: the Phase 3b.2 knobs stay.

**Why the decode misses balls in the top 5** (`diagnose_decode_misses.py`, select, 7,074 ball frames):

| outcome | share |
|---|---|
| hit | 87.46% |
| ball in top 5, decode chose another (ball mostly rank 2 at median conf 0.15, chosen rank 1 at 0.35) | 6.32% |
| no candidate on the ball | 5.10% |
| ball in top 5, decode output nothing | 1.12% |

Of the 447 wrong picks: 294 (66%) are 15-60 px from the label on a fast ball (median 21-34 px/frame), GSR's label
lag or the motion ghost at t+-1; 147 (33%) are > 150 px away on a near-still ball (median 2 px/frame), a different
object chosen over a resting ball.

**Lag-tolerant** (label_audit.py's scorer: a pick within 15 px of the label track between t-1 and t+1 counts):

| R, strict / lag-tolerant | select | test |
|---|---|---|
| live, 25 past + 2 ahead | 87.18% / 91.73% | 88.72% / **92.26%** |
| whole clip | 88.00% / 92.62% | 89.43% / 92.94% |

So with teacher-quality candidates the live decode is at ~92.3% lag-tolerant, 0.7 pp under the whole clip. The
decode's real remaining error is the far-off pick over a resting ball (~2% of ball frames); the rest of the
88.7 -> 93.7 gap is mostly label lag, not decode error.

## Step 2: detector student on t-1, t+1 (`runs/student/d2_s1280_c5_fwd_t03`)

YOLO26s, 1280, 5 channels (BGR t + grey t-1, t+1), cutoff-0.3 teacher data, batch 16, 3 epochs, best = epoch 3.
Test, own threshold (select P >= 90%): ball 69.88% / 94.00% (thr 0.41); athletes F1 96.81%.

Every detector as a candidate source, test (ball within 15 px among a frame's candidates; then the live decode, 25
past + 2 ahead, knobs tuned per source on select):

| detector | top 1 | top 5 | live decode R / P (Phase 3b knobs) | live decode R / P (tuned) |
|---|---|---|---|---|
| live detector (1280, 3 ch) | 69.10% | 76.81% | 59.52% / 86.51% | 62.94% / 85.99% |
| student t-2, t-1, cutoff 0.4 | 74.12% | 78.21% | 69.83% / 91.73% | 71.46% / 90.69% |
| student t-2, t-1, cutoff 0.3 | 73.91% | 77.84% | 64.41% / 95.22% | 65.64% / 94.40% |
| **student t-1, t+1, cutoff 0.3 (step 2)** | **76.12%** | **79.41%** | 69.54% / 94.58% | 71.14% / 94.10% |
| teacher T2 (1920) | 87.95% | 93.31% | 87.00% / 94.13% | |
| teacher T2 + T1 | 87.47% | 93.66% | 88.73% / 93.13% | 88.68% / 92.91% |

- The t+1 layout gives +2 pp top 1 over the past-only students. The cutoff (0.3 vs 0.4) changes the top-k
  numbers by < 0.5 pp; the decode numbers differ more because select puts the 0.3 student at a higher threshold.
- The students' candidates hold the ball on ~79% of frames vs T2's 93%: the decode cannot get past that. T2 is the
  same network (YOLO26s, t-1, t+1) at 1920, so resolution is the likely gap.

**Latency at 1920** (TensorRT FP16, RTX 3090, batch 1, Ultralytics `speed["inference"]`, network only; frame
stacking and letterbox not included):

| model | input | median | p95 |
|---|---|---|---|
| live detector, 3 ch | 736x1280 | 1.84 ms | 2.05 ms |
| student, 5 ch | 736x1280 | 3.35 ms | 3.42 ms |
| student / T2, 5 ch | 1088x1920 | 3.45 ms | 5.75-6.31 ms |

1920 adds ~2-3 ms p95 to the network: affordable against today's 28.7 ms p95 end to end. Not yet measured with the
runtime's own TRT path or with the 1920 preprocessing.

**Step 2b: student at 1920** (`runs/student/d3_s1920_c5_fwd_t03`, init from the step-2 student, batch 6, 2 epochs,
best = epoch 2). Test: ball 70.86% / 94.40% (thr 0.52); athletes F1 96.84%. Candidates: top 1 79.43%, top 3
83.04%, top 5 83.78% (1280 student: 76.12 / 78.88 / 79.41%). Live decode: 66.84% / 95.19% (Phase 3b knobs),
67.92% / 94.97% (tuned).

1920 adds +3-4 pp to the candidates but leaves ~10 pp to T2 (93.3% top 5), and the decode gains nothing on
student candidates: select needs a high threshold (0.57-0.60) to reach 90% precision, so the decode output falls
below the student's own top-1 rate. T2's candidates hold 90% at threshold 0.002: its false candidates are weak,
the students' are confident. Same network, input and resolution; the differences are training (T2: 30 epochs on
GSR's labels, ball only; students: 2-3 epochs on teacher labels thresholded at 0.3, two classes).

## End-to-end GS-HOTA with T2 live and the 1920 student (`gshota_live.py`, 2026-11-22)

The user's request: GS-HOTA on the 15 `test` sequences (GSR valid; the GSR test split is in T2's training pool) for
the live configuration with T2 as the ball model and the best athlete detector (the 1920 student). Three variants,
same protocol: own ByteTrack and LiveCalibrator (K 5, inline) each; notebooks/path_b_eval.py's roles (fit on the
first 250 frames, per-tracklet vote), predictions.json and evaluate.py unchanged; jersey off (ignored in IdSim).
The T2 ball is its cached test candidates through the live decode (25 past + 2 ahead, thr 0.002 from select).

| mean of 15 seqs | persons DetA / AssA / GS-HOTA | with ball DetA / AssA / GS-HOTA |
|---|---|---|
| A today (live detector, BallFuser + c5c) | 55.87% / 47.04% / 50.49% | 55.19% / 47.34% / 50.39% |
| B live detector + T2 ball | 55.87% / 47.04% / 50.49% | 55.60% / 47.66% / 50.74% |
| **C 1920 student + T2 ball** | 57.50% / 53.54% / **54.16%** | 57.13% / 53.64% / **54.16%** |

Without SNGS-050 (with ball): 52.90% / 53.25% / **56.58%**. C beats A on 13 of 15 sequences (SNGS-030 -5.8,
SNGS-086 -3.6). The ball is one object among ~20 per frame, so the T2 ball adds +0.35 pp; the student's athletes
add +3.4 pp, mostly through association (AssA +6.3 pp, DetA +1.9 pp): fewer missed and spurious boxes break fewer
tracks. Report: `data/outputs/pipeline_improvement_1/phase3d/gshota_live/report.md`.

## Where GS-HOTA is lost downstream: roles, teams, jersey (`diagnose_identity_loss.py`, 2026-11-22)

Variant C's predictions (1920 student + T2 ball), 15 test seqs. Positions and track ids kept; role / team / jersey
swapped for the GT of the boxes each track matched (Hungarian, <= 5 m), then evaluate.py unchanged:

| scenario | jersey in IdSim | DetA | AssA | GS-HOTA |
|---|---|---|---|---|
| actual | ignored | 57.13% | 53.64% | 54.16% |
| perfect role + team per track | ignored | 74.91% | 57.03% | **65.05%** |
| perfect role + team per detection | ignored | 78.56% | 54.75% | 65.22% |
| actual | **scored** (official) | 12.23% | 59.38% | **25.03%** |
| perfect role + team, no jersey | scored | 14.41% | 58.73% | 27.61% |
| perfect role + team + jersey per track | scored | 73.13% | 58.99% | **65.41%** |

- **Roles and teams cost ~11 pp** (54.2 -> 65.1, jersey ignored). Per-track labels are enough (per-detection adds
  0.2 pp). Matched detections: role 88.0%, team 74.8%.
- The loss is concentrated in three sequences, two failure types:
  - **team side flipped**: SNGS-022 (team accuracy 4.8%, roles 98.6%) and SNGS-050 (6.2%). The two kit clusters are
    right but `left` / `right` are swapped: the side naming (cluster with the lower mean pitch x = left), not the
    clustering. 022: 26.5% -> 70.3% with the oracle.
  - **a team's kit classed as referee**: SNGS-054 (5,200 player -> referee, role 51.4%), SNGS-050 (6,618), SNGS-044
    (2,901), SNGS-040 (1,374). 054: 39.5% -> 77.3%.
- **Jersey costs ~38 pp under the official metric.** Jersey OCR is off in every Path B GS-HOTA so far, and 71% of
  GT boxes carry a jersey; scored officially, C is 25.03%. Perfect jerseys recover it fully (65.41%). The real
  OCR's number is not measured yet.
- SNGS-023 does not move with any oracle (40%): its loss is location / calibration, not identity.

Detection improvement is closed tentatively (user, 2026-11-22): T2 is the live ball model, the 1920 student the
athlete detector; both to be retrained later on more data.

## Decisions

- 2026-11-21: the 2-frame delay is worth ~2-3 pp (look-ahead 0 -> 2); used in full.
- 2026-11-21: a tracker is not needed for association: the windowed decode links, rejects false balls and fills
  gaps. A motion prediction is only considered in step 4, to place searches during long losses.
- 2026-11-21: before step 2, tune the decode for live (step 1b): the cheapest remaining gain (up to ~5 pp, CPU,
  cached candidates).
- 2026-11-22: knob tuning gave nothing and most of the gap is label lag; a learned candidate scorer is worth at most
  ~2 pp (resting-ball case) and is deferred. The live target is ~88.7% strict / ~92.3% lag-tolerant with teacher
  candidates; the lever now is candidate quality (step 2). Step 2 started 2026-11-22 without waiting for 1b's
  student comparison (GPU idle), on the cutoff-0.3 data.
- 2026-11-22: step 2's students top out at ~79% top-5 vs T2's 93%; 1920 costs ~2-3 ms p95 in TRT, so the student
  moves to 1920 (step 2b). The cutoff stays 0.3 (top-k within 0.5 pp of 0.4).
- 2026-11-22 (user): detection improvement closed tentatively: T2 live ball + 1920 student athletes, retrain later
  on more data. Next: downstream identity (team side flip, kit -> referee, jersey OCR).
