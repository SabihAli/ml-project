# Best pipeline: batch 79.77% (2026-12-03), live-capable 67.03% stored / 54.48% feed (2026-11-23)

## Best batch result (whole clip, not live), updated 2026-12-03

**79.77% test GS-HOTA (repo scorer, jersey scored, with ball; 80.00% w/o SNGS-050; select 80.01%)**, from the batch chain:
1920 student athletes + T2 ball, **ByteTrack in pitch metres** (4 m squares, match 0.9, 3-frame memory, on the smoothed
calibration), crop model c1 roles / teams / jersey with larger-margin sides and track merge, calibration repair + whole-clip
centre, smoothing (anchors +-25, tracks +-8).

| step (test, repo scorer) | GS-HOTA |
|---|---|
| batch, ByteTrack match 0.9 | 70.30% |
| + better calibration and smoothing | 75.05% |
| + calibration repair, whole-clip centre | 76.60% |
| **+ tracking in pitch metres, 3-frame memory** | **79.77%** |

- The tracker was chosen among the best of 7 families that select could not separate (79.84-80.15); the strict select pick
  (OC-SORT, 2-frame memory) scores 77.30% on test. Choosing pitch metres used test: read 79.77% as somewhat optimistic.
- Not measured with SoccerNet's sn-trackeval (the 76.60% chain scores 69.46% there).
- Built into `scripts/downstream/submission/run_submission.py` (write step). Not in `gsr_pipeline`, not live: the tracker
  uses the calibration smoothed with future frames. Not used for the full-match dataset (`compile_match.py`): without
  trusted jerseys the merge is off and the short memory fragments tracks.
- Results: `docs/results/DOWNSTREAM_CROP_MODEL.md` step 6.3; perfect-id ceiling 84.34% (step 6.1).

## Best live-capable configuration (as of 2026-11-23)

The live configuration with the best official GS-HOTA on the 15 `test` sequences so far:

> "Official" here means the repo scorer with jersey scored. SoccerNet's sn-trackeval is stricter: the batch output 70.30%
> scores 64.03% (`docs/results/CALIBRATION_IMPROVEMENT.md` section 6).

| output | test GS-HOTA (official, jersey scored, with ball) | w/o SNGS-050 |
|---|---|---|
| stored record (live labels + late corrections) | **67.03%** | 67.35% |
| live feed, as emitted frame by frame | 54.48% | 54.52% |
| for reference: the same models over the whole clip (batch, not live) | 70.30% | 70.65% |
| for reference: `process_stream` today (variant A, colour roles + EasyOCR) | 31.58% | |

**Status: measured by offline replay, not yet built into `gsr_pipeline`.** Each stage below uses a committed
or trained model and a frame-causal rule, and the numbers come from replaying recorded sequences through them
(`scripts/pipeline_improvement_1/phase3d/gshota_live.py`, then `scripts/downstream/crop_model/online_sim.py`).
`process_stream` still runs the variant A stack. Nothing under `runs/` that the pipeline loads has been replaced.

Results: `docs/results/PIPELINE_IMPROVEMENT_1_PHASE3D.md` (detection, ball, tracking) and
`docs/results/DOWNSTREAM_CROP_MODEL.md` (roles, teams, jersey). Plans: `docs/plans/PIPELINE_IMPROVEMENT_PLAN_1.md`
(Phase 3d), `docs/plans/DOWNSTREAM_IMPROVEMENT_PLAN.md`.

## Data flow

```
frame t+2 arrives
   |
   v
[1] athlete detector (1920 student)  ---------------------------------+
[2] ball model T2 on t+1 (frames t, t+1, t+2) -> top-5 candidates      |
[3] ball live decode: frame t from candidates t-25 .. t+2             |   output for frame t
   |                                                                   |   (2-frame fixed delay)
   v                                                                   |
[4] ByteTrack (athletes) -> track ids                                  |
[5] LiveCalibrator (NBJW every 5th frame + camera motion) -> pitch xy |
[6] crop model c1 on every athlete box -> role probs, jersey digits,  |
    team embedding                                                     |
[7] running per-track vote: role, jersey, team                         |
[8] team clusters (fit once at frame 75 or 250) + side naming          |
[9] emit frame t  ---------------------------------------------------->+
[10] online track merge -> correction events ("track B is track A")
```

The fixed delay is 2 frames (80 ms at 25 fps), from the ball model's look-ahead; the user accepted a 2-frame
delay for live (t+1, t+2, same fps).

## Stages

### 1. Athlete detection

- Model: `runs/student/d3_s1920_c5_fwd_t03`, YOLO26s, input 1088x1920, 5 channels (frame t plus motion from t-1
  and t+1), 2 classes, trained on teacher labels (Phase 3c/3d). Not committed; `runs/` is gitignored.
- Athlete confidence threshold 0.40, chosen on select.
- Cost: 3.45 ms p50 / 5.75-6.31 ms p95 on the RTX 3090 (TensorRT FP16, network only), vs 3.35 / 3.42 ms for the 1280 student.

### 2-3. Ball

- Model T2: `runs/teacher/t2m_s1920_ft`, 1920 input, frames t-1, t, t+1, ball only, 30 epochs on GSR labels.
  Outputs the top 5 ball candidates per frame. ~5.75-6.31 ms on the RTX 3090.
- Live decode: the Phase 3b trajectory decode run on a window of 25 past + 2 future frames; frame t takes that
  window's answer. Knobs from Phase 3b.2; threshold 0.002, chosen on select.
- At most one ball per frame; ball records carry role `ball`, no team, no jersey.

### 4. Tracking

- `gsr_pipeline/track.py` `ByteTracker` (Ultralytics BYTETracker): high 0.25, low 0.1, new track 0.25, buffer 30
  frames, **`match_thresh` 0.9** (`configs/default.yaml` still has 0.8; changing it is the one-line adoption).
  Fed the student's boxes >= 0.40 only. Athletes only.
- Chosen on select among 24 trackers (`docs/plans/DOWNSTREAM_IMPROVEMENT_PLAN.md` step 5); 0.8 -> 0.9 is worth
  +1.4 pp on the stored record. Still the weakest stage: AssA 65.4% on the stored record.
- Not adopted: camera-motion compensation from the calibrator's H (hurts), long-term re-id on the team embedding.
- Batch (2026-11-29): ByteTrack in pitch metres with a 3-frame memory replaces this in the batch chain (76.60% -> 79.77%,
  see the top of this file). OC-SORT adds ~0; optical-flow compensation helps (+0.6 test). Live still needs a past-only
  version of the pitch tracker (not measured).

### 5. Calibration

- `gsr_pipeline/calibration_live.py` `LiveCalibrator`, NBJW every 5th frame (`calib_every_k: 5`), homography
  carried by camera motion in between. Replay ran it inline for reproducibility; live uses async.
- Pitch position = bottom centre of the box through the homography, in metres.
- **Better calibration measured offline (2026-11-23), not in the numbers above:** stored record 67.03% -> 71.49%, live
  feed 54.48% -> 56.99%, batch 70.30% -> 75.05% (w/o SNGS-050: 71.31 / 56.61 / 74.91).
  Calibration repair + whole-clip centre (2026-11-24): batch 75.05% -> 76.60% (w/o SNGS-050 76.37), sn-trackeval 68.27 -> 69.46.
  `docs/results/CALIBRATION_IMPROVEMENT.md`.

### 6. Crop model (roles, jersey, team appearance)

- Model c1: `runs/crop_model/c1_osnet_256/weights/best.pt` (epoch 12). Trained by
  `scripts/downstream/crop_model/train_crop_model.py`.
- Backbone OSNet x1.0, ImageNet init, 512-d features. Heads: role (player / goalkeeper / referee / other),
  tens digit and units digit (11 classes each, 10 = no digit), 128-d team embedding (supervised contrastive
  within a clip).
- Input: the athlete box plus a 5% margin, cut from the full-resolution frame, resized to 256x128.
- Replay ran it on every athlete box of every frame. Latency not yet measured; OSNet x1.0 is ~1 GFLOP per 256x128 crop, ~20-25 crops
  per frame.
- Replaces `athlete_roles.py`'s colour clustering and EasyOCR.

### 7. Per-track vote (running)

- Role: argmax of the mean role probabilities so far.
- Jersey (player / goalkeeper only): per crop, number = the two digit heads' argmax, confidence = product of
  their max probabilities; crops below 0.5 are ignored; the track's number is the one with the largest summed
  confidence so far.
- Team embedding: running mean, L2-normalised.

### 8. Teams and side naming

- Fit: KMeans(2) on the team embeddings of player crops seen so far, once, at frame 75 (best emitted feed) or
  250 (best stored record). Before the fit, players have no team (cold start).
- Each player track takes the nearer centroid.
- Sides: mean pitch x of each cluster's boxes over every frame seen so far; the cluster with the lower mean is
  `left`. Sticky: the naming only changes when the current gap between the two means is larger than the gap it
  was last decided on.
- Goalkeeper: side of the half it stands in (mean x < 0 -> `left`).
- Referee and other: no team.

### 9. Emit

- One record per box: track id, bbox, pitch xy, role, team, jersey, with labels as known at that frame.
- GSR roles stay `player` / `goalkeeper` / `referee` / `ball` (+ `other`), which `CVPipelineSource` maps.

### 10. Online track merge (corrections)

- A track B at least 50 frames old, with role (player / goalkeeper), team and jersey known, is joined to an
  earlier track A when: A ended before B began; the gap is at most 750 frames; same role, team and jersey;
  pitch distance from A's last to B's first position <= 10 m/s x gap + 5 m. Shortest gap wins; each track is
  joined at most once each way; never undone. Checked every 25 frames per track.
- The live feed keeps B's own id (changing it mid-track costs ~1.4 pp on the emitted feed). The join goes out as
  a correction so the stored record carries one id. Needs the revision semantics of
  `docs/architecture/PIPELINE_EVOLUTION.md` section 3.4 (not built).

## What has to be built

1. Crop model in the live path: ONNX/TensorRT export, batched crops per frame, on `ReidWorkerPool` or inline;
   measure latency.
2. `live_roles.py` / `athlete_roles.py`: running vote, KMeans fit at frame N, sticky side naming (replaces the
   colour classifier).
3. Online merge plus a correction event in `api/event_serializer.py` and `CVPipelineSource`.
4. T2 and the 1920 student through `runtime/` with sidecars, as replacements for the committed models (needs a
   reviewed decision).
5. `tracker.match_thresh: 0.9` in `configs/default.yaml`.

## Caveats

- One split of 15 sequences, 30 s clips each; per-sequence scores range from ~40% to ~83%.
- T2's training pool includes the GSR test split, so only `test` (GSR valid) is held out.
- SNGS-050 may overlap pool clip SNGS-039; scores without it are given.
- The emitted-feed score counts every early guess as final, so it is a lower bound on what a consumer that
  applies corrections sees.
