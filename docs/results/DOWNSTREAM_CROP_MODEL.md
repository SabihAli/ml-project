# Downstream results: roles, teams, jersey (2026-11-22 to 2026-11-23)

Plan: `docs/plans/DOWNSTREAM_IMPROVEMENT_PLAN.md` (full step-by-step findings). Architecture of the best
configuration: `docs/architecture/BEST_PIPELINE.md`.

Protocol for every number here:
- Detections and tracks are fixed: variant C of Phase 3d (1920 student athletes, T2 live ball, ByteTrack,
  LiveCalibrator K=5 inline), saved by `phase3d/gshota_live.py --save_records`.
- Score: `gsr_pipeline/evaluate.py` GS-HOTA with the ball, **jersey scored (official)** unless marked, mean over
  sequences.
- Settings chosen on `select` (10 GSR valid sequences), frozen, then reported on `test` (15 GSR valid sequences)
  and on `test` without SNGS-050 (possible overlap with pool clip SNGS-039).

## Headline (test, official GS-HOTA)

| system | runs live? | test | w/o SNGS-050 |
|---|---|---|---|
| today: colour roles + EasyOCR jersey | yes | 31.58% | |
| step 2 colour fix + EasyOCR | yes | 32.15% | 32.60% |
| crop model c1: roles + teams + jersey, per-track vote | yes (labels final at track end) | 60.60% | 60.47% |
| c1 + online side naming, stored record | yes | 63.84% | 63.93% |
| **c1 + online side naming + online track merge, stored record** | **yes (merges as late corrections)** | **65.60%** | **65.80%** |
| c1 + online side naming, live feed as emitted | yes | 53.71% | 53.77% |
| c1 + larger-margin sides + track merge, whole clip | no (batch) | 69.45% | 69.71% |
| reference: no jersey predicted | | 25.03% | |
| reference: perfect role + team + jersey per track | | 65.41% | |

## Crop model training

`scripts/downstream/crop_model/` (build_crops.py, train_crop_model.py). OSNet x1.0 (ImageNet init), 512-d pooled
features; heads: role (4), tens digit (11, 10 = none), units digit (11), team embedding (128-d, supervised
contrastive within a clip). Batches of 8 clips x K crops; no flip, no hue jitter; 12 epochs; best epoch by
role + jersey + team on select.

Crops: GT person boxes, every 5th frame, native resolution + 5% margin. train (GSR train + pool) 326,635 crops /
139 clips; select 22,886.

| model | input | select role | select jersey (per crop) | select team split | e2e select | e2e test |
|---|---|---|---|---|---|---|
| **c1** `runs/crop_model/c1_osnet_256` | 256x128 | 99.65% | 87.39% | 99.31% | 71.93% | **69.45%** |
| c2 `runs/crop_model/c2_osnet_384` | 384x192 | 99.84% | 88.32% | 99.31% | 72.15% | 69.26% |

c2 is a tie end to end at 2.25x the pixels: c1 kept. (e2e = best batch setting, `cropmmmerge_g750_thr0.5_mv0.0`.)

## Batch families (c1, `e2e_crop_model.py score`, report `data/outputs/downstream/crop_model/e2e/c1_osnet_256_best/report.md`)

| family | setting (chosen on select) | select | test | test DetA | test AssA |
|---|---|---|---|---|---|
| crop roles + teams + jersey | thr 0.3 | 63.42% | 60.60% | 64.25% | 59.44% |
| + whole-clip side naming | thr 0.3 | 59.27% | 63.84% | 69.02% | 59.65% |
| + track merge | gap 750, thr 0.5 | 71.93% | 65.68% | 64.23% | 68.90% |
| + larger-margin side naming | thr 0.3 | 63.42% | 63.84% | 69.02% | 59.65% |
| + larger-margin sides + merge | gap 750, thr 0.5 | 71.93% | **69.45%** | 69.00% | 70.08% |
| + short-track / off-pitch filter | L 40, gap 250 | 71.88% | 69.40% | 68.97% | 70.00% |

## Online replay (c1, `online_sim.py`, report `data/outputs/downstream/crop_model/e2e/c1_osnet_256_best/online_report.md`)

Frame by frame with only the past. "Emitted" = each box labelled as it went out live; "revised" = stored record
after late corrections (final per-track labels, online merges applied to the whole merged track).

| chosen on select for | setting | test emitted | test revised |
|---|---|---|---|
| emitted | fit teams at frame 75, sides over all frames so far (sticky), no merge | **53.71%** | 63.84% |
| revised | fit at 250, sides as above, merge at track age 50 | 40.77% | **65.60%** |

- Online side naming equals the batch larger-margin rule (63.84%). A rolling 250-frame window is worse (~54%):
  both teams' means follow the ball.
- Online merge keeps ~1/3 of the batch merge gain (65.60% vs 69.45%); decisions are made on partial evidence and
  never undone.
- On the emitted feed, changing a track id mid-track scores as an id switch (53.71% -> 52.33% with merge), so
  merges belong in correction events, not id changes.

## Where the remaining loss is

AssA is the lowest component (59-60% without merge). The batch merge alone moves AssA 59.44% -> 70.08%: ByteTrack
(IoU only, 30-frame buffer, no camera-motion compensation) breaks identities.

## Step 5: tracker (2026-11-23)

24 trackers replayed on the saved raw detections (`scripts/downstream/tracker/`), chosen on select:
ByteTrack with `match_thresh` 0.9 wins every output. Test, official:

| output | ByteTrack today | match 0.9 | w/o SNGS-050 |
|---|---|---|---|
| batch + merge | 69.45% | **70.30%** | 70.65% |
| online stored record | 65.60% | **67.03%** | 67.35% |
| live feed | 53.71% | **54.48%** | 54.52% |

Camera-motion compensation from the calibrator's homographies hurts (H jumps at each NBJW re-fit); long-term re-id
on the team embedding joins wrong players. Full table: `docs/plans/DOWNSTREAM_IMPROVEMENT_PLAN.md` step 5.

## Not adopted

- Range rule for side naming (+3.5 pp was picked on test; frozen on select it does not beat today).
- Whole-clip mean side naming alone (breaks SNGS-047).
- Short-track / off-pitch filter (no gain).
- c2 (384x192): tie at higher cost.

## Step 6.1: what track-id errors cost the 76.60 batch pipeline (2026-11-25)

`scripts/downstream/tracker/id_ceiling.py` (CPU, repo scorer, with ball; report `data/outputs/downstream/tracker/id_ceiling.md`).
Uses labels: a ceiling, not a tracker. Boxes matched to labels at IoU >= 0.5. Each scenario re-runs the votes and calibration
on the changed tracks, except "ids only", which keeps the output labels.

| scenario | select | test | test w/o SNGS-050 |
|---|---|---|---|
| actual | 78.35 | 76.60 | 76.37 |
| ids only (labels kept) | 80.31 | 77.14 | 76.87 |
| split: cut each track where the person changes, then today's merge | 80.63 | 80.35 | 79.72 |
| join: whole tracks joined by majority person, swaps kept | 81.03 | 78.32 | 78.21 |
| **perfect ids before the votes** | **84.71** | **84.34** | 83.75 |

- Swaps (test, runs >= 5 frames): 155 in ByteTrack's tracks, 176 after the merge (joins can be wrong too). 100 of 971 tracks mixed, 7.6% of matched
  boxes on the wrong person. Breaks: 417 -> 282 after the merge; 226 of those while the person stayed in view.
- The cost of a swap is mostly its labels: one wrong role / team / jersey vote over the track. Fixing output ids alone gives +0.54.
- Concentrated: test 086 +20.7, 080 +15.7, 050 +12.8, 030 +11.8, 023 +11.0; select 027 +23.6. Split and join do not add up: both are needed.

## Step 6.3: OC-SORT, camera compensation, pitch-metre tracking (2026-11-25)

`scripts/downstream/tracker/oc_replay.py` (Ultralytics 8.4.212 OCSORT / BYTETracker on the saved detections, full 76.60 batch chain, repo
scorer; reports `data/outputs/downstream/tracker/oc_replay_{select,test}*.md`). About 110 settings on select over four rounds (each extended past the last
one's edge); best of each family plus controls run once on test.

| family, setting chosen on select | select | test | test w/o 050 | test swaps after merge |
|---|---|---|---|---|
| ByteTrack today (match 0.9, memory 30) | 78.35 | 76.60 | 76.37 | 176 |
| same, ids by detection index instead of the wrapper's IoU matching | 78.47 | 76.66 | 76.43 | 176 |
| ByteTrack, memory 2 | 79.99 | 77.01 | 76.59 | 152 |
| OC-SORT, memory 2 | **80.15** | 77.30 | 76.99 | 161 |
| OC-SORT, memory 30 (its default; not a select pick) | 77.30 | 76.54 | 76.49 | 193 |
| ByteTrack + optical-flow compensation, match 0.8, memory 2 | 79.84 | 77.54 | 77.39 | 137 |
| OC-SORT + optical-flow compensation, match 0.8, inertia 0.02, memory 1 | 79.97 | 77.51 | 77.35 | 144 |
| ByteTrack in pitch metres (4 m squares, match 0.9), memory 3 | 80.01 | **79.77** | 80.00 | 123 |
| OC-SORT in pitch metres, inertia 0.05, memory 3 | 80.13 | 79.73 | 79.95 | 127 |

- **Choice caveat.** Select does not separate the top six families (79.84-80.15). The strict select pick is plain OC-SORT with memory 2, test 77.30;
  choosing pitch metres over it uses test. Gains on pitch are concentrated: 080 +14, 086 +12, 023 +8; 050 -3.3.
- OC-SORT's own parts add ~0 once paired with the same memory, compensation and space (+-0.3 pp, both signs). High inertia hurts.
- Short memory plus the merge beats long memory: the tracker breaks instead of guessing, and the merge (role, team, jersey, reach) rejoins.
- Optical-flow compensation helps (memory 30: +0.97 select against byte, +0.61 test at match 0.8), so step 5's "compensation hurts" was the calibrator's jumpy H.
- Pitch metres uses the homography smoothed +-25 frames: batch only. A past-only version is not measured.
- **Adopted 2026-11-29 (user): ByteTrack in pitch metres, memory 3** (`oc_replay.ADOPTED`), in `submission/run_submission.py`'s write
  step (calibration now runs before tracking). End to end on SNGS-027's saved inference: 69.31 vs the old saved output's 60.01 (people
  only; the old output also predates the calibration fix). Not used in `mock_data/compile_match.py`: on Barcelona-Man City it took ids
  27,338 -> 72,025 and boxes in 250+ frame tracks 54% -> 27%, because the merge is off there (jerseys untrusted).
