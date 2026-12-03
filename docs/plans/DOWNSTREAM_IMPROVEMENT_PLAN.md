# Downstream improvement plan (started 2026-11-22)

Where GS-HOTA is lost after detection (`docs/results/PIPELINE_IMPROVEMENT_1_PHASE3D.md`, identity-loss section):
perfect role + team per track takes the 15 test sequences from 54.16% to 65.05%; scoring jersey officially drops
them to 25.03%. Detection improvement is closed tentatively (T2 live ball + 1920 student athletes).

| # | step | status |
|---|---|---|
| 1 | Fix the team side naming (`left` / `right` swapped on SNGS-022, SNGS-050) | **done 2026-11-22**: no position rule beats today alone; with the crop model, the larger-gap rule (sticky, all frames seen so far) fixes 022 and runs online at batch accuracy |
| 2 | Stop a team's kit being classed as referee (SNGS-054, 050, 044, 040) | **done 2026-11-22**: colour fix (count R2 + L0 + track) 54.16% -> 58.04% (jersey ignored); superseded by step 4 |
| 3 | Measure the real jersey OCR under official GS-HOTA, then improve it | **done 2026-11-22**: EasyOCR 31.58% official; replaced by step 4's jersey heads |
| 4 | Train a small crop model: role, team embedding, jersey number (replaces colour clustering and EasyOCR) | **done 2026-11-23**: c1 (OSNet x1.0, 256x128). Official test: 31.58% -> 60.60% live labels; 63.84% + online side rule; 65.60% + online track merge (stored record); 69.45% batch. Not wired into `gsr_pipeline` |
| 5 | Tracker: fewer ID breaks (track buffer, camera-motion compensation, pitch-space matching, crop-model appearance) | **done 2026-11-23**: ByteTrack `match_thresh` 0.8 -> 0.9 (chosen on select for every output). Official test: online stored 65.60% -> 67.03%, live feed 53.71% -> 54.48%, batch 69.45% -> 70.30%. Camera-motion compensation from the calibrator's H hurts; own tracker with re-id not adopted |

Architecture of the best configuration: `docs/architecture/BEST_PIPELINE.md`.

## Step 1: team side naming

Today: over the first 250 frames, the kit cluster with the lower mean pitch x is `left`
(`athlete_roles.py`). GSR's `left` is the team defending the left goal. Ways to make it robust:

- **Goalkeeper:** the keeper at the left goal marks the left team (link keeper to the outfield cluster around /
  in front of them).
- ~~**Deepest players, not the mean:** each team's last line sits nearest its own goal.~~ Rejected by the check
  below: wrong on 7 of 15 sequences in GT.
- **Keep re-deciding:** re-check the side through the clip instead of freezing it at 250 frames (also covers
  half-time).

**Check (2026-11-22, `scripts/downstream/diagnose_team_side.py`, `data/outputs/downstream/team_side/`):** GT positions
in the 250-frame fit window. The two teams' mean x differ by < 2 m on 6 of 15 sequences (022 0.7 m, 054 0.4,
086 0.4, 026 1.2, 040 1.7, 050 1.9): play sits in one half, and the mean rule is a coin flip there.
- SNGS-022: in GT the left team's mean x is already higher (-28.7 vs -29.4): the rule itself is wrong.
- SNGS-050: GT margin 1.9 m the right way, but our clusters' estimate (players lost to the referee class, track
  noise) flips it.
- A GT goalkeeper is in view in the fit window on all 6 close sequences, always at its own goal (|x| 43-51 m); the
  3 sequences with no keeper in view have margins of 4-11 m. The goalkeeper rule, with the mean as a fallback, is
  the lead option.

**Position signals tested (2026-11-22; `side_signals_gt.py` on GT, `side_whole_clip.py` on our predictions):**

| rule | sequences named right |
|---|---|
| mean x, first 250 frames (today), GT | 14/15 |
| last outfield man nearest the goal defends it, GT | 8/15 (fails at corners / attacks in the box) |
| goal-side player of each close opponent pair, GT | 11/15 |
| mean x over the whole clip, our predictions | fixes 022 (26.5% -> 68.2%), breaks 047 (71.8% -> 23.9%, margin 0.5 m): mean 54.16% -> 53.75% |

No position rule is reliable when the teams' mean x is within ~2 m. SNGS-050 is not a naming problem: our clusters
are wrong there (its players go to the referee class), so it belongs to step 2. Open question: a signal that ties
the goalkeeper to an outfield team (the keeper's position always names its goal in GT).

**Range rule (user's idea, 2026-11-22, `side_range_rule.py`, report `data/outputs/downstream/team_side/side_range_rule.md`).**
A frame is ambiguous when the two teams' x ranges overlap >= 80% (overlap / union, chosen on select) and both sit in
one half; confident frames' mean-rule votes win, ambiguous ones are tentative.
- GT: no gain over a plain per-frame vote (select 8/10 sequences right either way; test 15/15 either way).
- Our predictions, batch (decision at the last frame): **54.16% -> 57.64%** (w/o SNGS-050 56.58% -> 58.97%). Fixes
  022 (26.5 -> 68.2) and 050 (20.2 -> 39.1), keeps 047 right (the whole-clip mean broke it), breaks 054
  (39.5 -> 31.1).
- Our predictions, live (decision so far, per frame): 53.60%, below today: 047 spends 54% of frames swapped while
  the decision is still forming.
- SNGS-054 is not a naming failure: GT's whole left team goes to `referee` (4,635 of 4,812 matched boxes), and our
  `left` / `right` are both pieces of GT's right team. No side rule can be right there; it is step 2.

**Range rule frozen on select (2026-11-22, `side_live_hold.py`, `data/outputs/downstream/team_side/side_live_hold.md`).**
Variant C run on the 10 select sequences (`gshota_live.py --split select`) to choose IOU and the live hold K
(no swap until K confident votes). Select: today 49.71%; best live 50.89% (IOU 0.7, K 200); batch 48.78% at every
IOU. Test: today 54.16%, live 53.42%, batch 54.79% (fixes 022 and 050, breaks 054, 090 60.3 -> 17.5, 047 live).
**Not adopted:** the earlier +3.5 pp was IOU chosen on test; frozen on select it does not beat today. Side naming
stays as is until the clusters are clean (step 2) and a keeper-to-team link exists.

**Reference: the 2025 challenge winner (`G:/Sabih/SoccernetGSR`, Broadcast2Pitch, KIST), read 2026-11-22.**
- Side naming (`write_json_file_team.py` `determine_team_sides`): the same mean-x rule as ours, over the whole
  clip; goalkeepers take the side of the half they stand in; then a per-tracklet majority. A colour-consistency
  pass flips a player whose colour is not its side's dominant one. Our whole-clip mean test (53.75%) already
  covers the rule itself.
- What differs is upstream: role, jersey number and a named kit colour per crop come from one trained model
  (fine-tuned LLaMA-3.2 vision, or a CLIP fine-tune, `jersey_model/CLIPFinetune.py`); teams = the two most
  frequent colours among `player` crops. Roles are supervised, not colour clusters, so a kit is not classed as
  referee. This is the lead for steps 2 and 3.

## Step 2: a team's kit classed as referee

**Diagnosis (2026-11-22, `scripts/downstream/diagnose_kit_clusters.py`, `data/outputs/downstream/kit_clusters/`).**
`athlete_roles.py` as configured, fitted on GT boxes and positions (first 250 frames), scored on the rest: the
failure is the colour classifier itself, not detection or calibration. GT players -> referee: 040 26%, 044 33%,
050 57%, 054 48% (others 2-9%). Teams themselves separate well (team accuracy >= 94% on 13 of 15).
Two failure modes, both "one kit becomes several colour clusters, only two of which can be teams":
- **A kit split past `merge_dist` (25).** Sun / shade or front / back of one kit lands > 25 apart: 047 right team
  in c2 + c3 (26.2 apart), 050 right team in c3 + c0 (4.4 / frame as "minor"), 054 each team over 3 clusters.
  The extra pieces become minor colours -> referee (or keeper near a goal).
- **A dark cluster that mixes officials and shaded players** (L 13-55): 044 c0 (56 referee + 112 players),
  086 c0, 054 c0 / c4, 040 c2. Black referee kits and players in shadow share it.
A tell in both: real officials number <= ~3 per frame, but these "minor" clusters hold 1.5-4.4 per frame.

**Three fixes tested (2026-11-22, `scripts/downstream/test_kit_fixes.py`, `data/outputs/downstream/kit_fixes/`).** GT
boxes, positions and track ids; settings chosen on select by role + team accuracy, frozen for test.

| fix (R, l_weight, per track) | select role+team | test role | test players -> referee | test referee recall | test role+team |
|---|---|---|---|---|---|
| today (none, 0.5, no) | 72.8% | 80.2% | 14.2% | 66.5% | 78.4% |
| count rule (1.5, 0.5, no) | 77.2% | 90.6% | 2.5% | 46.0% | 84.0% |
| ignore lightness (none, 0.0, no) | 80.1% | 88.8% | 4.1% | 44.0% | 80.8% |
| per track (none, 0.5, yes) | 77.7% | 84.2% | 11.2% | 64.2% | 83.5% |
| **all three (2.0, 0.0, yes)** | **87.1%** | **91.8%** | **1.6%** | 44.5% | **88.5%** |

Players stop becoming referees (050 37.6% -> 90.6% role, 054 45.7% -> 81.2%, 044 66.9% -> 91.2%), but referees
are lost on the same sequences (040, 044, 047, 050, 054: referee recall -> 0%): the dark cluster that mixed
officials and shaded players now joins a team, officials included. Per track uses GT tracks here (perfect
tracking). Not yet measured in GS-HOTA.

**Referee recovery (`test_ref_recovery.py`, `kit_roles.py`):** splitting a large minor cluster in full Lab before
it joins a team brings back almost no referees (recall 44.5% either way at l_weight 0). Keeping some lightness
(0.25) recovers some (53%) and scores higher on test GT boxes (91.0% role + team), but select prefers 0.

**End to end (2026-11-22, `rescore_roles.py`, `data/outputs/downstream/rescore_roles/report.md`).** Variant C re-run
with per-box descriptors saved (`gshota_live.py --save_records`, select + test); roles re-run offline per config,
batch vote, GS-HOTA with ball, jersey ignored. Chosen on select: **count rule R 2 + lightness ignored + per track**.

| config | select | test | test w/o SNGS-050 |
|---|---|---|---|
| today | 49.71% | 54.16% | 56.58% |
| **count R2 + L0 + track** | **59.55%** | **58.04%** | 58.18% |
| count R1.5 + L0 + track + split 0.75 | 57.96% | 58.33% | 58.50% |
| count R2 + L0.25 + track | 56.54% | 55.32% | 55.27% |
| L0.25 + track (no count rule) | 52.17% | 54.33% | 53.97% |

Wins: 022 26.5 -> 69.6, 050 20.2 -> 56.0, 054 39.5 -> 65.3, 044 52.4 -> 58.7. Losses: 033 58.2 -> 37.8 (both
teams merged into one cluster: ignoring lightness joins two kits of similar hue), 086 52.4 -> 26.1 (clusters
right, sides swapped: step 1). Not adopted into `athlete_roles.py` yet.

**Fixes for the 033 merge, tested end to end (2026-11-22, same report):**
- Cluster with lightness kept, join minor clusters to teams by hue only: 53.5-54.9% test (select <= 55.1%). Worse:
  the L-free clustering is where the gain comes from.
- Fall back to lightness when a team cluster holds > T people per frame: T 12 never fires (= chosen config);
  T 9-11 fire on good sequences too (test 53.9-57.8%). A merged team in 033 is not detectably larger than one
  team: only ~9-14 players are in view per frame.
Chosen config stands: count R2 + L0 + track, test 54.16% -> 58.04%. Known failures: 033 (two kits of similar hue
merged) and 086 (sides swapped).


## Step 4: crop model (role, team, jersey), planned 2026-11-22

Why: colour rules top out at 58.04% (step 2); left are merged similar-hue kits (033), lost referees, and the jersey
(~38 pp under the official metric). The 2025 winner gets role, kit and number from one crop model (CLIP ViT-L/14,
~300M params, too slow live). Ours is small and runs off the fast path.

**Model.** ResNet-18-class backbone (ImageNet init; OSNet x1.0 as the alternative, already in `torchreid`), crop
256x128 (jersey digits need the pixels; 128x64 tried if latency demands). Heads:
- role: player / goalkeeper / referee / other (supervised: fixes kit -> referee and lost referees);
- team embedding (128-d): supervised-contrastive within a clip (same clip + same team = positive). Teams are not
  global classes, so per match the embeddings are split in two (KMeans), replacing the torso colour; side naming
  stays positional (step 1);
- jersey: two digit heads (10 = no digit) + a visible flag.

**Data.** GSR `train` + `pool` boxes (labels: role, team, jersey per box), every 5th frame (~250k crops); `select`
for model selection, `test` held out (also reported without SNGS-050). Jersey labels are per track, so crops that
show no number still carry one: the visible head is trained from OCR-free heuristics (box height, back / front is
unknown) or left weak, and the track vote weights by confidence.

**Steps.**
1. Step 3 baseline first: today's EasyOCR jersey under official GS-HOTA (the number to beat).
2. `scripts/downstream/crop_model/build_crops.py`: crops + labels CSV.
3. `train_crop_model.py`: smoke test here; the full run is launched by the user.
4. Crop-level eval on select / test: role accuracy, per-clip team split accuracy, jersey accuracy (per crop, per
   track after the vote).
5. End to end: model run on variant C's boxes (`gshota_live.py --save_records` + crops), roles / teams / jersey
   re-scored offline (`rescore_roles.py`), GS-HOTA with jersey ignored and scored officially.
6. Latency: TensorRT FP16, batch ~20 crops, RTX 3090; then wiring into `ReidWorkerPool` + `live_roles.py`'s
   per-track running vote (needs sign-off: it replaces the live role logic).

**Open decisions:** backbone (ResNet-18 vs OSNet); crop size; whether `pool` (contains the GSR test split; c5c /
T2 trained on it) is used for training.

**Step 4.1 done: EasyOCR jersey baseline (2026-11-22, `scripts/downstream/jersey_baseline.py`,
`data/outputs/downstream/jersey_baseline/report_test.md`).** Variant C, OCR every 5th frame, per-track vote, test:

| roles | jersey ignored | **jersey scored (official)** | jersey right | jersey predicted |
|---|---|---|---|---|
| today | 54.16% | **31.58%** | 18.7% | 30.6% |
| step-2 config | 58.04% | **32.15%** | 20.8% | 33.7% |

No OCR: 25.03%; perfect jersey: 65.41%. EasyOCR reads 1-141 numbers per clip (out of ~2,000 crops OCR'd): most
tracks get no number (predicted on ~1/3 of GT boxes with a jersey), and the number is right on ~1/5. Under the
official metric the step-2 role gain (+3.9) shrinks to +0.6: the jersey is the bottleneck. The crop model has
~33 pp to win from the jersey.

**Step 4 decisions (user, 2026-11-22):** OSNet x1.0 (ImageNet weights fetched once via torchreid's official link,
`gdown` installed, `data/pretrained_models/osnet/`), crops at native resolution (GSR boxes <= 235 px tall, so
256x128 loses nothing), train on `pool` too. User away 5-6 h: run autonomously, maximise GS-HOTA.

**4.2 crops** (`crop_model/build_crops.py`, every 5th frame, 5% margin): train 326,635 (139 clips), select 22,886,
test 36,516. **4.3 training** (`crop_model/train_crop_model.py`, `runs/crop_model/c1_osnet_256`, 12 epochs, P 8 x K 32,
~5 min / epoch on the 3090). Epoch 1 on select: role 99.5% (referee recall 98.7%), jersey per crop 75.1%, team
split 99.1%.

**4.5 end to end, first pass (epoch-1 weights, `crop_model/e2e_crop_model.py`,
`data/outputs/downstream/crop_model/e2e/c1_osnet_256_ep1/report.md`).** Variant C detections and tracks, GS-HOTA with
ball, jersey vote chosen on select:

| system | select (official) | test (official) | test, jersey ignored |
|---|---|---|---|
| today (colour roles, EasyOCR) | 20.36%* | 31.58% | 54.16% |
| **crop model: roles, teams, jersey** | 61.22% | **59.14%** | 62.13% |
| crop model, sides from the whole clip | 57.59% | 62.35% | 65.05% |
| colour roles (step 2) + crop jersey | 56.03% | 55.51% | 58.04% |
| crop roles + EasyOCR jersey | 24.54% | 35.03% | 62.13% |

(* step-2 colour roles.) The jersey now costs ~3 pp instead of ~23. Side naming: the 250-frame rule breaks test
022 (21.8%), the whole-clip rule breaks select 038 (59.4 -> 23.2); where they disagree, the window with the larger
gap between the two teams' mean x was right in both cases -> parameter-free "larger margin" rule, scored next.
c1 training (12 epochs): select role 99.65%, jersey per crop 87.39%, team split 99.31% (best = epoch 12). c2
(384x192) training started. Track merge on team + jersey and the winner's short-track / off-pitch filter added
as options.

**c1 best.pt end to end (2026-11-22).** Official GS-HOTA, chosen on select (`cropmmmerge_g750_thr0.5_mv0.0`): select 71.93%, **test 69.45%** (w/o SNGS-050 69.71%), vs today 31.58%. Crop model alone (live-compatible): test 60.60%. Larger-margin side naming fixes SNGS-022 (21.80% -> 70.37%) and is neutral on select. Short-track filter adds nothing (69.40%). c2 (384x192) pending.

**c2 (384x192) end to end (2026-11-22).** Same best setting (`cropmmmerge_g750_thr0.5_mv0.0`): select 72.15% (c1 71.93%), test 69.26% (c1 69.45%), w/o SNGS-050 69.51%. Per-crop jersey on select 88.32% vs c1 87.39%. The larger input is a tie end to end; c1 (256x128, 2.25x fewer pixels) is the cheaper choice for latency.

**Online replay (2026-11-23, `scripts/downstream/crop_model/online_sim.py`).** c1, frame by frame with only the past; official GS-HOTA; chosen on select. "Emitted" = each box as it went out live; "revised" = stored record after late corrections.
- Side naming online (sticky larger-gap rule over everything seen so far) = the batch rule: revised test 63.84% (batch 63.84%). Rolling 250-frame windows are worse (54%).
- Online merge (min track age 50, never undone): revised test 65.60% (batch merge 69.45%). Keeps ~1/3 of the merge gain.
- Emitted live feed: best 53.71% (fit teams at frame 75, no merge); with merge 52.33%. The gap to revised is cold start (no team before the fit, early jersey guesses), and mid-track id changes. Merges should go out as correction events, not id changes on the live feed.

## Step 5: tracker (2026-11-23)

`scripts/downstream/tracker/`: `gshota_live.py --save_dets` saved variant C's raw student detections (conf >= 0.1),
T2 ball and the calibrator's H per frame; `embed_dets.py` ran c1 on every detection; `tracker_replay.py` re-ran 24
trackers and scored each through four downstream outputs (all frozen from step 4). Replaying today's ByteTrack
reproduces step 4's numbers exactly. Reports: `data/outputs/downstream/tracker/report_round1.md`, `report_round2.md`.

| tracker (official test GS-HOTA) | batch + merge | batch, no merge | online stored | live feed | ids / seq |
|---|---|---|---|---|---|
| ByteTrack today (buffer 30, match 0.8) | 69.45% | 63.84% | 65.60% | 53.71% | 231 |
| **ByteTrack, match 0.9 (chosen on select, all 4 columns)** | **70.30%** | **65.12%** | **67.03%** | **54.48%** | 189 |
| ByteTrack, match 0.9, buffer 150 | 70.43% | 65.28% | 67.12% | 54.56% | 187 |
| own tracker, re-id 250 frames with jersey match | 67.75% | 65.35% | 67.71% | 54.28% | 62 |
| own tracker + camera-motion compensation | 63.01% | 56.98% | 61.08% | 47.97% | 146 |

- `match_thresh` 0.9 (IoU >= 0.1 instead of 0.2 to keep a track) is the gain; buffer length changes < 0.2 pp;
  0.95 is worse; feeding the low boxes (>= 0.1) does not help.
- Camera-motion compensation from inv(H_t) H_{t-1} costs 4-7 pp: H jumps when NBJW re-fits every 5th frame, which
  moves every box. A pixel-based camera-motion estimate (not H) would be needed to test the idea properly.
- Long-term re-id in my own tracker cuts ids to 43-62 per sequence; without a jersey check it joins the wrong
  players (team embeddings separate teams, not people). With the jersey check it is the best "no merge" tracker on
  test (65.35%), but not on select, so not chosen.

## Step 6: track identity on the 76.60 batch pipeline (started 2026-11-25)

| step | status |
|---|---|
| 6.1 perfect-id ceiling, swaps vs breaks (`tracker/id_ceiling.py`) | done: ceiling 84.34 (+7.74) on test; swaps are the larger part |
| 6.2 cut swapped tracks (jersey change, position jump, crossings), then re-merge | not started; on top of the 6.3 tracker |
| 6.3 OC-SORT, optical-flow compensation, pitch metres (`tracker/oc_replay.py`) | done: pitch metres, 3-frame memory 79.77 test; OC-SORT itself ~0. **Adopted for the batch chain (user, 2026-11-29)** in `submission/run_submission.py`; the strict select pick (OC-SORT, 77.30) was not taken. Tried in `mock_data/compile_match.py` and reverted (fragments tracks while the jersey merge is off) |
| 6.4 player re-id embedding / BoT-SORT / Deep OC-SORT | not started |

Numbers: `docs/results/DOWNSTREAM_CROP_MODEL.md`, steps 6.1 and 6.3. Full-match work continues in `docs/plans/FULL_MATCH_PLAN.md`.
