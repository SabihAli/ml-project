# Footage labeller: role, team, "other" and jersey labels on unlabelled SoccerNet footage

Status 2026-12-05: all four queues done; labels for train and val are complete. Part of `docs/plans/FULL_MATCH_PLAN.md` step 5. This page records how the labeller works, what was decided and
why, with the measurement behind each decision. The labels train the crop model in step 6.

Code: `scripts/downstream/trainset/`. Outputs: `data/outputs/downstream/trainset/` (gitignored).

## 1. Data and split

- **Footage.** 330 windows of SoccerNet broadcast, each about 30 s at 25 fps, laid out as GSR clips. They come from 66 matches and
  are in `data/pseudo_gsr/test/<PSL-xxxxx>/img1`. `index.json` maps each window to its source match.
- **Split** (`data/pseudo_gsr/split.json`, `make_split.py`). The split is by match, so no match is in two splits.

  | split | matches | windows |
  |---|---|---|
  | train | 49 | 294 |
  | val | 6 | 36 |
  | held out | 11 | 66 |

  - Held out: every match with Barcelona or Manchester City (`HOLD`). This is where the full-match test set comes from.
  - Val is a seeded 1/8 of the remaining matches.
  - Nothing in the held-out windows is labelled or trained on. The rule is that labelling must not overfit to Barcelona vs City.
- **Checks.** Each labelling rule is chosen on GSR `select` and frozen for GSR `test`. Rules are then checked by eye on the val
  windows. GSR has true labels; the SoccerNet windows do not.
- **Later.** The user has access to SoccerNet's full ~500-match footage. It is the planned way to raise recall: longer tracks show
  more backs. The labeller runs per window, so it can run on full matches unchanged.

## 2. Inference on the windows (same chain as the best batch pipeline)

`run_submission.py infer --data data/pseudo_gsr` (the `--data` option was added for this). It took about 2.8 min per window on an
RTX 3090.

- **Detector:** student `runs/student/d3_s1920_c5_fwd_t03`, confidence 0.40.
- **Crop model:** `runs/crop_model/c1_osnet_256`. Role, digit and team-embedding outputs are cached per box in `infer/<window>.pkl` as
  `d["E"]`, in the same order as the frames' boxes.
- **Calibration:** NBJW, then the smoothed calibration of the 79.77 pipeline
  (`cr.smooth(cr.build(rows, {mc.CFG: ...}), Ms, *mc.SMOOTH)`).
- **Tracker:** the adopted batch tracker, ByteTrack in pitch metres (`oc_replay.ADOPTED = byte_pitch_S4.0_m0.9_b3`), on the smoothed
  H. This is the same call as `run_submission.py write`.

## 3. Tracks (`label_windows.py tracks_of`, cached in `tracks_v2/`)

- **Wide-shot gate.** A frame's pitch positions are used only when the frame has a smoothed H and at least 4 athlete boxes no taller
  than 300 px. Close-ups keep a carried H that is wrong (`inspect_infer.py` draws the inverse-H lines). The share of wide frames is
  stored per window.
- **Kit feature per track:** `kit.hist_norm`, an HSV histogram of the torso with saturation and brightness divided by those of the
  grass in the same box. It removes shadow and floodlight shifts.
  - On GSR it is equal to the old histogram: select F1 84.0 vs 84.5, test 87.4 vs 86.0.
  - The kit threshold stays at 0.6. The raw histogram is kept as `hist_raw`.
- **Stored per track:** boxes (`ltwh`, `fno`), pitch positions from wide frames (`xyb`, `pos`) and the histograms.

## 4. Roles and teams (`label_windows.py`, writes `labels/<window>.pkl` = {track: (role, team or None)})

Each step runs per match: all of a match's windows together form one mini-match.

| order | step | rule | measured |
|---|---|---|---|
| 1 | kit clusters | `autolabel.label(tracks, **gkref.BASE)`: kit clusters per clip; the two heaviest are the teams | GSR test: player 99.5% P, team split 97.8% |
| 2 | kit groups for the rest | `gkref.decide` with link 0.25, crowd 4, conc 2, goal area 0.3, touchline 0.2, numbers off: tracks that are not players are grouped by kit across the match, and each group is decided as crowd (≥ 4 at once = a team), goalkeeper (goal area) or referee | GSR test: goalkeeper 84 / 90, referee 83 / 94, players 99.5 / 98 (P / R); jersey numbers add nothing |
| 3 | too many referees | `fix()`: a referee track that is on screen with more than 3 "referees" in ≥ 20% of its frames gets no label | removed the extra referees seen on val by eye |
| 4 | one referee in open play | `ref_count.one_referee(mode="drop")`: when two or more referee tracks away from the touchline share ≥ 10 frames, the one whose kit is least like either team stays referee and the others get **no label** | GSR test: referee precision 78.8% → 90.2%, player precision stays 99.2% |
| 5 | goalkeeper vs referee by motion | `motion_agree()`: goalkeeper = ≥ 20% of positions in an 18-yard box **and** ≤ 40 m distance covered in the window. A goalkeeper or referee label is kept only when motion gives the same role; otherwise (or with too few positions) the track gets no label | motion alone, GSR test: 94.4% of boxes right. Kept only on agreement: 100% right on select and test, 85% of boxes kept |
| 6 | graphics | `corner()`, per box: a box centre in the outer 12% of the width and the top 12% or bottom 15% of the height gets no label (score bug, logos) | costs 1.85% of boxes |

**Decisions and why:**
- **Distance covered, not speed.** This was the user's idea: a referee covers far more ground than a goalkeeper, and a goalkeeper
  stays in the 18-yard box. Speed alone did not separate them.
- **Drop, not relabel, for the one-referee rule.** Relabelling the extra referees as players of the nearer team dropped player
  precision to 97.9%: 7 real referees became players.
- **Logos per box, not stillness.** Stillness rules dropped 4–19% of real player boxes, because a track can latch from a player onto
  a logo.
- **Unlabelled is fine.** Unlabelled ("grey") boxes are left out of training. They are never used as a negative of any class.
  - On the train + val windows, 84% of boxes have a role label.
  - Still to check: what the grey boxes are, on GSR. If one class is hidden in them (for example goalkeepers), the class balance
    in training shifts.
- **Known gap.** Players found by the crowd rule have no team (`player` with team None). They train the role head, not the team
  embedding.

**Checks.** `checks()` reports, per window, the share of frames with more than 4 referees, more than 12 players in one team, or more
than 3 goalkeepers.
- Train + val: 0.00%, 0.96% and 0.05%.
- The user checked 48 frames from 24 matches by eye: "player and team labels are good" (`review_sheet.py`, `review/`).

## 5. "Other" (ball boys, stewards, staff) (`other_rule.py`, `other_vlm.py`, writes `other/<split>.pkl`)

1. **Off the pitch.** The track is more than 3 m outside the lines in over 80% of its positions (at least 25 positions).
2. **Kit unlike everyone on the pitch.** The kit cosine is below 0.6 to both team centroids and to the officials' centroid.
3. **Qwen3-VL-8B** (`vlm/qwen_pilot.py`), on 5 crops spread over the track, is asked what the person **wears**: team kit, referee
   uniform, bib/vest, or ordinary clothes. The track is "other" when bib + clothes ≥ 4 of 5.

| candidate rule | right by eye (val) |
|---|---|
| off the pitch alone | ~30%: mostly throw-ins, corners, linesmen |
| + kit unlike teams and officials | ~75% |
| + Qwen asked the **role** | fails: it calls ball boys and stewards "player"; 2 of 32 kept |
| + Qwen asked what the person **wears** | 19 of 32 kept, **all right**; 5 ball boys missed; every player at the line and every linesman rejected |

19 of 19 is a small sample. The val sheet is `other/val_wear_sheet.jpg`.

Train (2026-12-05): 20 of 161 candidates kept. Qwen said kit for 121 of the rejected and referee for 20. By eye about 18 of the 20 are right:
stewards, substitutes in bibs, a coach, seated staff. Two are players in kit (one with a mascot). That is far too few for the class, so
GSR's "other" labels have to carry it in step 6 (`other/train_other.jpg`).

## 6. Jersey numbers (`jersey_windows.py` → `jersey/`, `jersey_vlm_windows.py` → `jersey_v2/`)

**Readers.** Grad's single-stage ViT-B/8 (uncertainty) and Koshkina & Elder's legibility ResNet-34 + PARSeq on a pose-guided torso
crop. The fixed torso box (15–50% of the height, 18% side margins) is used when pose finds none.
- Both are non-commercial: CC BY-NC-SA 4.0 and CC BY-NC 3.0, approved by the user. Their code and weights live outside the repo
  (`G:/Sabih/ext`).
- Crops: every 5th frame, boxes of tracks labelled player or goalkeeper, not in a graphics corner.
- The raw reads per crop are saved to `jersey/raw/` (number, uncertainty, legibility, Koshkina text). Label rules are recomputed
  from them with `--relabel` in seconds.

**Label rule** (adopted 2026-12-05). On GSR the numbers are per track, so precision there checks the number, not whether it shows.

| version | rule | GSR test precision | GSR test crops | numbered tracks (of 248) |
|---|---|---|---|---|
| v0 (2026-12-04) | both agree (uncertainty ≤ 0.8, legibility ≥ 0.3, same number), track majority ≥ 50%, ≥ 2 votes; per crop only | 99.1% | 4,603 | 208 |
| looser | uncertainty ≤ 1.0, no legibility floor, 1 vote | 98.9% | 5,115 | 246 |
| **v1 = looser + copy** | the track's agreed number also labels its other crops with legibility ≥ 0.5 | **96.9%** | **7,416 (+61%)** | **246** |
| v2 = v1 + Qwen check | `jersey_vlm_windows.py`, see below | not measured on GSR as a labeller | | |

- **Copy along the track (user's decision).** About 3% noise is acceptable. By eye, about 15% of copied crops do not show the number:
  front views, or another player in the box. That is not counted in the 96.9%. Copying to every crop of the track was rejected; it
  labels about 85% of crops, mostly without a visible number.
- **Qwen check, v2.** For every numbered track, Qwen reads the 3 most legible labelled crops ("the number, or none"). When at least
  2 answers give the same *other* number, the whole track loses its labels.
  - On GSR, the same veto on the crop model's pooled reading raised precision from 87.3% to 95.3%.
  - On 2 val windows it vetoed 9% of tracks with single answers allowed. Single-answer vetoes were mostly blurred crops and wrong
    as often as right, so a veto needs ≥ 2 matching answers.
  - `jersey_v1` (`jersey/`) is kept for comparison.
- **Qwen gives no recall.** v1 already numbers nearly every track that has a legible crop: on 2 val windows, 184 → 185 tracks with
  Qwen + crop-model agreement added. About half of player tracks never show a legible crop (front-on, small, short, blurred). That
  limit comes from the footage, not the labeller; the 500 matches are the answer.
- **Yield on the 330 windows (2026-12-05 run).** v0: 8–11% of crops read. v1: 157,682 of 777,877 crops (20.3%), 19,769 numbered tracks.
  v2: 141,315 crops, 18,205 tracks (7.9% of tracks vetoed). That is more than the ~3% noise expected on GSR, so some vetoes are Qwen's
  mistakes: on 2 val windows about 3 of 9 two-answer vetoes removed a correct number. Losing a correct label costs recall only.

## 7. Jersey decisions at inference (crop model; for step 6 and the pipeline)

`scripts/downstream/crop_model/jersey_context.py` and `jersey_vlm.py`. GSR boxes and tracks, every 5th frame, crop model
c1_osnet_256. Settings were chosen on select for track F1 and frozen for test: 317 tracks, 248 with a number.

| track decision | test F1 | precision | recall |
|---|---|---|---|
| today: confidence vote (`e2e_crop_model.apply_jersey`, thr 0.5) | 83.9% | 74.8% | 95.6% |
| vote weighted by Koshkina legibility | 86.2% | 80.0% | 93.5% |
| **pooled:** legibility-weighted mean of the digit heads' log-probabilities over crops with legibility ≥ 0.3 | **90.7%** | 87.3% | 94.4% |
| pooled, blanked when Qwen reads another number (select prefers pooled alone, 91.9 vs 91.2) | 93.0% | 95.3% | 90.7% |
| number only when pooled and Qwen agree | 91.3% | 98.6% | 85.1% |

- **Pooling gains from leaving out unreadable crops.** For linear heads it is the same decision as averaging the features and
  reading once. Box height, and the model's own "no number" output, do not help as weights: the digit heads were trained only on
  numbered crops, so they always believe a number is shown.
- **Step 6 adds a "number visible?" head to the crop model.**
  - Positives: crops where the readers agree.
  - Negatives: crops with very low legibility.
  - This brings pooling's gain in-house, with no outside legibility model at inference.
- **Caveats.**
  - GSR tracks are perfect, so mixed tracks from our tracker will lower these numbers.
  - The readers were trained on SoccerNet data that may overlap GSR.
- **No VLM at inference.** Qwen (8B) is too slow to run live. It is used only in labelling.

## 8. Class balance for training (step 6 plan)

Val labels: player 419k boxes (93.5%), referee 22k, goalkeeper 7.2k, other 0 (before the "other" check). The crop model already
weights the role loss by 1/√frequency.

Plan:
- cap crops per track (about 20), so long tracks do not dominate
- a role-balanced sampler across matches (about 50 / 20 / 20 / 10 player / goalkeeper / referee / other)
- GSR's true labels as the anchor for goalkeeper, referee and other
- per-class metrics, not overall accuracy

## 9. Run order (unattended queue)

| script | does |
|---|---|
| `queue.sh` | waits for 330 inference dumps → `label_windows.py --split train` → `jersey_windows.py --split all` → logs "QUEUE DONE" |
| `queue2.sh` | → `other_vlm.py --split train` → "QUEUE2 DONE" |
| `queue3.sh` | → `jersey_windows.py --split all --relabel` (v1 rule) → "QUEUE3 DONE" |
| `queue4.sh` | after 2 and 3 → `jersey_vlm_windows.py --split all` (Qwen check, v2) → "QUEUE4 DONE" |

Log: `data/outputs/downstream/trainset/queue.log`.

**Checking by eye:**
- `review_sheet.py`: full frames from one window per match, boxes coloured by label, numbers on top.
- `review_sheet.py --same_as review --relabel` redraws the same frames with the current jersey rule.

## 10. Scripts

| script | role |
|---|---|
| `make_split.py` | match-level split, Barcelona / City held out |
| `inspect_infer.py` | draws inverse-H pitch lines and boxes, to check calibration on the windows |
| `kit.py` | shade-normalised kit histogram, compared on GSR |
| `label_windows.py` | tracks, roles and teams, checks, render |
| `gk_ref_motion.py` | goalkeeper / referee from motion on GSR tracks. Its saved report shows the speed rule; the distance rule (`MOTION` in `label_windows.py`) was measured in the 2026-12-05 session |
| `ref_count.py` | one-referee rule, drop vs team, on GSR |
| `other_rule.py`, `other_vlm.py` | "other" candidates and the Qwen wear check |
| `jersey_windows.py` | readers on the windows; v1 labels; `--relabel` |
| `jersey_recall.py` | looser thresholds and copy along the track, on GSR |
| `jersey_vlm_windows.py` | Qwen check → v2 |
| `review_sheet.py` | frames for checking by eye |

## 11. Open

- **Generalisation.** Unverified until the user's Barcelona–City test set is labelled (4 of 300 frames so far).
- **Grey boxes.** Measure what they are on GSR.
- **Crowd-rule players.** They have no team.
- **Reader overlap.** GSR / SoccerNet overlap may flatter the jersey readers' GSR numbers.
- **Copied crops.** Check their visibility on the windows by eye (`review_jersey2/`).
