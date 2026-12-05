# Jersey-number labeller from the SoccerNet readers, checked on GSR (2026-11-30)

Readers: Koshkina & Elder (CVPRW 2024, github.com/mkoshkina/jersey-number-pipeline, **CC BY-NC 3.0, non-commercial**; user approved
for this use). Only the legibility ResNet-34 and the SoccerNet-fine-tuned PARSeq, run standalone (`scripts/downstream/jersey_ocr/reader.py`;
restricted unpickler, timm 0.9.5 outside the project venv in G:/Sabih/ext/pylib; their pose-guided crop replaced by a fixed torso box).
Check: `eval_gsr.py`, GSR boxes of the 25 select / test clips, every 5th frame, 54,347 player / goalkeeper crops. GSR labels numbers per
track, so this measures precision and yield, not visibility. Report: `data/outputs/downstream/jersey_ocr/report.md`.

Per crop (legibility >= 0.5): precision 39-67% by torso shape; best shape `t15-50` (15-50% of the box height, 18% side margins).
Strict cuts (legibility >= 0.99, confidence >= 0.99) reach 95-96% on ~10% of crops. Main errors: partial reads (43 -> 4),
confusions (42 -> 62, 13 -> 33), a bias to "10".

**Per crop, kept only when it agrees with its track's majority read** (`t15-50`, legibility >= 0.5, confidence >= 0.5, majority >= 60%,
>= 3 votes; best of 5 settings on select):

| | precision | crops labelled | tracks with a number |
|---|---|---|---|
| select | 99.6% | 3,653 | 98 of 167 |
| test | **98.7%** | 4,226 (12.6% of crops) | 154 of 248 |

Caveats: GSR tracks are perfect; on our tracker's tracks the majority filter sees mixed tracks. Visibility ("no number shown" negatives)
is not checked yet: needs a hand check. The settings were chosen among 5 hand-picked rows on select, not a full grid.

## Pose-guided torso crop (2026-11-30)

`reader.Pose`: Ultralytics yolo11n-pose (6 MB, G:/Sabih/ext/pose) on each player crop with a 15% margin; the paper's rule (box around
shoulders + hips at keypoint confidence >= 0.4, 5 px padding sides and top). `pose|t15-50` falls back to the fixed box when no pose is
found (47 of 7,456 legible test crops). Per crop (legibility >= 0.5): test precision 66.5% (fixed box) -> **71.2%** (pose).

With the track-majority filter, settings searched on select (legibility, confidence, majority share, votes: 240 combinations; most crops
at the select precision target), frozen for test:

| select target | crop | test precision | test crops labelled | tracks (of 248) |
|---|---|---|---|---|
| 98% | fixed t15-50 | 96.4% | 4,633 (13.9%) | 192 |
| 98% | pose | 96.9% | 4,941 (14.8%) | 196 |
| 99% | fixed t15-50 | 97.1% | 4,670 (14.0%) | 187 |
| 99% | pose | 97.7% | 4,379 (13.1%) | 166 |
| 99.5% | fixed t15-50 | 97.0% | 4,647 (13.9%) | 179 |
| **99.5%** | **pose** (legibility >= 0.9, majority >= 80%, >= 2 votes) | **99.4%** | 3,354 (10.0%) | 132 |

Adopted for training labels: pose, the 99.5% setting. The fixed box does not hold its select precision on test; pose does.

## Grad's single-stage uncertainty-aware model (2026-12-04)

`scripts/downstream/jersey_ocr/jnr_eval.py`. Grad, CVPRW 2025 (github.com/lukaszgrad/uncertainty-jnr; LICENSE file **CC BY-NC-SA 4.0**,
non-commercial; the README badge says CC-BY-SA). Released checkpoint: ViT-B/8 trained on SoccerNet (paper: test 86.37%, challenge 83.52%
tracklet accuracy; their better 200M-image models are not released). Code and 1 GB checkpoint in `G:/Sabih/ext/uncertainty-jnr`; the
checkpoint holds plain tensors only (loaded with `weights_only=True`); timm 0.9.5 from `G:/Sabih/ext/pylib`. Input: the whole GSR box;
the model drops head and legs itself. Same 54,347 crops as above. 4.2 min on the RTX 3090.

Per crop, test: uncertainty <= 0.3: **93.2% right** on 19.2% of numbered crops (Koshkina + pose crop: 71.2% on legible crops).

Track-majority filter, settings searched on select, frozen for test:

| reader | test precision | crops labelled | tracks (of 248) |
|---|---|---|---|
| Koshkina, pose (adopted 2026-11-30) | 99.4% | 3,354 (10.0%) | 132 |
| Grad (uncertainty <= 0.8, majority 0.5, 2 votes) | 98.1% | 5,830 (17.4%) | 223 |
| **both agree** (Grad uncertainty <= 0.8, Koshkina legibility >= 0.3, same number) | **99.1%** | **4,603 (13.8%)** | **208** |

**Adopted for training labels: both readers agree.** Nearly the same precision as Koshkina alone with 37% more crops and 58% more players.

Caveat: both readers were trained on SoccerNet's jersey dataset, which comes from SoccerNet broadcasts like GSR's; overlap with these
GSR clips is possible and would flatter both. The Barcelona-Man City test set is the independent check.

## More labels: looser thresholds and copying along the track (2026-12-05)

`scripts/downstream/trainset/jersey_recall.py`, using the cached reads above. GSR every 5th frame. Settings chosen on select, frozen for test.

| rule | test precision | test crops | tracks (of 248) |
|---|---|---|---|
| both agree (adopted 2026-12-04) | 99.1% | 4,603 | 208 |
| looser: uncertainty ≤ 1.0, no legibility floor, 1 vote | 98.9% | 5,115 | 246 |
| copy the track's number to crops with legibility ≥ 0.5 | 96.1% | 7,093 | 208 |
| **looser + copy (adopted for footage labels, user's decision)** | **96.9%** | **7,416** | **246** |
| copy to every crop of the track | 97.0% | 23,563 | 208 |

The precision column checks the number, not whether it shows. GSR gives one number per track.
- By eye, about 15% of copied crops are front views, or have another player in the box (`trainset/jersey_recall_copy.jpg`).
- On the SoccerNet windows, a Qwen3-VL-8B check then drops tracks where ≥ 2 of 3 Qwen answers give another number.
- See `docs/architecture/FOOTAGE_LABELLER.md` §6.
