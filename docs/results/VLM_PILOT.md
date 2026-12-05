# Ultralytics VLM pilot on GSR (2026-12-04)

`scripts/downstream/vlm/pilot.py`. Hosted model `vlm-4b` (POST https://api.ultralytics.com/v1/predict, launched 2026-12-02; free for
a limited time, 100 requests/min per account; returns boxes and labels only, no scores, no text). One request per frame, frames
spread over GSR's 25 select / test clips, compared with GSR's labels (boxes matched at IoU >= 0.5, ball 0.1). Responses cached in
`data/outputs/downstream/vlm/cache/`. Key: user environment variable `ULTRALYTICS_API_KEY` (not in the repo). User checked
SoccerNet's terms for sending frames (2026-12-04).

## Roles (200 frames, prompts "football player", "goalkeeper", "referee", "football"; 6.7 min)

| class | precision | recall | GSR boxes |
|---|---|---|---|
| player | 92.3% | 91.3% | 2,770 |
| goalkeeper | 78.4% | 86.6% | 134 |
| referee | 91.6% | 78.2% | 266 |
| ball | 88.9% | 72.3% | 188 |

Any person, role ignored: 92.8% / 91.0%. Main confusions: referee -> player 61, goalkeeper -> player 25, referee -> goalkeeper 12.
Per frame, untuned, no tracking. For comparison (different measurement: our boxes and tracks, `ROLE_AUTOLABEL.md` step 4, test):
kit groups give goalkeeper 84 / 90, referee 83 / 94, player 99.5 / 98. The VLM does not depend on kits seen in training.

## Jersey numbers (40 frames, 99 prompts "player wearing jersey number N"; 1.3 min)

297 boxes, 204 on a GSR person, **45.1% with the right number** (lower bound: GSR numbers are per track, so hidden numbers count as
wrong). Our jersey labeller: 71.2% per crop, 99.4% with the track filter (`JERSEY_OCR_LABELLER.md`). Not usable for numbers.

## Qwen3-VL-8B-Instruct, local (2026-12-04)

`scripts/downstream/vlm/qwen_pilot.py`. Apache-2.0 weights (17 GB) in `G:/Sabih/ext/models`, transformers 5.26 in `G:/Sabih/ext/pylib_qwen`
(outside the project venv). Same 200 frames, but GSR's own boxes (3,173 person crops, 10% margin, 256 px tall), one question per crop,
greedy decoding. 5.8 min on the RTX 3090.

| roles, per crop | precision | recall |
|---|---|---|
| player | 98.1% | 96.1% |
| goalkeeper | 72.7% | 77.6% |
| referee | 75.4% | 88.7% |

Main confusions: player -> referee 68, player -> goalkeeper 34, goalkeeper -> player 27, referee -> player 24. A crop hides the context
(which kit is a team's, where on the pitch), which the frame-level Ultralytics VLM and the kit groups have.

Jersey numbers: a number on 49.4% of 2,901 player / goalkeeper crops; **44.3% right** where GSR has one. Not usable (Ultralytics VLM
45.1%, our reader 71.2% per crop, 99.4% with the track filter).

## Qwen3-VL-8B as a checker (2026-12-05)

Qwen is weak as a lone reader. It is useful as a check on candidates another rule has already found:

- **"Other" (ball boys, stewards, staff).**
  - Asked the role, Qwen called ball boys and stewards "player": 2 of 32 val candidates kept.
  - Asked what the person **wears** (team kit / referee uniform / bib / ordinary clothes; other when bib + clothes ≥ 4 of 5 crops): 19 of 32 kept, all right by eye.
  - It rejected all players and linesmen at the line, and missed 5 ball boys.
  - `trainset/other_vlm.py`.
- **Jersey numbers, second reader on GSR tracks** (3 most legible crops per track; `crop_model/jersey_vlm.py`).

  | | test F1 | precision | recall |
  |---|---|---|---|
  | Qwen alone | 86.2% | 86.6% | 85.9% |
  | Crop model pooled + Qwen veto | 93.0% | 95.3% | 90.7% |
  | Number only when both agree | 91.3% | 98.6% | 85.1% |

  Qwen adds no recall. It is used as a veto on the footage jersey labels (`trainset/jersey_vlm_windows.py`).
