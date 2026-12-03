# Role auto-labeller, checked on GSR (2026-11-30)

`scripts/downstream/role_autolabel/autolabel.py` (CPU, ~1-2 min). Role labels without a role model, for training data on
unlabelled footage. Per clip: tracks from the adopted pitch-metre ByteTrack; kit feature per track (crop-model team embedding
`emb`, or a torso HSV histogram `hist` that needs no learned model); KMeans(k) on tracks off the touchlines, the two heaviest
clusters are the teams; other tracks are goalkeepers (median |x| >= gk_x) or referees. Box level against GSR labels, 10 select clips
(settings) / 15 test clips (frozen). Report: `data/outputs/downstream/role_autolabel/report.md`.

| version (test) | boxes labelled | player P / R | goalkeeper P / R | referee P / R | team split |
|---|---|---|---|---|---|
| round 1: KMeans(2) on mid-pitch tracks, hist | 99.3% | 99.5 / 96.1 | 75.4 / 86.8 | 70.7 / 86.6 | 97.8% |
| **round 2: KMeans(k), two heaviest = teams, hist (k 3, kit 0.6, gk_x 40)** | 99.3% | **99.5 / 95.6** | 84.3 / 82.8 | 66.2 / 89.7 | 97.8% |
| round 2, emb (k 4, kit 0.8) | 99.3% | 98.7 / 95.4 | 66.9 / 61.3 | 67.5 / 89.9 | 99.3% |
| round 3: + "unsure" band, chosen for worst-class precision, hist | 91.1% | 99.3 / 94.0 | 91.0 / 61.8 | 82.4 / 52.0 | 98.3% |
| baseline: crop-model role head (trained on GSR, in-domain; does not transfer) | 99.6% | 99.8 / 99.5 | 99.4 / 96.4 | 98.8 / 99.2 | |

- Round 1 failed on clips where play stays in one half (027, 056: no mid-pitch tracks, no labels) and when KMeans(2) split
  one team's kit, leaving it to be called referee (044, 045, 051, 054). Round 2 fixes both.
- Players and the team split are reliable from colour alone (99.5% precision, 97.8%). Goalkeeper vs referee is not: 66-84% precision.
  Precision can be bought only with recall (round 3).
- Non-team tracks are few (about 3-6 per 30 s clip: referee, linesmen, goalkeepers), so a person sorting them is cheap.
  Plan: auto-label players and teams; flag every non-team track (round 2 setting, high recall) for a human to sort.
