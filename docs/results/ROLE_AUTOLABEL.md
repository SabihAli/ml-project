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

## Step 4: goalkeeper or referee per kit group (2026-12-03)

`scripts/downstream/role_autolabel/gkref.py`. Starts from round 2's labels; the tracks it calls goalkeeper or referee ("odd" tracks)
are grouped by kit (average-linkage cosine on the torso histograms) over a whole mini-match, and each group is decided at once:
crowd (>= 4 boxes in one frame: part of a team, so players), numbers (share of tracks with a jersey-labeller number), how many at once,
touchline and goal-area share. GSR has no full matches: each game's select clips are one mini-match and its test clips another
(3 games x 2, 3-7 clips each). Settings chosen on the select mini-matches (2,592 combinations), frozen for test. Box level:

| test (frozen) | goalkeeper P / R | referee P / R | player P / R |
|---|---|---|---|
| round 2: position rule per track | 84.3 / 83.1 | 67.2 / 94.0 | 99.5 / 96.1 |
| **kit groups** (link 0.25, crowd 4, at once < 2, goal area >= 0.3, touchline < 0.2, numbers >= 0.2) | 84.2 / **89.6** | **82.8** / 93.6 | 99.5 / **98.1** |
| same, without numbers | 86.5 / 89.6 | 81.7 / 93.6 | 99.5 / 98.1 |
| same, without the crowd rule | 59.7 / 89.6 | 82.8 / 93.6 | 99.5 / 96.1 |

- Most of round 2's referee errors were not goalkeepers but a whole team: in game 3 (044, 045, 051, 054) KMeans left one team's kit
  outside the two "team" clusters, so 5-6k player boxes per split were called referee. The crowd rule returns them as players
  (their team side is not assigned yet).
- Numbers do not help on GSR: the jersey labeller finds a number on 19 of 195 odd tracks (goalkeepers are far from the camera and
  their tracks are short); select picks a numbers rule, test is slightly better without it.
- Mini-matches are 1.5-3.5 min. On a full match the at-once and goal-area evidence covers 90 minutes; not measured yet.

## On SoccerNet footage (2026-12-05)

The labeller runs on 330 windows (`scripts/downstream/trainset/label_windows.py`), with three additions checked on GSR:

| addition | rule | GSR test |
|---|---|---|
| one referee in open play | 2+ referee tracks away from the touchline that share ≥ 10 frames: only the one least like either team keeps the label; the others get none | referee precision 78.8 → 90.2%; players stay 99.2%. Relabelling them as players instead dropped player precision to 97.9% |
| motion agreement | goalkeeper = ≥ 20% of positions in an 18-yard box and ≤ 40 m covered; goalkeeper / referee labels kept only where kit groups and motion agree | motion alone 94.4% of boxes right; agreement 100% (select and test), 85% kept |
| graphics corners | box centre in the outer 12% of the width and the top 12% / bottom 15% of the height: no label | costs 1.85% of boxes; stillness rules dropped 4-19% of real players |

Speed did not separate goalkeepers from referees; distance covered did (the user's idea). Details: `docs/architecture/FOOTAGE_LABELLER.md` §4.
