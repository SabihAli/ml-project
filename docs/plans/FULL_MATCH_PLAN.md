# Full-match quality plan (started 2026-11-29)

**Status (2026-12-05): steps 1-4 done on GSR; step 5 labels done on the 330 windows (train + val); step 6 (fine-tune) next.** The footage
labeller and every decision behind it: `docs/architecture/FOOTAGE_LABELLER.md`. Results: `docs/results/ROLE_AUTOLABEL.md`,
`docs/results/JERSEY_OCR_LABELLER.md`, `docs/results/VLM_PILOT.md`; measurements in `docs/path_b/PERF_LOG.md`.

## Why

The batch pipeline scores 79.77% (repo scorer) on 15 GSR test clips (`docs/architecture/BEST_PIPELINE.md`), but its full-match
output on Barcelona 4-0 Manchester City (2016, Champions League; `scripts/mock_data/`, `data/mock_dataset`) is poor. Every GSR clip
we train and test on comes from 9 Swiss Super League games, so the match is out of domain. Diagnosis (2026-11-29, PERF_LOG):

| part | finding |
|---|---|
| athlete boxes, two-team split | look right on sampled frames; not measured |
| roles | the crop model's role head calls City's kit goalkeeper (~390k boxes); `compile_match.py` repairs roles per match from kits |
| jersey numbers | 67.9% of read numbers repeat a team-mate's in the same frame: blanked, so the jersey-based track merge is off |
| tracks | 27,338 ids, median length 1 frame; the batch pitch-metre tracker fragments them further without the merge (tried, reverted) |
| frames | 201 of 369 live shots dropped and 18.6 of 72.5 min lost inside kept shots; ~3 of 12 sampled dropped frames were normal wide shots |

Jersey numbers block three things at once: jersey labels, the track merge, and the better tracker.

## Steps

| step | what | status |
|---|---|---|
| 1 | hand-checked test set: 10 random clips, 1 frame/s, 300 frames (`scripts/mock_data/testset/`: build, browser annotator, scorer) | tool done; labelling by the user in progress (4 frames) |
| 2 | role auto-labeller without a role model: kit clusters per clip, two heaviest = teams, others goalkeeper / referee by position (`scripts/downstream/role_autolabel/`) | done on GSR: players 99.5% P, team split 97.8%; goalkeeper 84% / referee 66% precision, not usable alone |
| 3 | jersey labeller: SoccerNet legibility + PARSeq readers (Koshkina & Elder, CC BY-NC 3.0, user-approved), pose torso crop (yolo11n-pose), per-crop reads kept when they agree with the track majority (`scripts/downstream/jersey_ocr/`) | done on GSR: test 99.4% precision on 10.0% of crops, 132 of 248 numbered tracks; 2026-12-04: Grad's single-stage model added, both readers must agree: test 99.1% on 13.8% of crops, 208 tracks |
| 4 | goalkeeper / referee without people: group non-team tracks by kit over a whole match and decide per group: crowd (>= 4 at once = a team), at once, goal area, touchline, numbers (`role_autolabel/gkref.py`) | done on GSR mini-matches: test goalkeeper 84 / 90 (P / R), referee 83 / 94, players 99.5 / 98; numbers add nothing on GSR; full-match check pending |
| 5 | label SoccerNet footage: 330 windows of 66 matches, split by match (train 49 / val 6; 11 Barcelona or City matches held out). Roles from steps 2 + 4 plus a one-referee rule, goalkeeper / referee kept only when motion agrees, graphics corners; "other" from position + kit + Qwen (what the person wears); jerseys from step 3, looser + copied along the track, then a Qwen check (`scripts/downstream/trainset/`, `docs/architecture/FOOTAGE_LABELLER.md`) | done 2026-12-05 for train + val: role / team labels (84% of boxes), jersey v2 141,315 crops / 18,205 tracks, "other" 39 tracks (too few: GSR has to carry that class). Roles and teams checked by eye by the user on 48 frames of 24 matches |
| 6 | fine-tune the crop model's role and digit heads on those labels mixed with GSR; score on GSR and the test set. Planned: crops per track capped (~20), role-balanced sampler across matches, GSR labels as the goalkeeper / referee / other anchor, per-class metrics; a "number visible?" head so the track's jersey can be pooled over readable crops (GSR test F1 83.9 -> 90.7 with an outside legibility model) | not started |
| 7 | with trusted jerseys: turn the merge and the pitch-metre tracker on in `compile_match.py`; fix the dropped wide shots (calibration rejection) | not started |

## Rules

- Nothing from the 10 test-set clips goes into training labels.
- Settings chosen on GSR `select`, frozen for `test`, as everywhere else.
- Jersey labels: since 2026-12-05 a track's agreed number is copied to its crops with legibility >= 0.5 (user's decision: GSR test
  96.9% precision, +61% crops; ~15% of copied crops do not show the number). Roles may be labelled per track.
- Unlabelled boxes are left out of training, never used as negatives.
- No VLM at inference (too slow); Qwen3-VL-8B is used in labelling only ("other", jersey check).
- More footage later: the user has SoccerNet's full ~500 matches; jersey recall on 30 s windows is limited by footage.
- VLMs tried for labels (`docs/results/VLM_PILOT.md`): Ultralytics VLM and Qwen3-VL-8B read numbers poorly alone (44-45% per crop);
  roles 73-92% per frame / crop. Qwen as a check works: asked what a person wears ("other"), and as a second jersey reader (veto).
- The readers in step 3 are non-commercial (Koshkina CC BY-NC 3.0, Grad CC BY-NC-SA 4.0); weights and their code stay outside the repo (`G:/Sabih/ext`).
