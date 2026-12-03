# Full-match quality plan (started 2026-11-29)

**Status: steps 1-3 done (tools and labellers checked on GSR); step 4 (goalkeeper / referee) next.** Results:
`docs/results/ROLE_AUTOLABEL.md`, `docs/results/JERSEY_OCR_LABELLER.md`; measurements in `docs/path_b/PERF_LOG.md`.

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
| 3 | jersey labeller: SoccerNet legibility + PARSeq readers (Koshkina & Elder, CC BY-NC 3.0, user-approved), pose torso crop (yolo11n-pose), per-crop reads kept when they agree with the track majority (`scripts/downstream/jersey_ocr/`) | done on GSR: test 99.4% precision on 10.0% of crops, 132 of 248 numbered tracks |
| 4 | goalkeeper / referee without people: group non-team tracks by kit over a whole match; officials = kit seen 2-3 times at once, on touchlines, never a readable number; goalkeepers = one person per kit, near one goal, with numbers. Checked on GSR games pooled into mini-matches and on the test set | next |
| 5 | label SoccerNet footage (Barcelona-City first, test-set clips held out; then other matches): roles from steps 2 + 4, jerseys from step 3 | not started |
| 6 | fine-tune the crop model's role and digit heads on those labels mixed with GSR; score on GSR and the test set | not started |
| 7 | with trusted jerseys: turn the merge and the pitch-metre tracker on in `compile_match.py`; fix the dropped wide shots (calibration rejection) | not started |

## Rules

- Nothing from the 10 test-set clips goes into training labels.
- Settings chosen on GSR `select`, frozen for `test`, as everywhere else.
- Jersey labels are per crop: a crop gets a number only when it shows one (no copying along tracks); roles may be labelled per track.
- The readers in step 3 are non-commercial (CC BY-NC 3.0); weights and their code stay outside the repo (`G:/Sabih/ext`).
