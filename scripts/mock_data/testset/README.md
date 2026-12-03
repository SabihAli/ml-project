# Hand-checked test set for a full match

The compiled match dataset (`compile_match.py`) is pipeline predictions. This folder makes a small set of frames a person checks, so the
pipeline can be scored on that match.

1. `build.py` picks 10 random 30 s clips (seeded, both halves, clips the pipeline dropped included) and extracts one frame per second
   (300 frames) with the pipeline's boxes, roles and team pre-filled. Jersey numbers are left blank on purpose.
2. `annotate.py --root data/mock_testset`, then open http://127.0.0.1:8765. Press `?` for the keys. Set "kit 0 is" once at the top.
   Per frame: `w` wide / other view; `c` pitch lines good / bad (or click 4+ landmarks and Fit); fix every box: role, club, number
   or player id; `n` + drag for a missed person, `m` + click for the ball; `f` when done. Saved after every change to
   `data/mock_testset/labels/<clip>.json`; stopping the server or closing the page loses nothing.
   - Labels carry forward: editing or accepting (`a`) a box confirms it and copies its labels to the later frames of the same
     pipeline track (dashed), up to the next box confirmed there; never backwards, so fixing a swap at a frame re-fills only
     the frames after it. A new frame also copies from the last done frame (same track first, then nearest on the pitch).
   - `x` resets a frame to the pipeline boxes. A known player whose number is hidden in a frame still gets the number.
   - Player ids are per club (per role for referees): `a` for a City player and `a` for a referee are different people.
3. `score.py --root data/mock_testset --pred data/mock_dataset [other compiled datasets]`: coverage (wide frames the pipeline
   dropped), person and ball recall / precision, role / team / jersey accuracy, GS-HOTA on frames with good pitch lines.

Notes
- Positions come from the pipeline's own calibration where its lines were marked good, otherwise from the manual landmarks. So the
  position part is only as independent as that check.
- One frame per second: AssA measures identity at 1 s steps.
- Scoring the pipeline against its own pre-labels gives 85.8 (not 100): the dataset's positions are smoothed +-8 frames.
