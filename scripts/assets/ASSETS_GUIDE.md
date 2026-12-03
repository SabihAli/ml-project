# cv_service asset bundle

**Proprietary. Do not redistribute, do not commit.** Every file here is a model trained
in-house. `.gitignore` refuses `*.pt`, `*.pth`, `*.onnx`, `*.engine`, `*.safetensors` and
`*.tflite` tree-wide, so a clone of the repository cannot run the pipeline until this bundle
is unpacked over it.

## 1. Install

Unzip at the repository root, preserving paths — every path below is relative to it:

```bash
unzip cv_service_assets.zip -d /path/to/cv_service
```

Then check the pipeline can see them:

```bash
python -c "import yaml, pathlib
cfg = yaml.safe_load(open('gsr_pipeline/configs/default.yaml'))
for k in ('detector', 'ball_specialist'):
    p = pathlib.Path(cfg[k]['onnx_path'])
    print(('OK  ' if p.exists() else 'MISSING '), k, p)"
```

`ASSETS_GUIDE.md` (this file) sits at the zip root and is not part of the repository tree —
drop it wherever you keep hand-over notes, or discard it.

## 2. What each file is

### `runs/yolo26s_athlete_ball/` — athlete/ball detector

The front of the pipeline, in both batch (`process_sequence`) and live (`process_stream`) mode.
YOLO26s, 2 classes, **`athlete=0` and `ball=1`** — it emits no roles; `live_roles.py` recovers
player / goalkeeper / referee and the two teams from kit colour downstream.

| file | required | belongs to | used by |
|---|---|---|---|
| `best_736x1280.onnx` | **yes** | `configs/default.yaml` → `detector.onnx_path` | `detect_athlete.AthleteBallDetector` through `gsr_pipeline/runtime/` |
| `best_736x1280.onnx.json` | **yes** | sidecar, must sit beside the ONNX | `runtime/backend.py` — refuses an ONNX whose sha256 does not match |
| `best_1280x1280.onnx` + `.json` | no | — | the square-vs-rectangular A/B in `scripts/path_b/detector/parity_gate.py` only |
| `best.pt` | no | — | the Ultralytics checkpoint the ONNX were exported from; needed only to re-export (`scripts/path_b/detector/export_athlete_detector.py`) or to resume training |
| `args.yaml` | no | — | the training run's hyperparameters, for the record |

736x1280 is 16:9 at stride 32; a 1280x1280 square would pad ~44% wasted compute, which is why
the rectangular export is the default.

The sidecar — not the YAML — carries NMS `iou` 0.7 and `max_det` 300, so the runtime and the
parity gate's reference cannot drift apart. Confidence thresholds **are** in the YAML:
`athlete_conf` 0.25, `ball_conf` 0.15 (deliberately lower; the ball is the weakest class).

### `runs/ball_temporal/c5c/` — temporal ball specialist

Second chance at the ball. It runs **only** on frames where the detector missed it, on a
640x640 window centred on the last sighting, over frames t-2..t. Lifts test ball recall from
59.4% to 76.3% and precision from 85.3% to 90.2% (with the plausibility gate).

| file | required | belongs to | used by |
|---|---|---|---|
| `ball_specialist_c5c.onnx` | **yes** | `configs/default.yaml` → `ball_specialist.onnx_path` | `ball_specialist.BallSpecialist`, fused by `BallFuser` |
| `ball_specialist_c5c.onnx.json` | **yes** | sidecar, beside the ONNX | `runtime/backend.py` checksum refusal |
| `best.pt` | no | — | the torch checkpoint (epoch 30) the ONNX came from; re-export or resume only |
| `args.json` | no | — | training hyperparameters, for the record |

The sidecar's `threshold` is 0.70, the pre-gate setting. `configs/default.yaml` overrides it to
**0.45**, which is correct: the threshold and `ball_specialist.gate` were chosen together on
`select` and **must be changed together**.

## 3. What is *not* in here, and why

Nothing below is proprietary, so none of it is shipped. The pipeline obtains all of it itself.

| missing | how you get it |
|---|---|
| NBJW pitch calibration: `data/pretrained_models/calibration/SV_kp`, `SV_lines` | auto-downloaded from Zenodo on first run by `calibrate.py::_ensure_download` |
| `nbjw_kp_540x960.onnx`, `nbjw_lines_540x960.onnx` (only for the ONNX/TensorRT calibration backend) | `python scripts/path_b/calibration/export_nbjw.py` — they are exports of the two checkpoints above, which is why shipping both would send each network twice |
| `osnet_x1_0_imagenet.pth` | public ImageNet init; only crop-model *training* reads it (`scripts/downstream/crop_model/`) |
| torchreid OSNet market1501 weights | downloaded by torchreid; batch `refiner` only, and it is `enabled: false` by default |
| EasyOCR models | downloaded by EasyOCR on first jersey read |
| `*_fp16.engine` TensorRT engines | **cannot** be shipped — an engine is valid for one GPU + TensorRT version and is refused elsewhere. The pipeline builds the missing ones at startup (`detector.auto_build_engine`, `ball_specialist.auto_build_engine`, `calibration.auto_build_engine`, all default `true`). The first build takes a few minutes; after that it is cached beside the ONNX. |
| datasets (`data/gsr/`, `data/mock_dataset/`, …) | hundreds of GB, and only evaluation needs them: `docs/guides/BALL_TEMPORAL_GUIDE.md` §3 |

`python scripts/package_assets.py --with-calibration` builds a bundle that carries the
calibration assets and the OSNet init too (+1.07 GB), for a host that cannot reach the internet.

## 4. Smoke test

With a sequence downloaded under `data/`:

```bash
python -m gsr_pipeline.run \
    --sequence_dir data/datasets/SoccerNetGS/gamestate-2024/valid/SNGS-021 \
    --output_dir /tmp/sngs021 --max_frames 50
```

Expect the first run on a new GPU host to pause for minutes while the TensorRT engines build.
Without CUDA it falls back to ONNX Runtime on CPU, which works but is slow.

## 5. If you replace a model

Re-export the ONNX **and** its sidecar together — the runtime compares the sidecar's
`onnx_sha256` against the file and refuses a mismatch rather than running a model it cannot
identify. Changing the detector's class set means changing `runtime/backend.py`'s
`EXPECTED_NAMES`, `live_roles.py` and `ball_specialist.py` in the same breath, plus
`_ROLE_EVENT_TYPES` in `data_ingestion`'s `cv_pipeline_source.py`. Log the change with a dated
entry in `docs/path_b/PERF_LOG.md`.

---

# Part II — the 79.77% batch chain (`--with-best-batch` only)

Present only if the bundle was built with `python scripts/package_assets.py --with-best-batch`.
This is **not** `gsr_pipeline`: the 79.77% comes from offline scripts under `scripts/downstream/`
that replay saved detections. `gsr_pipeline.run` cannot produce it, at any configuration.

Reference: `docs/architecture/BEST_PIPELINE.md`, results `docs/results/DOWNSTREAM_CROP_MODEL.md`
step 6.3.

## 6. Read this first — three corrections to the obvious reading

1. **`run_submission.py` does not produce 79.77%.** It is the *codabench submission* path and it
   scores with SoccerNet's `sn-trackeval`, which is stricter and which the chain has not been
   measured on at this configuration (the 76.60% chain scores 69.46% there). Its `infer` step also
   drops the ball entirely (`"ball": None`, "the ball is left out: sn-trackeval ignores it").
   The 79.77% figure is the **repo scorer, with ball**, and it comes from
   `scripts/downstream/tracker/oc_replay.py --split test`.
2. **The project's "test" split is 15 clips held out of the official SoccerNet `valid` split.** The
   scorer reads `data/gsr/valid/<clip>` (`tracker_replay.py:298`), *not* `data/gsr/test/`. Download
   `valid`, not `test`, or scoring fails on every clip.
3. **No GPU and no weights are needed to reproduce the number.** The frozen dumps already contain
   the detections, the crop-model outputs and the NBJW keypoints. The weights are in the bundle
   only for re-running inference on new footage.

## 7. Files

### Weights — only for fresh inference on a GPU

| file | bytes | sha256 (first 16) | loaded by |
|---|---|---|---|
| `runs/student/d3_s1920_c5_fwd_t03/weights/best.pt` | 20,521,470 | `b65a995dd9039f31` | `gshota_live.py --student` / `run_submission.py --student`; YOLO26s, 1088x1920, **5 channels** |
| `runs/teacher/t2m_s1920_ft/weights/best.pt` | 60,439,254 | `783cfbfe5e5f31a0` | T2 ball teacher — produces the candidate dumps, not called at replay time |
| `runs/crop_model/c1_osnet_256/weights/best.pt` | 9,262,837 | `119f215551013d5f` | `train_crop_model.CropModel`, via `--crop`; `ck["model"]` + `ck["size"]` |

The student is **5-channel**: frame t plus motion from t-1 **and t+1**. Both scripts set
`os.environ.setdefault("TEACHER_OFFS", "-1,1")` *before* importing the motion module — if you
drive the model yourself, set that env var first or the channel layout is wrong and scores collapse.
`CropModel(pretrained=False)` at inference, so no OSNet ImageNet download is needed.

### Frozen dumps — what actually reproduces the number

| file | size | produced by |
|---|---|---|
| `data/outputs/downstream/tracker/run_test/dets/<clip>/dets.pkl` | 7.7 MB, 15 clips | `gshota_live.py --save_dets`: student athletes conf >= 0.1, **T2 live ball**, LiveCalibrator H per frame |
| `data/outputs/downstream/tracker/emb/test/<clip>.npz` | 59 MB, 15 clips | `embed_dets.py`: crop-model role probs, digit heads, 128-d team embedding per box |
| `data/outputs/downstream/calibration/nbjw_k5/<clip>.pkl` | 23 MB, 25 clips | `collect_nbjw_cpu.py`: NBJW keypoints + line endpoints with heatmap patches every 5th frame, plus camera motion |
| `.../phase3b/teacher_yolo/candidates/t2m_s1920_ft/{test,select}.json` | 1.9 / 1.3 MB | T2 top-5 ball candidates per frame; the live decode's input |
| `data/outputs/downstream/tracker/oc_replay_test.{md,json}` | small | the recorded numbers, to diff your run against |

### Frozen settings live in code, not in files

Nothing to install, but do not "tidy" these — each was chosen on `select` and frozen:

- `oc_replay.ADOPTED = "byte_pitch_S4.0_m0.9_b3"` — ByteTrack in pitch metres, 4 m squares,
  `match_thresh` 0.9, 3-frame memory.
- `make_codabench.CFG = "fix-clip bad15"`, `SMOOTH = (25, 25)`, `TRACK = 8` — calibration repair +
  whole-clip centre, anchor smoothing ±25 frames, track smoothing ±8.
- `oc_replay.HI` / `tracker_replay.HI` = 0.40 — the athlete threshold, `--student_conf`.
- Jersey vote `apply_jersey(recs, votes, 0.5, 0.0)`, track merge `max_gap=750`, sides `"max_margin"`.

### Nothing outside the repo is needed

The `G:/Sabih/...` absolute paths in the tree are all outside this chain:
`calibration/collect_nbjw_winner_gpu.py` (a diagnostic), `jersey_ocr/reader.py` (`G:/Sabih/ext`, the
OCR labeller the crop model replaced), and `submission/jersey_abstain.py` (`sn-trackeval`). The
79.77% chain references none of them. `run_submission.py score` *does* need an `sn-trackeval`
checkout via `--trackeval`, but that is the submission path, not this one.

## 8. Reproducing 79.77%

Needs `data/gsr/valid/` with the 15 clips, and the dumps above. CPU only.

```bash
python scripts/downstream/tracker/oc_replay.py \
    --split test --trackers byte_pitch_S4.0_m0.9_b3 --procs 10
```

It prints a table; expect `79.77 | 78.58 | 81.23 | 80.00` (GS-HOTA, DetA, AssA, w/o SNGS-050) and
`106 -> 123` swaps, `406 -> 215` breaks, 3.7% wrong boxes after the merge.

> `oc_replay.py` only writes `oc_replay_test.{md,json}` when `byte_wrap` is among `--trackers`, so
> the command above prints without overwriting the shipped reference. Pass `--tag _mine` if you add
> `byte_wrap`.

Expected per clip:

| clip | GS-HOTA | | clip | GS-HOTA |
|---|---|---|---|---|
| SNGS-021 | 80.8 | | SNGS-047 | 93.5 |
| SNGS-022 | 85.7 | | SNGS-050 | 76.6 |
| SNGS-023 | 54.7 | | SNGS-054 | 83.2 |
| SNGS-026 | 88.3 | | SNGS-080 | 70.2 |
| SNGS-030 | 82.7 | | SNGS-086 | 83.1 |
| SNGS-033 | 82.1 | | SNGS-090 | 90.8 |
| SNGS-036 | 84.9 | | **mean** | **79.77** |
| SNGS-040 | 72.9 | | mean w/o 050 | 80.00 |
| SNGS-044 | 67.1 | | | |

### Smoke test (2 clips, a few minutes, CPU)

```bash
python scripts/downstream/tracker/oc_replay.py \
    --split test --trackers byte_pitch_S4.0_m0.9_b3 --sequences SNGS-021 SNGS-080 --procs 2
```

Expected: **`| byte_pitch_S4.0_m0.9_b3 | 75.50 | 77.51 | 73.68 | 75.50 | 8 -> 13 | 52 -> 20 | 2.4% |`**
— the mean of 80.8 and 70.2. Verified on the packaging machine. If this matches, the dumps and the
`valid` labels are installed correctly. A score near 0 on every clip means `data/gsr/valid/` is
missing or holds the wrong split; see correction 2 above.

## 9. Re-running inference from the weights (GPU)

Only needed for new footage — it does not change the 79.77%. Two steps, in order:

```bash
# 1. detections + T2 ball + per-frame calibration -> run_test/dets/<clip>/dets.pkl
python scripts/pipeline_improvement_1/phase3d/gshota_live.py \
    --split test --variants C_student_t2ball --save_dets \
    --student runs/student/d3_s1920_c5_fwd_t03/weights/best.pt \
    --student_conf 0.40 --student_imgsz 1920 --cands t2m_s1920_ft \
    --W 25 --L 2 --thr 0.002 --device cuda:0 --procs 15

# 2. crop-model outputs -> emb/test/<clip>.npz
python scripts/downstream/tracker/embed_dets.py --split test \
    --crop runs/crop_model/c1_osnet_256/weights/best.pt
```

`--cands t2m_s1920_ft` reads the shipped T2 candidate JSON rather than running the teacher; to
regenerate those, use `train_teacher_yolo_motion.py` `dump` with the T2 weights. The NBJW dumps come
from `scripts/downstream/calibration/collect_nbjw_cpu.py`, which needs the NBJW checkpoints
(§3 — Zenodo, or `--with-calibration`).

Timing was not measured per clip on the packaging machine for this chain, so no figure is quoted
here rather than a guessed one. For scale, `BEST_PIPELINE.md` gives 3.45 ms p50 for the student's
network and ~5.75-6.31 ms for T2 per frame on an RTX 3090, before the crop model (~20-25 crops per
frame) and NBJW every 5th frame.

## 10. Caveat on the number itself

`BEST_PIPELINE.md` flags it: the tracker was picked among 7 families that `select` could not
separate (79.84-80.15), and choosing pitch metres over the strict `select` pick (OC-SORT, memory 2,
**77.30%** on test) used the test set. Read 79.77% as somewhat optimistic. The perfect-id ceiling on
the same detections is 84.34%.
