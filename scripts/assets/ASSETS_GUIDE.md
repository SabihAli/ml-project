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
