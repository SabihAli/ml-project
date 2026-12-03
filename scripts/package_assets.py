"""Bundle the gitignored assets the pipeline needs to run end to end.

The model weights are proprietary: `.gitignore` keeps every `*.pt` / `*.pth` / `*.onnx` /
`*.engine` out of the repository, so a fresh clone cannot run the pipeline on its own. This
script collects exactly the gitignored files `gsr_pipeline/configs/default.yaml` loads into one
zip, which is handed over out of band and unpacked at the repo root. `scripts/assets/ASSETS_GUIDE.md`
goes in at the zip root, explaining where each file belongs and what reads it.

Not included, deliberately:
  * the NBJW pitch-calibration assets (~1.06 GB, which is where this bundle's weight used to go).
    `SV_kp` and `SV_lines` are third-party checkpoints that `calibrate.py::_ensure_download`
    pulls from Zenodo on first run, and `nbjw_*_540x960.onnx` are exports of those same two
    networks -- packing both ships the same model twice. Regenerate the ONNX with
    `python scripts/path_b/calibration/export_nbjw.py`. `--with-calibration` packs them anyway,
    for an air-gapped host.
  * `osnet_x1_0_imagenet.pth` -- public ImageNet init, only crop-model *training* needs it.
    `--with-calibration` includes it too.
  * `*_fp16.engine` TensorRT engines -- built for one GPU + TRT version and refused on any other
    host. The pipeline rebuilds them at startup (`detector.auto_build_engine` and friends).
  * datasets under `data/gsr/`, `data/mock_dataset/` etc. -- hundreds of GB, and only evaluation
    needs them (`docs/guides/BALL_TEMPORAL_GUIDE.md` section 3 downloads them).

`--with-best-batch` adds what the 79.77% batch chain needs (`docs/architecture/BEST_PIPELINE.md`):
the 1920 student, the T2 ball teacher, crop model c1, and the frozen dumps that let the chain be
replayed and rescored on CPU without a GPU.

Usage:
    python scripts/package_assets.py [--output cv_service_assets.zip]
                                     [--with-best-batch] [--with-calibration] [--include-engines]
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# The proprietary weights: trained here, unavailable anywhere else. (path, required?)
ASSETS: list[tuple[str, bool]] = [
    # Athlete/ball detector -- configs/default.yaml detector.onnx_path
    ("runs/yolo26s_athlete_ball/best_736x1280.onnx", True),
    ("runs/yolo26s_athlete_ball/best_736x1280.onnx.json", True),
    ("runs/yolo26s_athlete_ball/best_1280x1280.onnx", False),
    ("runs/yolo26s_athlete_ball/best_1280x1280.onnx.json", False),
    ("runs/yolo26s_athlete_ball/best.pt", False),
    ("runs/yolo26s_athlete_ball/args.yaml", False),
    # Temporal ball specialist c5c -- ball_specialist.onnx_path
    ("runs/ball_temporal/c5c/ball_specialist_c5c.onnx", True),
    ("runs/ball_temporal/c5c/ball_specialist_c5c.onnx.json", True),
    ("runs/ball_temporal/c5c/best.pt", False),
    ("runs/ball_temporal/c5c/args.json", False),
]

# Public, fetched or regenerated on demand -- only --with-calibration packs these. SV_kp and
# SV_lines auto-download from Zenodo; the nbjw ONNX are exports of those two checkpoints.
CALIBRATION: list[str] = [
    "data/pretrained_models/calibration/SV_kp",
    "data/pretrained_models/calibration/SV_lines",
    "data/pretrained_models/calibration/nbjw_kp_540x960.onnx",
    "data/pretrained_models/calibration/nbjw_lines_540x960.onnx",
    "data/pretrained_models/osnet/osnet_x1_0_imagenet.pth",
]

# --with-best-batch: the 79.77% test GS-HOTA batch chain (docs/architecture/BEST_PIPELINE.md).
# Weights, for re-running inference on a GPU. `scripts/downstream/tracker/oc_replay.py` reads
# TEACHER_OFFS="-1,1", so the student is the forward-looking 5-channel one.
BEST_BATCH_WEIGHTS: list[str] = [
    "runs/student/d3_s1920_c5_fwd_t03/weights/best.pt",      # --student, athletes at 1920
    "runs/crop_model/c1_osnet_256/weights/best.pt",          # --crop, roles / jersey digits / team embedding
    "runs/teacher/t2m_s1920_ft/weights/best.pt",             # T2 ball teacher, for the candidate dumps
]

# Frozen intermediates. With these, oc_replay.py reproduces 79.77% on CPU with no weights and no
# GPU -- the detections, crop-model outputs and NBJW dumps are already in them. Glob patterns.
BEST_BATCH_DUMPS: list[str] = [
    "data/outputs/downstream/tracker/run_test/dets/*/dets.pkl",   # gshota_live.py --save_dets, variant C
    "data/outputs/downstream/tracker/emb/test/*.npz",             # embed_dets.py crop-model outputs
    "data/outputs/downstream/calibration/nbjw_k5/*.pkl",          # collect_nbjw_cpu.py, every 5th frame
    "data/outputs/pipeline_improvement_1/phase3b/teacher_yolo/candidates/t2m_s1920_ft/*.json",
    "data/outputs/downstream/tracker/oc_replay_test.md",          # the recorded numbers, to diff against
    "data/outputs/downstream/tracker/oc_replay_test.json",
]

ENGINES = [
    "runs/yolo26s_athlete_ball/best_736x1280_fp16.engine",
    "runs/ball_temporal/c5c/ball_specialist_c5c_fp16.engine",
    "data/pretrained_models/calibration/nbjw_kp_540x960_fp16.engine",
    "data/pretrained_models/calibration/nbjw_lines_540x960_fp16.engine",
]

GUIDE_SRC = "scripts/assets/ASSETS_GUIDE.md"   # packed at the zip root as ASSETS_GUIDE.md


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default="cv_service_assets.zip", help="zip path, relative to the repo root")
    ap.add_argument("--with-best-batch", action="store_true",
                    help="also pack the 79.77%% batch chain: the 1920 student, T2 ball teacher and crop "
                         "model c1, plus the frozen dumps that replay it on CPU (+~180 MB)")
    ap.add_argument("--with-calibration", action="store_true",
                    help="also pack the NBJW calibration checkpoints/ONNX and the OSNet init "
                         "(+1.06 GB): only needed on a host that cannot reach Zenodo")
    ap.add_argument("--include-engines", action="store_true",
                    help="also pack the local TensorRT engines (only useful on an identical GPU/TRT host)")
    args = ap.parse_args()

    wanted = list(ASSETS)
    if args.with_best_batch:
        wanted += [(p, True) for p in BEST_BATCH_WEIGHTS]
        for pattern in BEST_BATCH_DUMPS:
            hits = sorted(q.relative_to(REPO_ROOT).as_posix() for q in REPO_ROOT.glob(pattern))
            if not hits:
                print(f"MISSING (required): {pattern} matched nothing")
                return 1
            wanted += [(h, True) for h in hits]
    if args.with_calibration:
        wanted += [(p, False) for p in CALIBRATION]
    if args.include_engines:
        wanted += [(p, False) for p in ENGINES]

    guide = REPO_ROOT / GUIDE_SRC
    if not guide.is_file():
        print(f"MISSING (required): {GUIDE_SRC}")
        return 1

    out = (REPO_ROOT / args.output).resolve()
    missing_required: list[str] = []
    packed: list[tuple[str, int]] = []
    skipped: list[str] = []

    for rel, required in wanted:
        src = REPO_ROOT / rel
        if not src.exists():
            (missing_required if required else skipped).append(rel)
            continue
        packed.append((rel, src.stat().st_size))

    if missing_required:
        for rel in missing_required:
            print(f"MISSING (required): {rel}")
        print("\nRefusing to build an incomplete bundle.")
        return 1

    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
        zf.write(REPO_ROOT / GUIDE_SRC, "ASSETS_GUIDE.md")
        for rel, size in packed:
            print(f"  + {rel}  ({size / 1e6:.1f} MB)")
            zf.write(REPO_ROOT / rel, rel)

    for rel in skipped:
        print(f"  - {rel} (absent, optional)")

    raw = sum(size for _, size in packed)
    print(f"\n{out}")
    print(f"{len(packed)} files, {raw / 1e6:.1f} MB raw -> {out.stat().st_size / 1e6:.1f} MB zipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
