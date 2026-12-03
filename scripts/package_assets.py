"""Bundle the gitignored assets the pipeline needs to run end to end.

The model weights are proprietary: `.gitignore` keeps every `*.pt` / `*.pth` / `*.onnx` /
`*.engine` out of the repository, so a fresh clone cannot run the pipeline on its own. This
script collects exactly the gitignored files `gsr_pipeline/configs/default.yaml` loads into one
zip, which is handed over out of band and unpacked at the repo root.

Not included, deliberately:
  * `*_fp16.engine` TensorRT engines -- built for one GPU + TRT version and refused on any other
    host. The pipeline rebuilds them at startup (`detector.auto_build_engine` and friends).
  * datasets under `data/gsr/`, `data/mock_dataset/` etc. -- hundreds of GB, and only evaluation
    needs them (`docs/guides/BALL_TEMPORAL_GUIDE.md` section 3 downloads them).

Usage:
    python scripts/package_assets.py [--output cv_service_assets.zip] [--include-engines]
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# (path relative to the repo root, required?)
ASSETS: list[tuple[str, bool]] = [
    # Athlete/ball detector -- configs/default.yaml detector.onnx_path
    ("runs/yolo26s_athlete_ball/best_736x1280.onnx", True),
    ("runs/yolo26s_athlete_ball/best_736x1280.onnx.json", True),
    ("runs/yolo26s_athlete_ball/best_1280x1280.onnx", False),
    ("runs/yolo26s_athlete_ball/best_1280x1280.onnx.json", False),
    ("runs/yolo26s_athlete_ball/best.pt", False),
    # Temporal ball specialist c5c -- ball_specialist.onnx_path
    ("runs/ball_temporal/c5c/ball_specialist_c5c.onnx", True),
    ("runs/ball_temporal/c5c/ball_specialist_c5c.onnx.json", True),
    ("runs/ball_temporal/c5c/best.pt", False),
    # Pitch calibration -- calibration.checkpoint_kp / checkpoint_l / onnx_kp / onnx_l
    ("data/pretrained_models/calibration/SV_kp", True),
    ("data/pretrained_models/calibration/SV_lines", True),
    ("data/pretrained_models/calibration/nbjw_kp_540x960.onnx", False),
    ("data/pretrained_models/calibration/nbjw_lines_540x960.onnx", False),
    # OSNet ImageNet init -- crop-model training (scripts/downstream/crop_model/)
    ("data/pretrained_models/osnet/osnet_x1_0_imagenet.pth", False),
]

ENGINES = [
    "runs/yolo26s_athlete_ball/best_736x1280_fp16.engine",
    "runs/ball_temporal/c5c/ball_specialist_c5c_fp16.engine",
    "data/pretrained_models/calibration/nbjw_kp_540x960_fp16.engine",
    "data/pretrained_models/calibration/nbjw_lines_540x960_fp16.engine",
]

README = """cv_service pipeline assets
==========================

Proprietary model weights and calibration checkpoints. Do not redistribute; do not commit them
to the repository (.gitignore already refuses them).

Unpack at the cv_service repo root, preserving paths:

    unzip cv_service_assets.zip -d /path/to/cv_service

TensorRT engines are not included -- they are built for one GPU and TRT version. The pipeline
builds the missing ones at startup (detector.auto_build_engine / ball_specialist /
calibration, all default true); the first build takes a few minutes.

Datasets are not included: see docs/guides/BALL_TEMPORAL_GUIDE.md section 3.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", default="cv_service_assets.zip", help="zip path, relative to the repo root")
    ap.add_argument("--include-engines", action="store_true",
                    help="also pack the local TensorRT engines (only useful on an identical GPU/TRT host)")
    args = ap.parse_args()

    wanted = list(ASSETS)
    if args.include_engines:
        wanted += [(p, False) for p in ENGINES]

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
        zf.writestr("ASSETS_README.txt", README)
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
