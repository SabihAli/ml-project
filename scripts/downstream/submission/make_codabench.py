"""
make_codabench.py -- SoccerNet GSR codabench submission (SoccerNetGS-test.zip layout: tracklab/SNGS-XXX.json) from the
best batch pipeline's predictions, and the official scorer (sn-trackeval) on any split we have labels for. CPU only.

Best batch pipeline: byte_hi_b30_m0.9 / batch_merge predictions, calib_replay.py's frozen calibration
(camera fit, offset (1.5, 3.5), anchors averaged +-25 frames) and track smoothing +-8 frames.

    # our 15 held-out clips, as valid-split files, before and after the calibration work, scored by sn-trackeval
    python scripts/downstream/submission/make_codabench.py --split test --out data/outputs/downstream/submission/valid15
    python scripts/downstream/submission/make_codabench.py --split test --out ... --score --trackeval <sn-trackeval dir>

The 49 GSR test clips need detector, ball, crop-model and NBJW outputs first (GPU); they were also in the training data of
the student detector, T2 and crop model c1, so a submission from those weights is not a valid benchmark result.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/downstream/calibration"))
import calib_replay as cr  # noqa: E402

CFG = "fix-clip bad15"      # was "cam off(1.5, 3.5) wl1.0 fs12.0 sig0.5" until 2026-11-24 (75.05 repo scorer)
SMOOTH, TRACK = (25, 25), 8
ROLES = ("player", "goalkeeper", "referee", "other")


def homographies(s):
    rows = pickle.loads((cr.DUMPS / f"{s}.pkl").read_bytes())
    Ms = [r["M"] if r["inl"] >= .5 else None for r in rows]
    anchors = cr.build(rows, {CFG: cr.CFGS[CFG]})[0][CFG]
    return dict(zip([r["fno"] for r in rows], cr.smooth(anchors, Ms, *SMOOTH))), \
        {r["fno"]: r["H5"] for r in rows}


def to_json(p, H, seq, split_digit):
    """Frame dict {fno: detections with middle position 'p'} -> submission dict. Athletes only (the ball is not scored)."""
    out, dup, drop, vid = [], 0, 0, seq.split("-")[1]
    for k in sorted(p):
        seen = set()
        for d in p[k]:
            if d["r"] not in ROLES:
                continue
            if not (math.isfinite(d["p"][0]) and math.isfinite(d["p"][1])) or H.get(k) is None:
                drop += 1
                continue
            if d["t"] in seen:
                dup += 1
                continue
            seen.add(d["t"])
            x, y, w, h = (float(v) for v in d["b"])
            l, m, r = cr.ap(H[k], np.array([[x, y + h], [x + w / 2, y + h], [x + w, y + h]]))
            sh = np.array(d["p"]) - m                                # keep the corners around the smoothed middle
            l, r = l + sh, r + sh
            pg = d["r"] in cr.PG
            out.append({
                "bbox_pitch": {"x_bottom_left": float(l[0]), "y_bottom_left": float(l[1]),
                               "x_bottom_right": float(r[0]), "y_bottom_right": float(r[1]),
                               "x_bottom_middle": float(d["p"][0]), "y_bottom_middle": float(d["p"][1])},
                "bbox_image": {"x": x, "y": y, "w": w, "h": h}, "category_id": 1.0,
                "image_id": f"{split_digit}{vid}{k:06d}", "video_id": vid, "track_id": int(d["t"]),
                "supercategory": "object",
                "attributes": {"role": d["r"], "jersey": d["j"] if pg else None,
                               "team": (d["m"] or "nan") if pg else "nan"},
                "id": str(len(out))})
    return {"predictions": out}, dup, drop


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["select", "test"], default="test", help="our split, all from GSR valid")
    ap.add_argument("--col", default="batch_merge")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--trackeval", type=Path)
    a = ap.parse_args()
    seqs = cr.TEST if a.split == "test" else cr.SELECT
    root = a.out / "SoccerNetGS-valid"
    for s in seqs:
        H, H5 = homographies(s)
        p = cr.load_preds(a.split, a.col, s)
        for name, hs, w in (("before", H5, 0), ("after", H, TRACK)):
            q = cr.project(p, hs)
            q = cr.track_smooth(q, w) if w else q
            d, dup, drop = to_json(q, hs, s, 2)
            dst = root / name / f"{s}.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(d))
            print(s, name, len(d["predictions"]), "records, duplicate ids", dup, ", no position", drop, flush=True)
    with zipfile.ZipFile(a.out / "after_valid15.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for s in seqs:
            z.write(root / "after" / f"{s}.json", f"tracklab/{s}.json")
    if a.score:
        subprocess.run([sys.executable, str(a.trackeval / "scripts/run_soccernet_gs.py"), "--GT_FOLDER",
                        str(ROOT / "data/gsr"), "--TRACKERS_FOLDER", str(a.out.resolve()), "--TRACKER_SUB_FOLDER", "",
                        "--SPLIT_TO_EVAL", "valid", "--METRICS", "HOTA", "--PLOT_CURVES", "False",
                        "--LOG_ON_ERROR", str((a.out / "error_log.txt").resolve()), "--SEQ_INFO", *seqs], check=True)


if __name__ == "__main__":
    main()
