"""
embed_dets.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 5: crop model c1 on every raw student detection saved by
gshota_live.py --save_dets (conf >= 0.1), so tracker replays can use appearance and so every tracker's records get
the same crop outputs. Crops cut as e2e_crop_model.py embed (5% margin, checkpoint size).

Output per sequence: data/outputs/downstream/tracker/emb/<split>/<seq>.npz with arrays aligned to the flattened
detections (frame order, then detection order): ok (crop made), role, d1, d2 (softmax), emb (fp16).

    python scripts/downstream/tracker/embed_dets.py --weights runs/crop_model/c1_osnet_256/weights/best.pt
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "crop_model"))
TR = ROOT / "data" / "outputs" / "downstream" / "tracker"


def main() -> None:
    import torch
    import train_crop_model as tcm
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    model = tcm.CropModel(pretrained=False).to(dev).eval()
    ck = torch.load(a.weights, map_location=dev)
    model.load_state_dict(ck["model"])
    Hs, Ws = ck.get("size", (tcm.H, tcm.W))
    for split in ("select", "test"):
        dd = TR / f"run_{split}" / "dets"
        for sd in (sorted(dd.iterdir()) if dd.exists() else []):
            if not (sd / "dets.pkl").exists():
                continue
            dst = TR / "emb" / split / f"{sd.name}.npz"
            if dst.exists():
                continue
            d = pickle.loads((sd / "dets.pkl").read_bytes())
            labels = json.loads((ROOT / "data" / "gsr" / "valid" / sd.name / "Labels-GameState.json").read_text())
            files = {int(im["image_id"]): im["file_name"] for im in labels["images"]}
            n = sum(len(f["conf"]) for f in d["frames"])
            ok = np.zeros(n, bool)
            role, d1, d2 = np.zeros((n, 4), np.float32), np.zeros((n, 11), np.float32), np.zeros((n, 11), np.float32)
            emb = np.zeros((n, 128), np.float16)
            xs, at = [], []

            def flush():
                if not xs:
                    return
                x = torch.from_numpy(np.stack(xs)).to(dev)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    o = model(x)
                k = np.array(at)
                role[k] = o["role"].float().softmax(1).cpu().numpy()
                d1[k] = o["d1"].float().softmax(1).cpu().numpy()
                d2[k] = o["d2"].float().softmax(1).cpu().numpy()
                emb[k] = o["emb"].float().cpu().numpy()
                ok[k] = True
                xs.clear()
                at.clear()

            j = 0
            for f in d["frames"]:
                img = cv2.imread(str(ROOT / "data" / "gsr" / "valid" / sd.name / "img1" / files[int(f["image_id"])]))
                Hh, Ww = img.shape[:2]
                for l, t, r, b in f["ltrb"]:
                    w, h = r - l, b - t
                    x0, y0 = int(max(0, l - 0.05 * w)), int(max(0, t - 0.05 * h))
                    x1, y1 = int(min(Ww, r + 0.05 * w)), int(min(Hh, b + 0.05 * h))
                    if x1 - x0 >= 4 and y1 - y0 >= 8:
                        c = img[y0:y1, x0:x1, ::-1].astype(np.float32) / 255.0
                        c = cv2.resize(c, (Ws, Hs), interpolation=cv2.INTER_LINEAR)
                        xs.append(((c - tcm.MEAN) / tcm.STD).transpose(2, 0, 1).astype(np.float32))
                        at.append(j)
                        if len(xs) >= 256:
                            flush()
                    j += 1
            flush()
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, ok=ok, role=role, d1=d1, d2=d2, emb=emb)
            print(f"  {split} {sd.name}: {n} detections", flush=True)


if __name__ == "__main__":
    main()
