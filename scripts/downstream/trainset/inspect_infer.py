"""
inspect_infer.py -- eyeball check of the step-5 inference on SoccerNet windows (data/outputs/downstream/trainset/infer).

For a few random frames per window: athlete boxes (green; red if the crop model calls them non-player) and the pitch
lines drawn back onto the image through the inverse of that frame's H (image -> pitch metres). Lines that sit on the
painted ones mean the calibration is right. Also a per-window summary: share of frames with an H, boxes per frame.

    python scripts/downstream/trainset/inspect_infer.py --windows 12 --per 2
"""
import argparse
import pickle
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
INF = ROOT / "data/outputs/downstream/trainset/infer"
OUT = ROOT / "data/outputs/downstream/trainset/inspect"
X, Y = 52.5, 34.0


def pitch_lines():
    L = [[(-X, -Y), (X, -Y)], [(X, -Y), (X, Y)], [(X, Y), (-X, Y)], [(-X, Y), (-X, -Y)], [(0, -Y), (0, Y)]]
    for s in (-1, 1):
        for d, h in ((16.5, 20.16), (5.5, 9.16)):
            L += [[(s * X, -h), (s * (X - d), -h)], [(s * (X - d), -h), (s * (X - d), h)], [(s * (X - d), h), (s * X, h)]]
    t = np.linspace(0, 2 * np.pi, 48)
    c = list(zip(9.15 * np.cos(t), 9.15 * np.sin(t)))
    L += [[c[i], c[i + 1]] for i in range(len(c) - 1)]
    return [np.array(seg, float) for seg in L]


def draw(im, fr, role):
    H = fr.get("H")
    if H is not None:
        Hi = np.linalg.inv(np.asarray(H, float))
        for seg in pitch_lines():
            pts = np.linspace(seg[0], seg[1], 20)
            p = np.c_[pts, np.ones(len(pts))] @ Hi.T
            ok = p[:, 2] > 1e-6
            q = p[ok, :2] / p[ok, 2:]
            q = q[(np.abs(q) < 5000).all(1)]
            if len(q) > 1:
                cv2.polylines(im, [q.astype(np.int32)], False, (255, 255, 0), 2)
    for b, r in zip(fr["ltrb"], role):
        c = (0, 220, 0) if r == 0 else (0, 0, 255)
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), c, 2)
    cv2.putText(im, "H ok" if H is not None else "NO H", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 3)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", type=int, default=12)
    ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(INF.glob("*.pkl"))
    rng = random.Random(a.seed)
    for f in rng.sample(files, min(a.windows, len(files))):
        d = pickle.loads(f.read_bytes())
        fr = d["frames"]
        role = d["E"]["role"].argmax(1)
        off = np.cumsum([0] + [len(x["ltrb"]) for x in fr])
        hok = np.mean([x.get("H") is not None for x in fr])
        print(f"{f.stem}: {len(fr)} frames, H on {hok:.0%}, {off[-1] / len(fr):.1f} boxes / frame")
        for i in rng.sample(range(len(fr)), a.per):
            im = cv2.imread(str(ROOT / "data/pseudo_gsr/test" / f.stem / "img1" / f"{fr[i]['fno']:06d}.jpg"))
            if im is None:
                continue
            im = draw(im, fr[i], role[off[i]:off[i + 1]])
            cv2.imwrite(str(OUT / f"{f.stem}_{fr[i]['fno']:06d}.jpg"), cv2.resize(im, (960, 540)))


if __name__ == "__main__":
    main()
