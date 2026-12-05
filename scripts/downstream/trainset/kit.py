"""
kit.py -- a kit colour feature that survives sun and shade, checked on GSR (docs/plans/FULL_MATCH_PLAN.md step 5).

hist_norm: as role_autolabel/autolabel.py hist (8 x 4 x 4 HSV of the upper body's non-grass pixels), but each pixel's
brightness and saturation are divided by those of the grass in the same box first, so a kit in shadow (on shaded grass) and in
sun land in the same bins. On SoccerNet half-shaded pitches the raw histogram split teams by light (label_check frames).

    python scripts/downstream/trainset/kit.py      # GSR select / test: autolabel round 2 with hist vs hist_norm
"""
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
GRASS_V, GRASS_S = 110.0, 120.0          # where the grass is moved to


def _grass(hsv):
    return (hsv[:, 0] >= 30) & (hsv[:, 0] <= 90) & (hsv[:, 1] > 40) & (hsv[:, 2] > 30)


def hist_norm(frame, ltrb):
    l, t, r, b = ltrb
    w, h = r - l, b - t
    X0, X1, Y0, Y1 = int(max(0, l)), int(min(frame.shape[1], r)), int(max(0, t)), int(min(frame.shape[0], b))
    x0, x1 = int(max(0, l + .2 * w)), int(min(frame.shape[1], r - .2 * w))
    y0, y1 = int(max(0, t + .15 * h)), int(min(frame.shape[0], t + .5 * h))
    if x1 - x0 < 3 or y1 - y0 < 3 or X1 - X0 < 3 or Y1 - Y0 < 3:
        return None
    box = cv2.cvtColor(frame[Y0:Y1, X0:X1], cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    g = box[_grass(box)]
    sv = np.array([GRASS_S / max(20.0, np.median(g[:, 1])), GRASS_V / max(20.0, np.median(g[:, 2]))]) if len(g) >= 20 else np.ones(2)
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    grass = _grass(hsv)
    px = hsv[~grass] if (~grass).sum() >= 0.25 * len(hsv) else hsv
    px = px.copy()
    px[:, 1:] = np.clip(px[:, 1:] * sv, 0, 255)
    H, _ = np.histogramdd(px, bins=(8, 4, 4), range=((0, 180), (0, 256), (0, 256)))
    v = np.sqrt(H.ravel() / max(1, H.sum()))
    return v / (np.linalg.norm(v) + 1e-9)


def gsr_tracks(j):
    """autolabel's cached GSR tracks with hist replaced by hist_norm (cached)."""
    split, s = j
    dst = ROOT / "data/outputs/downstream/trainset/gsr_kit" / f"{s}.pkl"
    if dst.exists():
        return pickle.loads(dst.read_bytes())
    _, _, tracks = pickle.loads((ROOT / "data/outputs/downstream/role_autolabel/cache" / f"{s}.pkl").read_bytes())
    files = sorted((ROOT / "data/gsr/valid" / s / "img1").glob("*.jpg"))
    by = {}
    for t, v in tracks.items():
        for p, b in zip(v["pos"], v["ltwh"]):
            by.setdefault(p, []).append((t, b))
    acc = {}
    for p, items in by.items():
        im = cv2.imread(str(files[p]))
        for t, (x, y, w, h) in items:
            f = hist_norm(im, (x, y, x + w, y + h))
            if f is not None:
                acc.setdefault(t, []).append(f)
    out = {}
    for t, v in tracks.items():
        if t in acc:
            m = np.mean(acc[t], 0)
            out[t] = dict(v, hist=m / (np.linalg.norm(m) + 1e-9))
    res = (split, s, out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(pickle.dumps(res))
    return res


def main():
    for p in ("scripts/downstream/calibration", "scripts/downstream/tracker", "scripts/downstream/role_autolabel"):
        sys.path.insert(0, str(ROOT / p))
    import autolabel as al
    import calib_replay as cr
    import gkref
    js = [("select", s) for s in cr.SELECT] + [("test", s) for s in cr.TEST]
    old = [al.prepare(j) for j in js]
    with Pool(6) as pool:
        new = pool.map(gsr_tracks, js)
    print("| feature | split | F1 | player P / R | team split | labelled |\n|---|---|---|---|---|---|")
    for name, data in (("hist", old), ("hist_norm", new)):
        for sp in ("select", "test"):
            for kt in ((0.6,) if name == "hist" else (0.5, 0.6, 0.7)):
                m = al.score([d for d in data if d[0] == sp], lambda tr: al.label(tr, **dict(gkref.BASE, kit_thr=kt)))
                print(f"| {name} thr {kt} | {sp} | {m['F1']:.1%} | {m['P']['player']:.1%} / {m['R']['player']:.1%} | "
                      f"{m['team']:.1%} | {m['cover']:.1%} |")


if __name__ == "__main__":
    main()
