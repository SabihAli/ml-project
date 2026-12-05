"""
jersey_windows.py -- docs/plans/FULL_MATCH_PLAN.md step 5: jersey number labels on the SoccerNet windows.

The adopted "both agree" labeller (docs/results/JERSEY_OCR_LABELLER.md, chosen on GSR select, test 99.1% precision):
  Grad     single-stage ViT-B/8 (jersey_ocr/jnr_eval.py), uncertainty <= UNC (1.0)
  Koshkina legibility >= LEG (0) on the whole box, PARSeq on the pose torso crop (fixed t15-50 crop when pose finds none)
  a crop's read counts when both give the same number; per track, a number with >= VOTES votes and >= 50% of the track's
  reads labels the crops that read it, and the track's other crops with legibility >= COPY_LEG (looser thresholds and the copy
  chosen in jersey_recall.py, 2026-12-05; --relabel recomputes from the saved raw reads)
Crops: every EVERY-th frame (as the GSR evaluation), boxes of tracks labelled player or goalkeeper by label_windows.py, not in a
graphics corner. Writes jersey/<window>.pkl: [(fno, track, ltwh, number)] and the raw reads (jersey/raw/<window>.pkl).

    python scripts/downstream/trainset/jersey_windows.py --split val [--limit 1]
"""
import argparse
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[3]
for p in ("scripts/downstream/trainset", "scripts/downstream/jersey_ocr"):
    sys.path.insert(0, str(ROOT / p))
OUT = ROOT / "data/outputs/downstream/trainset"
IMG = ROOT / "data/pseudo_gsr/test"
EVERY = 5
UNC, LEG, SHARE, VOTES = 1.0, 0.0, 0.5, 1
COPY_LEG = 0.5


class Readers:
    def __init__(self):
        import jnr_eval as je
        import reader as R
        self.R, self.je = R, je
        self.grad = je.load_model()
        self.leg, self.nr, self.pose = R.Legibility(), R.NumberReader(), R.Pose()

    def frame(self, im, boxes):
        """ltrb boxes of one frame -> [(grad number, uncertainty, legibility, koshkina text)] or None per box."""
        R = self.R
        out = [None] * len(boxes)
        gx = [self.je.prep(im, (l, t, r - l, b - t)) for l, t, r, b in boxes]
        full = [R.full(im, b) for b in boxes]
        ok = [i for i in range(len(boxes)) if gx[i] is not None and full[i] is not None]
        if not ok:
            return out
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o = self.grad(torch.stack([gx[i] for i in ok]).cuda())
        num = o.number_probs.float().argmax(1).tolist()
        unc = o.uncertainty.float().reshape(-1).tolist()
        leg = self.leg([full[i] for i in ok])
        tc = self.pose.torso(im, [boxes[i] for i in ok])
        tc = [c if c is not None else R.torso(im, boxes[i], 0.15, 0.50, 0.18) for c, i in zip(tc, ok)]
        good = [k for k, c in enumerate(tc) if c is not None]
        txt = dict(zip(good, (t for t, _ in self.nr.read([tc[k] for k in good])))) if good else {}
        for k, i in enumerate(ok):
            out[i] = (str(num[k]), unc[k], float(leg[k]), txt.get(k) or None)
        return out


def label(raw):
    """raw reads of one window -> [(fno, track, ltwh, number)]: both readers agree, track majority; then the track's number
    also labels its other crops with legibility >= COPY_LEG (jersey_recall.py: GSR test 96.9% precision, +61% crops)."""
    T = defaultdict(list)
    for r in raw:
        if r["unc"] <= UNC and r["leg"] >= LEG and r["num"] == r["kos"]:
            T[r["track"]].append(r)
    tn = {}
    for t, v in T.items():
        n, k = Counter(r["num"] for r in v).most_common(1)[0]
        if k >= VOTES and k / len(v) >= SHARE:
            tn[t] = n
    return [(r["fno"], r["track"], r["ltwh"], tn[r["track"]]) for r in raw
            if r["track"] in tn and (r["num"] == tn[r["track"]] and r in T[r["track"]] or r["leg"] >= COPY_LEG)]


def window(s, rd):
    import label_windows as lw
    dst = OUT / "jersey" / f"{s}.pkl"
    if dst.exists():
        return None
    tr = pickle.loads((OUT / "tracks_v2" / f"{s}.pkl").read_bytes())["tracks"]
    lab = pickle.loads((OUT / "labels" / f"{s}.pkl").read_bytes())
    by = defaultdict(list)
    for t, (ro, _) in lab.items():
        if ro not in ("player", "goalkeeper"):
            continue
        for f, b in zip(tr[t]["fno"], tr[t]["ltwh"]):
            if f % EVERY == 0 and not lw.corner(b):
                by[f].append((t, b))
    raw = []
    for f, items in sorted(by.items()):
        im = cv2.imread(str(IMG / s / "img1" / f"{f:06d}.jpg"))
        res = rd.frame(im, [(x, y, x + w, y + h) for _, (x, y, w, h) in items])
        for (t, b), r in zip(items, res):
            if r is not None:
                raw.append(dict(fno=f, track=t, ltwh=b, num=r[0], unc=r[1], leg=r[2], kos=r[3]))
    labels = label(raw)
    (OUT / "jersey" / "raw").mkdir(parents=True, exist_ok=True)
    (OUT / "jersey" / "raw" / f"{s}.pkl").write_bytes(pickle.dumps(raw))
    dst.write_bytes(pickle.dumps(labels))
    return len(raw), len(labels), len({t for _, t, _, _ in labels})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "train", "all"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--relabel", action="store_true", help="recompute labels from the saved raw reads only")
    a = ap.parse_args()
    sp = json.loads((ROOT / "data/pseudo_gsr/split.json").read_text())
    ws = sp["val"]["windows"] + sp["train"]["windows"] if a.split == "all" else sp[a.split]["windows"]
    ws = [s for s in ws if (OUT / "labels" / f"{s}.pkl").exists()]
    ws = ws[:a.limit] if a.limit else ws
    if a.relabel:
        n = c = 0
        for s in ws:
            f = OUT / "jersey" / "raw" / f"{s}.pkl"
            if f.exists():
                raw = pickle.loads(f.read_bytes())
                lab = label(raw)
                (OUT / "jersey" / f"{s}.pkl").write_bytes(pickle.dumps(lab))
                n, c = n + len(raw), c + len(lab)
        print(f"relabelled: {c} of {n} crops ({c / max(1, n):.1%})")
        return
    rd = Readers()
    for s in ws:
        t0 = time.time()
        r = window(s, rd)
        if r:
            print(f"{s}: {r[0]} crops read, {r[1]} labelled ({r[1] / max(1, r[0]):.1%}), {r[2]} tracks, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
