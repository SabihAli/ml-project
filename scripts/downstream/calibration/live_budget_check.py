"""
live_budget_check.py -- CALIBRATION_IMPROVEMENT_PLAN.md step 10, CPU half (no GPU).

Two questions about the frozen live setting (camera fit + smoothing over the past 25 frames):
  score  live-feed GS-HOTA when the newest anchor usable for frame t is frame t - L (L = 0 is calib_replay's setting).
         With output delayed 2 frames, a calibration that takes D frames gives L = D - 2.
  time   per-frame cost of smoothing done incrementally (carry each kept anchor by one motion step, average, refit),
         per-anchor fit cost, and camera-centre re-estimation cost, on one thread of an otherwise idle process.

    python scripts/downstream/calibration/live_budget_check.py score select
    python scripts/downstream/calibration/live_budget_check.py score test
    python scripts/downstream/calibration/live_budget_check.py time
"""

from __future__ import annotations

import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

import calib_replay as cr

NAME = "cam off(1.5, 3.5) wl1.0 fs12.0 sig0.5"
CFG = cr.CFGS[NAME]
LAGS = (0, 1, 2, 3, 5)
BACK, REJECT = 25, 1.5


class LiveSmoother:
    """Anchors kept as image -> pitch homographies of the CURRENT frame; one 3x3 product per anchor per frame."""

    def __init__(self, lag):
        self.lag, self.pending, self.kept, self.last = lag, [], [], None

    def step(self, t, M, anchor):
        if M is None:                                           # cut or lost motion: old anchors no longer apply
            self.kept, self.pending = [], []
        else:
            Mi = np.linalg.inv(M)
            self.kept = [(u, H @ Mi) for u, H in self.kept if t - u <= BACK]
            self.pending = [(u, H @ Mi) for u, H in self.pending]
            if self.last is not None:
                self.last = self.last @ Mi
        if anchor is not None:
            self.pending.append((t, anchor))
        self.kept += [p for p in self.pending if t - p[0] >= self.lag]
        self.pending = [p for p in self.pending if t - p[0] < self.lag]
        out = None
        if len(self.kept) == 1:
            out = self.kept[0][1]
        elif self.kept:
            P = np.stack([cr.ap(H, cr.GRID) for _, H in self.kept])
            md = np.median(P, 0)
            d = np.median(np.linalg.norm(P - md, axis=2), 1)
            if (d <= REJECT).any():
                P = P[d <= REJECT]
            ok = np.abs(md).max(1) < 100
            out = cr.cv2.findHomography(cr.GRID[ok], P.mean(0)[ok])[0] if ok.sum() >= 6 else None
        if out is not None:
            self.last = out
        return self.last


def load(s):
    rows = pickle.loads((cr.DUMPS / f"{s}.pkl").read_bytes())
    return rows, [r["M"] if r["inl"] >= .5 else None for r in rows]


def score(a):
    s, split = a
    rows, Ms = load(s)
    anchors = cr.build(rows, {NAME: CFG})[0][NAME]
    g, p, out = cr.load_gt(s), cr.load_preds(split, "online_emitted", s), {}
    fno = [r["fno"] for r in rows]
    Hs = {"today": [r["H5"] for r in rows]}
    for L in LAGS:
        sm = LiveSmoother(L)
        Hs[f"lag {L}"] = [sm.step(t, M, A) for t, (M, A) in enumerate(zip(Ms, anchors))]
    for n, H in Hs.items():
        out[n] = cr.score(g, cr.project(p, dict(zip(fno, H))))[0] * 100
    return s, out


def timing():
    sm_ms, fit_ms, ba_ms = [], [], []
    real = cr.estimate_centre

    def timed(*a, **k):
        t0 = time.perf_counter()
        r = real(*a, **k)
        ba_ms.append((time.perf_counter() - t0) * 1e3)
        return r
    cr.estimate_centre = timed
    real_fit = cr.fit_cam

    def step_fit(rows):
        C = None
        qs, obss, anchors, n = [], [], [], 0
        for r in rows:
            if "kps" not in r:
                anchors.append(None)
                continue
            t0 = time.perf_counter()
            kp, ln = cr.subpixel(r)
            H = cr.fit_points(cr.complete(kp, ln), CFG["off"])
            if H is not None:
                obs = cr.Obs(kp, ln, CFG["off"], CFG["wl"])
                obs.gate(H)
                H = cr.refine(H, obs, CFG["fs"])
                q = cr.decompose(H)
                qs.append(q)
                obss.append(obs)
                n += 1
                if C is not None and q is not None:
                    H = real_fit(q, obs, C, CFG["sig"], CFG["fs"])
            fit_ms.append((time.perf_counter() - t0) * 1e3)     # centre re-estimation kept out: timed on its own
            if n in (8, 16, 32, 64, 128) and H is not None:
                Cn = cr.estimate_centre(qs, obss, CFG["fs"])
                C = Cn if Cn is not None else C
            anchors.append(H)
        return anchors

    for s in cr.SELECT:
        rows, Ms = load(s)
        anchors, sm = step_fit(rows), LiveSmoother(1)
        for t, (M, A) in enumerate(zip(Ms, anchors)):
            t0 = time.perf_counter()
            sm.step(t, M, A)
            sm_ms.append((time.perf_counter() - t0) * 1e3)
    for n, v in (("smoothing per frame", sm_ms), ("camera fit per anchor", fit_ms), ("camera-centre refit", ba_ms)):
        print(f"{n}: n {len(v)}  p50 {np.median(v):.2f}  p95 {np.percentile(v, 95):.2f}  max {np.max(v):.1f} ms")


if __name__ == "__main__":
    if sys.argv[1] == "time":
        timing()
    else:
        seqs = cr.TEST if sys.argv[2] == "test" else cr.SELECT
        with Pool(8) as po:
            r = po.map(score, [(s, sys.argv[2]) for s in seqs], chunksize=1)
        for n in r[0][1]:
            print(f"{sys.argv[2]:7s}{n:7s} {np.mean([x[1][n] for x in r]):.2f}  w/o {cr.LEAK} "
                  f"{np.mean([x[1][n] for x in r if x[0] != cr.LEAK]):.2f}")
