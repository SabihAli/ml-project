"""
calib_replay.py -- CALIBRATION_IMPROVEMENT_PLAN.md: offline replay of calibration variants (CPU only).

Input: collect_nbjw_cpu.py's per-sequence dumps (NBJW keypoints + line endpoints with heatmap patches on every 5th
frame, camera motion on every frame) and the saved predictions of the best tracker (byte_hi_b30_m0.9). Each variant
gives one homography per frame; every box is re-projected (bottom centre) and GS-HOTA is scored. Roles, teams, jerseys,
track ids and side naming stay as saved, so only the pitch positions change.

Anchor fits (every 5th frame):
  base     today's fit: 4-px-grid keypoints, completed, RANSAC 50 px
  sub      the same with sub-pixel peaks and unrounded completion
  pl       sub, then joint refinement on raw keypoints + line endpoints (image px, soft-L1)
  cam      pl, then pan / tilt / roll / focal with one camera centre, estimated from past anchors only (soft prior)
Then camera motion carries H between anchors; `sm(b,a)` averages the anchors in [t-b, t+a].

    python scripts/downstream/calibration/calib_replay.py --split select
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from gsr_pipeline import nbjw_fast_decode as dec  # noqa: E402
from gsr_pipeline.nbjw_calib.utils.utils_calib import (  # noqa: E402
    keypoint_aux_world_coords_2D, keypoint_world_coords_2D)

cv2.setNumThreads(1)
DUMPS = ROOT / "data/outputs/downstream/calibration/nbjw_k5"
TR = ROOT / "data/outputs/downstream/tracker/preds"
TRACKER = "byte_hi_b30_m0.9"
OUT = ROOT / "data/outputs/downstream/calibration"
TEST = [f"SNGS-{n:03d}" for n in (21, 22, 23, 26, 30, 33, 36, 40, 44, 47, 50, 54, 80, 86, 90)]
SELECT = [f"SNGS-{n:03d}" for n in (27, 32, 38, 45, 51, 56, 78, 84, 89, 94)]
LEAK = "SNGS-050"
WC = {i + 1: np.array(p) for i, p in enumerate(keypoint_world_coords_2D + keypoint_aux_world_coords_2D)}
ELEVATED = (12, 15, 16, 19)
# NBJW line index (1-based, dec._LINES) -> pitch line (a, b, c): a x + b y + c = 0, metres, origin at the centre spot
_L = {"Big rect. left main": ("x", -36), "Big rect. right main": ("x", 36), "Big rect. left top": ("y", -20.16),
      "Big rect. left bottom": ("y", 20.16), "Big rect. right top": ("y", -20.16),
      "Big rect. right bottom": ("y", 20.16), "Middle line": ("x", 0), "Side line top": ("y", -34),
      "Side line bottom": ("y", 34), "Side line left": ("x", -52.5), "Side line right": ("x", 52.5),
      "Small rect. left main": ("x", -47), "Small rect. right main": ("x", 47), "Small rect. left top": ("y", -9.16),
      "Small rect. left bottom": ("y", 9.16), "Small rect. right top": ("y", -9.16),
      "Small rect. right bottom": ("y", 9.16)}
LINE = {dec._LINES.index(n) + 1: np.array([1, 0, -v] if ax == "x" else [0, 1, -v], float)
        for n, (ax, v) in _L.items()}
GRID = np.array([(x, y) for x in np.linspace(100, 1820, 7) for y in np.linspace(350, 1050, 6)], float)


def ap(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:]


# --- anchors --------------------------------------------------------------------------------------------------------

def _sub(patch):
    """Sub-cell offset of the peak at the centre of a 7x7 heatmap patch (quadratic on the log)."""
    z = np.log(np.maximum(patch[2:5, 2:5].astype(np.float64), 1e-6))
    dx, dy = (z[1, 2] - z[1, 0]) / 2, (z[2, 1] - z[0, 1]) / 2
    dxx, dyy = z[1, 2] - 2 * z[1, 1] + z[1, 0], z[2, 1] - 2 * z[1, 1] + z[0, 1]
    dxy = (z[2, 2] - z[2, 0] - z[0, 2] + z[0, 0]) / 4
    det = dxx * dyy - dxy * dxy
    if dxx >= 0 or dyy >= 0 or det <= 1e-9:
        return 0.0, 0.0
    ox, oy = -(dyy * dx - dxy * dy) / det, -(dxx * dy - dxy * dx) / det
    return float(np.clip(ox, -1, 1)), float(np.clip(oy, -1, 1))


def subpixel(r):
    """Network-input px (960x540) keypoints and lines of one dump row, sub-pixel."""
    kp, ln = {}, {}
    for i, v in r["kraw"][0].items():
        o = _sub(r["kp_patch"][i])
        kp[i] = {"x": v["x"] + 2 * o[0], "y": v["y"] + 2 * o[1], "p": v["p"]}
    for i, v in r["lraw"][0].items():
        a, b = (_sub(p) for p in r["l_patch"][i])
        ln[i] = {"x_1": v["x_1"] + 2 * a[0], "y_1": v["y_1"] + 2 * a[1], "p_1": v["p_1"],
                 "x_2": v["x_2"] + 2 * b[0], "y_2": v["y_2"] + 2 * b[1], "p_2": v["p_2"]}
    return kp, ln


def complete(kp, ln):
    """Keypoint completion without the rounding (a module-global `round` shadows the builtin)."""
    dec.round = lambda x, n=0: x
    try:
        return dec.complete_keypoints([kp], [ln], w=960, h=540)[0]
    finally:
        del dec.round


def fit_points(kps, off, thr=50.0):
    """Today's fit: pitch -> image RANSAC homography on ground keypoints; returns image -> pitch."""
    k = [i for i in kps if i not in ELEVATED]
    if len(k) < 4:
        return None
    ox, oy = off if isinstance(off, tuple) else (off, off)
    w = np.array([WC[i] for i in k], float)
    im = np.array([(kps[i]["x"] * 2 + ox, kps[i]["y"] * 2 + oy) for i in k], float)
    if np.ptp(w[:, 0]) < 1e-6 or np.ptp(w[:, 1]) < 1e-6:
        return None
    H, m = cv2.findHomography(w, im, cv2.RANSAC, thr)
    if H is None or abs(np.linalg.det(H)) < 1e-12 or m.sum() < 4:
        return None
    Hi = np.linalg.inv(H)
    return Hi / Hi[2, 2]


class Obs:
    """One anchor's measurements in full-resolution pixels."""

    def __init__(self, kp, ln, off, wl):
        ox, oy = off if isinstance(off, tuple) else (off, off)
        k = [i for i in kp if i not in ELEVATED]
        self.w = np.array([WC[i] for i in k], float).reshape(-1, 2)
        self.im = np.array([(kp[i]["x"] * 2 + ox, kp[i]["y"] * 2 + oy) for i in k], float).reshape(-1, 2)
        k = [i for i in ln if i in LINE]
        self.l = np.array([LINE[i] for i in k], float).reshape(-1, 3)
        self.e = np.array([[(ln[i]["x_1"] * 2 + ox, ln[i]["y_1"] * 2 + oy, 1),
                            (ln[i]["x_2"] * 2 + ox, ln[i]["y_2"] * 2 + oy, 1)] for i in k],
                          float).reshape(-1, 2, 3)
        self.wl = wl

    def gate(self, H, thr=50.0):
        """Drop mislabelled points / lines: anything the RANSAC fit H (image -> pitch) disagrees with by > thr px."""
        P, wl, self.wl = np.linalg.inv(H), self.wl, 1.0
        r = np.abs(self.res(P))
        self.wl, n = wl, 2 * len(self.w)
        k = np.hypot(*r[:n].reshape(-1, 2).T) <= thr
        m = r[n:].reshape(-1, 2).max(1, initial=0) <= thr
        self.w, self.im, self.l, self.e = self.w[k], self.im[k], self.l[m], self.e[m]

    @property
    def n(self):
        return 2 * len(self.w) + 2 * len(self.l)

    def res(self, P):
        """Pixel residuals of a pitch -> image homography P."""
        out = []
        if len(self.w):
            out.append((np.clip(ap(P, self.w), -1e4, 1e4) - self.im).ravel())
        if len(self.l):
            li = self.l @ np.linalg.inv(P)                                        # pitch lines in the image
            li = li / (np.linalg.norm(li[:, :2], axis=1, keepdims=True) + 1e-12)
            out.append(self.wl * np.clip(np.einsum("nkj,nj->nk", self.e, li), -1e4, 1e4).ravel())
        return np.concatenate(out) if out else np.zeros(0)


SI = np.diag([1 / 960, 1 / 540, 1.0])       # conditioning: image scale
SW = np.diag([1 / 50, 1 / 30, 1.0])         # pitch scale


def refine(H, obs, fs):
    """Joint points + lines refinement of an image -> pitch homography (8 parameters)."""
    if H is None or obs.n < 10:
        return H
    P0 = SI @ np.linalg.inv(H) @ np.linalg.inv(SW)
    P0 = P0 / P0[2, 2]
    inv_si = np.linalg.inv(SI)

    def mk(h):
        return inv_si @ np.append(h, 1.0).reshape(3, 3) @ SW
    try:
        s = least_squares(lambda h: obs.res(mk(h)), P0.ravel()[:8], loss="soft_l1", f_scale=fs, max_nfev=40)
        Hi = np.linalg.inv(mk(s.x))
        return Hi / Hi[2, 2] if np.isfinite(Hi).all() else H
    except (np.linalg.LinAlgError, ValueError):
        return H


def decompose(H):
    """image -> pitch homography -> (rvec, log f, centre), square pixels, principal point at the image centre."""
    P = np.array([[1, 0, -960], [0, 1, -540], [0, 0, 1.0]]) @ np.linalg.inv(H)
    h1, h2 = P[:, 0], P[:, 1]
    n1, d1 = -(h1[0] * h2[0] + h1[1] * h2[1]), h1[2] * h2[2]
    n2, d2 = -(h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2), h1[2] ** 2 - h2[2] ** 2
    f2 = (n1 * d1 + n2 * d2) / (d1 * d1 + d2 * d2 + 1e-30)
    if not 300 ** 2 < f2 < 20000 ** 2:
        return None
    f = np.sqrt(f2)
    B = np.diag([1 / f, 1 / f, 1]) @ P
    B = B / ((np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1])) / 2)
    if B[2, 2] < 0:
        B = -B
    r1, r2, t = B.T
    u, _, v = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
    R = u @ v
    if np.linalg.det(R) < 0:
        return None
    return np.r_[cv2.Rodrigues(R)[0].ravel(), np.log(f), -R.T @ t]


def cam_P(q):
    """(rvec, log f, centre) -> pitch -> image homography."""
    R = cv2.Rodrigues(np.array(q[:3], float))[0]
    f = np.exp(q[3])
    M = np.c_[R[:, 0], R[:, 1], -R @ q[4:7]]
    return np.array([[f, 0, 960], [0, f, 540], [0, 0, 1.0]]) @ M


POSE_SCALE = [.01, .01, .01, .05]


def estimate_centre(qs, obss, fs, n=24):
    """Shared camera centre over up to n anchors (bundle adjustment; per anchor rvec + f)."""
    ok = [i for i, q in enumerate(qs) if q is not None and obss[i].n >= 14]
    if len(ok) < 6:
        return None
    ok = [ok[i] for i in np.unique(np.linspace(0, len(ok) - 1, min(n, len(ok))).astype(int))]
    C0 = np.median([qs[i][4:7] for i in ok], 0)
    x0 = np.concatenate([C0] + [qs[i][:4] for i in ok])
    sizes = [obss[i].n for i in ok]
    J = np.zeros((sum(sizes), len(x0)), np.int8)
    J[:, :3] = 1
    r = 0
    for k, m in enumerate(sizes):
        J[r:r + m, 3 + 4 * k:7 + 4 * k] = 1
        r += m
    for k, i in enumerate(ok):                              # start each frame's pose from the shared centre
        s = least_squares(lambda p, i=i: obss[i].res(cam_P(np.r_[p, C0])), qs[i][:4], loss="soft_l1", f_scale=fs,
                          max_nfev=20, x_scale=POSE_SCALE)
        x0[3 + 4 * k:7 + 4 * k] = s.x

    def fun(x):
        return np.concatenate([obss[i].res(cam_P(np.r_[x[3 + 4 * k:7 + 4 * k], x[:3]])) for k, i in enumerate(ok)])
    try:
        s = least_squares(fun, x0, loss="soft_l1", f_scale=fs, max_nfev=30, jac_sparsity=J,
                          x_scale=np.r_[1, 1, 1, np.tile(POSE_SCALE, len(ok))])
    except (np.linalg.LinAlgError, ValueError):
        return None
    return s.x[:3]


def fit_cam(q, obs, C, sig, fs):
    """rvec, f, centre with the centre held within ~sig metres of C (10 px-equivalents per sig)."""
    s = least_squares(lambda p: np.r_[obs.res(cam_P(p)), 10.0 * (p[4:7] - C) / sig], np.r_[q[:4], C],
                      loss="soft_l1", f_scale=fs, max_nfev=40, x_scale=POSE_SCALE + [1, 1, 1])
    Hi = np.linalg.inv(cam_P(s.x))
    return Hi / Hi[2, 2]


def pose_grid(C):
    """Look-at poses from a fixed camera centre: 4-parameter starts (rvec, log f). World z points down."""
    P = []
    for x in np.linspace(-65, 65, 14):
        for y in np.linspace(-40, 30, 8):
            z = np.array([x, y, 0.0]) - C
            z /= np.linalg.norm(z)
            rx = np.cross([0, 0, 1.0], z)
            rx /= np.linalg.norm(rx)
            rv = cv2.Rodrigues(np.stack([rx, np.cross(z, rx), z]))[0].ravel()
            P += [np.r_[rv, np.log(f)] for f in (1300, 2000, 3000, 4500, 7000)]
    return P, np.stack([cam_P(np.r_[g, C]) for g in P])


def fit_fixed(W, I, C, grid, starts, fs, px):
    """Rotation + focal with the camera centre fixed, best of several starts. (rvec, log f) and point errors, or None when
    fewer than 4 points / 60 % of the points agree within px, the agreeing points are nearly collinear, or the focal is implausible."""
    if len(W) < 4:
        return None
    X = np.c_[W, np.ones(len(W))]

    def uv(q):
        return np.clip(q[..., :2] / np.where(np.abs(q[..., 2:]) < 1e-6, 1e-6, q[..., 2:]) - I, -1e5, 1e5)
    poses, Pg = grid
    q = np.einsum("nij,kj->nki", Pg, X)
    d = np.minimum(np.where(q[..., 2] > 0, np.linalg.norm(uv(q), axis=2), 1e4), 400).mean(1)
    best = None
    for s0 in [poses[i] for i in np.argsort(d)[:3]] + list(starts):
        try:
            x = least_squares(lambda p: uv(X @ cam_P(np.r_[p, C]).T).ravel(), s0, loss="soft_l1", f_scale=fs, max_nfev=40,
                              x_scale=POSE_SCALE).x
        except (np.linalg.LinAlgError, ValueError):
            continue
        q = X @ cam_P(np.r_[x, C]).T
        e = np.where(q[:, 2] > 0, np.linalg.norm(uv(q), axis=1), 1e4)
        k = (-(e < px).sum(), np.median(e))
        if best is None or k < best[0]:
            best = k, x, e
    if best is None:
        return None
    _, x, e = best
    ok = e < px
    if ok.sum() < 4 or ok.mean() < .6 or not 800 < np.exp(x[3]) < 12000:
        return None
    return (x, e) if np.linalg.svd(W[ok] - W[ok].mean(0), compute_uv=False)[-1] >= 2 else None


def repair(items, anchors, C_of, c, out):
    """Second chance for anchors the plain camera fit gets wrong. items: (index, W, I, obs, q) per keyframe; C_of(k): centre.
    c["fix"]: "bad" = only impossible / far cameras, rejected ones dropped; "keep" = the same, rejected ones keep their H;
    "all" = every keyframe, rejected ones dropped."""
    grids, prev = {}, None
    for k, (j, W, I, obs, q) in enumerate(items):
        C = C_of(k)
        if C is None:
            continue
        bad = q is None or np.linalg.norm(q[4:7] - C) > c.get("fix_m", 15.0)
        if not bad and c["fix"] != "all":
            prev = q[:4]
            continue
        g = grids.setdefault(tuple(np.round(C, 3)), None)
        if g is None:
            g = grids[tuple(np.round(C, 3))] = pose_grid(C)
        r = fit_fixed(W, I, C, g, ([prev] if prev is not None else []) + ([q[:4]] if q is not None else []), c["fs"],
                      c.get("fix_px", 15.0))
        if r is None:
            if c["fix"] != "keep":
                anchors[j] = None
            out["rejected"] += 1
            continue
        x, e = r
        Hi = np.linalg.inv(cam_P(np.r_[x, C]))
        obs.gate(Hi / Hi[2, 2])
        try:
            Hf = fit_cam(np.r_[x, C], obs, C, c["sig"], c["fs"])
            if np.isfinite(Hf).all() and np.median(np.linalg.norm(ap(np.linalg.inv(Hf), W) - I, axis=1)) <= c.get("fix_px", 15.0):
                Hi = Hf
        except (np.linalg.LinAlgError, ValueError):
            pass
        anchors[j], prev = Hi / Hi[2, 2], x
        out["refit"] += 1


# --- time -----------------------------------------------------------------------------------------------------------

def carry(anchors, Ms):
    out, last = [], None
    for H, M in zip(anchors, Ms):
        if H is None and last is not None:
            H = last @ np.linalg.inv(M) if M is not None else last
            H = H / H[2, 2]
        out.append(H)
        last = H if H is not None else last
    return out


def smooth(anchors, Ms, back, ahead, reject=1.5):
    """Average over the anchors in [t-back, t+ahead], each carried to t by camera motion (grid -> pitch, refit)."""
    n, out, base = len(anchors), [], carry(anchors, Ms)
    for t in range(n):
        preds = []
        for step in (-1, 1):
            M, u = np.eye(3), t
            while True:
                if anchors[u] is not None and (step < 0 or u != t):
                    preds.append(ap(anchors[u] @ M, GRID))
                v = u + step
                if v < 0 or v >= n or v < t - back or v > t + ahead:
                    break
                m = Ms[u] if step < 0 else Ms[v]
                if m is None:
                    break
                M = (np.linalg.inv(m) if step < 0 else m) @ M
                u = v
        if len(preds) < 2:
            out.append(base[t])
            continue
        P = np.stack(preds)
        md = np.median(P, 0)
        d = np.median(np.linalg.norm(P - md, axis=2), 1)
        if (d <= reject).any():
            P = P[d <= reject]
        ok = np.abs(md).max(1) < 100
        H = cv2.findHomography(GRID[ok], P.mean(0)[ok])[0] if ok.sum() >= 6 else None
        out.append(H if H is not None else base[t])
    return out


# --- scoring (evaluate.py's GS-HOTA, re-implemented on dicts; reproduces 70.30 / 67.03 / 54.48) ----------------------

PG = ("player", "goalkeeper")


def _j(v):
    return None if v is None or v != v else str(v)


def _xy(b):
    return (b["x_bottom_middle"], b["y_bottom_middle"]) if isinstance(b, dict) and \
        b.get("x_bottom_middle") is not None else (np.nan, np.nan)


def load_gt(s):
    g = {}
    for a in json.loads((ROOT / f"data/gsr/valid/{s}/Labels-GameState.json").read_text(encoding="utf8"))["annotations"]:
        if a.get("supercategory") == "object":
            t, b = a["attributes"], a["bbox_image"]
            g.setdefault(int(str(a["image_id"])[-6:]), []).append(
                dict(t=a["track_id"], r=t.get("role"), m=t.get("team"), j=_j(t.get("jersey")),
                     p=_xy(a.get("bbox_pitch")), b=(b["x"], b["y"], b["w"], b["h"])))
    return g


def load_preds(split, col, s):
    return {int(str(f["image_id"])[-6:]): [
        dict(t=d["track_id"], r=d["role"], m=d.get("team"), j=_j(d.get("jersey_number")), p=_xy(d.get("bbox_pitch")),
             b=d["bbox_ltwh"]) for d in f["detections"]]
        for f in json.loads((TR / split / TRACKER / col / s / "predictions.json").read_text())["predictions"]}


def score(g, p):
    A = np.linspace(.05, .95, 19)
    ids = sorted(set(k for k in g if g[k]) & set(k for k in p if p[k]))
    gc = Counter(d["t"] for k in ids for d in g[k])
    pc = Counter(d["t"] for k in ids for d in p[k])
    tp, nG, nP, M = np.zeros(19), 0, 0, [Counter() for _ in A]
    for k in ids:
        G = [d for d in g[k] if d["p"][0] == d["p"][0]]
        Q = [d for d in p[k] if d["p"][0] == d["p"][0]]
        nG, nP = nG + len(G), nP + len(Q)
        if not G or not Q:
            continue
        a, b = np.array([d["p"] for d in G]), np.array([d["p"] for d in Q])
        S = np.exp(np.log(.05) * ((a[:, None] - b[None]) ** 2).sum(2) / 25)
        for i, x in enumerate(G):
            for j, y in enumerate(Q):
                if x["r"] != y["r"] or (x["r"] in PG and x["m"] and x["m"] != y["m"]) or \
                        (x["j"] is not None and x["j"] != y["j"]):
                    S[i, j] = 0
        for q, al in enumerate(A):
            T = np.where(S <= al, 0, S)
            if T.any():
                for i, j in zip(*linear_sum_assignment(-T)):
                    if T[i, j] > 0:
                        tp[q] += 1
                        M[q][G[i]["t"], Q[j]["t"]] += 1
    det = tp / (nG + nP - tp + 1e-6)
    ass = np.array([sum(n * n / (gc[a] + pc[b] - n + 1e-6) for (a, b), n in M[q].items()) / (tp[q] + 1e-6)
                    for q in range(19)])
    return np.array([np.sqrt(det * ass).mean(), det.mean(), ass.mean()])


def track_smooth(p, w):
    """Centred moving average of each track's positions (+-w frames); needs w future frames: stored record only."""
    T = defaultdict(list)
    for k, L in p.items():
        for i, d in enumerate(L):
            if d["p"][0] == d["p"][0]:
                T[d["t"]].append((k, i, *d["p"]))
    q = {k: [dict(d) for d in L] for k, L in p.items()}
    for v in T.values():
        v = np.array(sorted(v), float)
        for x in v:
            m = np.abs(v[:, 0] - x[0]) <= w
            if m.sum() >= 3:
                q[int(x[0])][int(x[1])]["p"] = tuple(v[m, 2:].mean(0))
    return q


def project(p, H):
    out = {}
    for k, L in p.items():
        out[k] = []
        for d in L:
            d = dict(d)
            z = (np.nan, np.nan)
            if H.get(k) is not None:
                z = ap(H[k], np.array([[d["b"][0] + d["b"][2] / 2, d["b"][1] + d["b"][3]]]))[0]
            d["p"] = tuple(z) if np.isfinite(z).all() else (np.nan, np.nan)
            out[k].append(d)
    return out


# --- one sequence ---------------------------------------------------------------------------------------------------

def build(rows, cfgs):
    """{name: per-frame anchors (None between anchors)} + per-anchor fit time (median, p95 ms; centre BA included)."""
    out, ms = {}, defaultdict(list)
    for name, c in cfgs.items():
        off, fs, wl, kind = c.get("off", 0.0), c.get("fs", 4.0), c.get("wl", 1.0), c["kind"]
        anchors, qs, obss, idx, C, n, items, Cs = [], [], [], [], None, 0, [], []
        for r in rows:
            if "kps" not in r:
                anchors.append(None)
                continue
            t0 = time.perf_counter()
            if kind == "base":
                H = fit_points({i: {"x": v["x"] * 960, "y": v["y"] * 540} for i, v in r["kps"].items()}, off)
            else:
                kp, ln = subpixel(r)
                H = fit_points(complete(kp, ln), off)
                if "fix" in c:
                    o2 = Obs(kp, ln, off, wl)
                    items.append([len(anchors), o2.w.copy(), o2.im.copy(), o2, None])
                if kind in ("pl", "cam") and H is not None:
                    obs = Obs(kp, ln, off, wl)
                    obs.gate(H)
                    H = refine(H, obs, fs)
                    if kind == "cam":
                        n += 1
                        q = decompose(H)
                        if "fix" in c:
                            items[-1][4] = q
                        qs.append(q)
                        obss.append(obs)
                        idx.append(len(anchors))
                        if n in (8, 16, 32, 64, 128):
                            Cn = estimate_centre(qs, obss, fs)
                            C = Cn if Cn is not None else C
                        if C is not None and q is not None:
                            try:
                                H = fit_cam(q, obs, C, c["sig"], fs)
                            except (np.linalg.LinAlgError, ValueError):
                                pass
            Cs.append(C)
            ms[name].append((time.perf_counter() - t0) * 1e3)
            anchors.append(H if H is not None and np.isfinite(H).all() else None)
        if c.get("all"):                                        # batch: one centre from the whole clip, refit all
            t0 = time.perf_counter()
            C = estimate_centre(qs, obss, fs, n=48)
            ba_ms = (time.perf_counter() - t0) * 1e3
            ms[name + " (whole-clip centre)"].append(ba_ms)
            for j, q, obs in zip(idx, qs, obss):
                if C is not None and q is not None:
                    try:
                        anchors[j] = fit_cam(q, obs, C, c["sig"], fs)
                    except (np.linalg.LinAlgError, ValueError):
                        pass
        if "fix" in c:
            cnt, t0 = Counter(), time.perf_counter()
            repair(items, anchors, (lambda k: C) if c.get("all") else (lambda k: Cs[k]), c, cnt)
            if cnt["refit"] + cnt["rejected"]:
                ms[name + " (repair, per repaired anchor)"].append((time.perf_counter() - t0) * 1e3 / sum(cnt.values()))
            ms[name + f" (repaired)"].append(float(cnt["refit"]))
            ms[name + f" (rejected)"].append(float(cnt["rejected"]))
        out[name] = anchors
    return out, {k: (float(np.median(v)), float(np.percentile(v, 95))) for k, v in ms.items()}


def run(a):
    s, split, cols, cfgs, smooths, tracks = a
    rows = pickle.loads((DUMPS / f"{s}.pkl").read_bytes())
    fno, Ms = [r["fno"] for r in rows], [r["M"] if r["inl"] >= .5 else None for r in rows]
    anchors, ms = build(rows, cfgs)
    g = load_gt(s)
    Hs = {"today (saved H)": [r["H5"] for r in rows]}
    for n, an in anchors.items():
        for sm in smooths:
            Hs[n + (f" sm(-{sm[0]},+{sm[1]})" if sm else "")] = smooth(an, Ms, *sm) if sm else carry(an, Ms)
    res = {}
    for col in cols:
        p = load_preds(split, col, s)
        for n, H in Hs.items():
            q = project(p, dict(zip(fno, H)))
            for w in tracks:
                res[col, n + (f" | tracks +-{w}" if w else "")] = score(g, track_smooth(q, w) if w else q)
    return s, res, ms


CFGS = {
    "base": {"kind": "base"}, "sub off0": {"kind": "sub"}, "sub off1.5": {"kind": "sub", "off": 1.5},
    **{f"pl off{o} wl{wl} fs{fs}": {"kind": "pl", "off": o, "wl": wl, "fs": fs}
       for o in (0.0, 1.5) for wl in (0.5, 1.0, 2.0) for fs in (4.0, 12.0)},
    **{f"cam off{o} wl1.0 fs{fs} sig{sg}": {"kind": "cam", "off": o, "wl": 1.0, "fs": fs, "sig": sg}
       for o in (0.0, 1.5) for fs in (4.0, 12.0) for sg in (0.5, 3.0)},
    # second round: brackets around the first
    "base off1.5": {"kind": "base", "off": 1.5},
    **{f"sub off{o}": {"kind": "sub", "off": o} for o in (3.0, 4.5)},
    **{f"cam off{o} wl1.0 fs12.0 sig0.5": {"kind": "cam", "off": o, "wl": 1.0, "fs": 12.0, "sig": 0.5}
       for o in (2.5, 3.5)},
    **{f"cam off1.5 wl1.0 fs{fs} sig{sg}": {"kind": "cam", "off": 1.5, "wl": 1.0, "fs": fs, "sig": sg}
       for fs, sg in ((12.0, 0.15), (30.0, 0.5), (30.0, 0.15))},
    **{f"cam-all off1.5 wl1.0 fs12.0 sig{sg}": {"kind": "cam", "off": 1.5, "wl": 1.0, "fs": 12.0, "sig": sg,
                                                "all": True} for sg in (0.5, 0.15)},
    # third round: x / y offset apart (a y-only optimum would mean box bottoms, not the keypoints, are off)
    **{f"cam off{o} wl1.0 fs12.0 sig0.5": {"kind": "cam", "off": o, "wl": 1.0, "fs": 12.0, "sig": 0.5}
       for o in (4.5, (1.5, 3.5), (3.5, 1.5), (1.5, 5.5))},
    **{f"cam-all off{o} wl1.0 fs12.0 sig0.15": {"kind": "cam", "off": o, "wl": 1.0, "fs": 12.0, "sig": 0.15,
                                                "all": True} for o in (2.5, 3.5)},
}

# fourth round (plan step 6): repair of impossible cameras; fixed-centre refit, validated on the raw points
CFGS["cam-clip"] = {"kind": "cam", "off": (1.5, 3.5), "wl": 1.0, "fs": 12.0, "sig": 0.5, "all": True}
CFGS.update({f"{nm} {fx}{px}": {"kind": "cam", "off": (1.5, 3.5), "wl": 1.0, "fs": 12.0, "sig": 0.5, "fix": fx, "fix_px": float(px), **kw}
             for nm, kw in (("fix", {}), ("fix-clip", {"all": True})) for fx in ("bad", "keep", "all") for px in (15, 30)})


def main():
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--split", choices=["select", "test"], default="select")
    pa.add_argument("--cols", nargs="+", default=["batch_merge"])
    pa.add_argument("--cfgs", nargs="*", help="subset of variant names")
    pa.add_argument("--smooths", nargs="*", default=["none"], help="none or back,ahead")
    pa.add_argument("--tracks", nargs="*", type=int, default=[0])
    pa.add_argument("--sequences", nargs="*")
    pa.add_argument("--procs", type=int, default=6)
    pa.add_argument("--tag", default="run")
    a = pa.parse_args()
    seqs = a.sequences or (TEST if a.split == "test" else SELECT)
    seqs = [s for s in seqs if (DUMPS / f"{s}.pkl").exists()]
    cfgs = {k: v for k, v in CFGS.items() if not a.cfgs or k in a.cfgs}
    sms = [None if x == "none" else tuple(int(v) for v in x.split(",")) for x in a.smooths]
    with Pool(min(a.procs, len(seqs))) as po:
        r = po.map(run, [(s, a.split, a.cols, cfgs, sms, a.tracks) for s in seqs], chunksize=1)
    L = [f"# Calibration replay: {a.split}, {len(seqs)} sequences", "",
         "| output | variant | GS-HOTA | DetA | AssA | w/o SNGS-050 |", "|---|---|---|---|---|---|"]
    for key in r[0][1]:
        v = np.mean([x[1][key] for x in r], 0) * 100
        v2 = np.mean([x[1][key][0] for x in r if x[0] != LEAK]) * 100
        L.append(f"| {key[0]} | {key[1]} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {v2:.2f} |")
    L += ["", "Anchor fit time, ms (median of sequence medians / max of sequence p95s):", ""]
    for n in sorted({n for x in r for n in x[2]}):
        v = [x[2][n] for x in r if n in x[2]]
        L.append(f"- {n}: {np.median([t[0] for t in v]):.1f} / {np.max([t[1] for t in v]):.1f}  (sum {sum(t[0] for t in v):.0f}, {len(v)} seqs)")
    md = "\n".join(L)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"replay_{a.split}_{a.tag}.md").write_text(md + "\n", encoding="utf-8")
    (OUT / f"replay_{a.split}_{a.tag}.pkl").write_bytes(pickle.dumps(r))
    print(md)


if __name__ == "__main__":
    main()
