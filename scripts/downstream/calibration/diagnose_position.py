"""Pitch-position decomposition: which H / smoothing gives which error and which GS-HOTA."""
import json
import pickle
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

import diagnose_losses as o
cv2.setNumThreads(1)
S = Path(__file__).resolve().parents[3] / 'data/outputs/downstream/calibration'
ROOT = Path(__file__).resolve().parents[3]
GRID = np.array([(x, y) for x in np.linspace(100, 1820, 7) for y in np.linspace(350, 1050, 6)], float)
TEST = [f"SNGS-{n:03d}" for n in (21, 22, 23, 26, 30, 33, 36, 40, 44, 47, 50, 54, 80, 86, 90)]


def ap(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:]


sys.path.insert(0, str(ROOT))
from gsr_pipeline.nbjw_calib.utils.utils_calib import keypoint_world_coords_2D as KW, \
    keypoint_aux_world_coords_2D as KA  # noqa: E402
WC = {i + 1: p for i, p in enumerate(KW + KA)}


def fit(kps, thr):
    k = [i for i in kps if i not in (12, 15, 16, 19)]
    if len(k) < 4:
        return None
    w = np.array([WC[i] for i in k], float)
    im = np.array([(kps[i]['x'] * 1920, kps[i]['y'] * 1080) for i in k], float)
    if np.ptp(w[:, 0]) < 1e-6 or np.ptp(w[:, 1]) < 1e-6:
        return None
    H, m = cv2.findHomography(w, im, cv2.RANSAC, thr)
    if H is None or abs(np.linalg.det(H)) < 1e-12 or m.sum() < 4:
        return None
    Hi = np.linalg.inv(H)
    return Hi / Hi[2, 2]


def fill(Hs, Ms):
    """Missing H: carry the last one with camera motion."""
    out, last = [], None
    for H, M in zip(Hs, Ms):
        if H is None and last is not None:
            H = last @ np.linalg.inv(M) if M is not None else last
            H = H / H[2, 2]
        out.append(H)
        last = H if H is not None else last
    return out


def smooth(Hs, Ms, back, ahead, reject=None):
    """Average over [t-back, t+ahead] of every frame's H carried to t by camera motion: image grid -> pitch, then
    refit. A frame whose carried grid is far (median > reject m) from the window's median is dropped."""
    n = len(Hs)
    out = []
    for t in range(n):
        preds = []
        M = np.eye(3)                       # pixels of t -> pixels of u
        if Hs[t] is not None:
            preds.append(ap(Hs[t], GRID))
        for u in range(t - 1, max(-1, t - back - 1), -1):
            if Ms[u + 1] is None:
                break
            M = np.linalg.inv(Ms[u + 1]) @ M
            if Hs[u] is not None:
                preds.append(ap(Hs[u] @ M, GRID))
        M = np.eye(3)
        for u in range(t + 1, min(n, t + ahead + 1)):
            if Ms[u] is None:
                break
            M = Ms[u] @ M
            if Hs[u] is not None:
                preds.append(ap(Hs[u] @ M, GRID))
        if not preds:
            out.append(Hs[t])
            continue
        P = np.stack(preds)
        md = np.median(P, 0)
        if reject:
            d = np.median(np.linalg.norm(P - md, axis=2), 1)
            if (d <= reject).any():
                P = P[d <= reject]
        ok = np.abs(md).max(1) < 100
        mean = P.mean(0)
        H = None
        if ok.sum() >= 6:
            H, _ = cv2.findHomography(GRID[ok], mean[ok])
        out.append(H if H is not None else Hs[t])
    return out


def methods(s, full=True):
    nb = pickle.loads((S / f'cal/nbjw/{s}.pkl').read_bytes())
    wi = pickle.loads((S / f'cal/winner/{s}.pkl').read_bytes())
    fn = [r['fno'] for r in nb]
    Ms = [r['M'] if r['inl'] >= .5 else None for r in nb]
    R = {'k5 (today)': [r['H5'] for r in nb], 'k1': fill([r['H'] for r in nb], Ms)}
    for t in (5, 10, 20):
        R[f'k1 ransac{t}'] = fill([fit(r['kps'], t) for r in nb], Ms)
    R['winner'] = fill([wi.get(f) for f in fn], Ms)
    if full:
        for base in ('k1', 'k1 ransac10', 'winner', 'k5 (today)'):
            for b, a in ((12, 0), (12, 2), (25, 2), (12, 12)):
                R[f'{base} + sm[-{b},+{a}]'] = smooth(R[base], Ms, b, a, 1.5)
    # the GT camera, recovered from the raw GT positions
    g = {}
    for a in json.loads((ROOT / f'data/gsr/valid/{s}/Labels-GameState.json').read_text(encoding='utf8'))['annotations']:
        if a['supercategory'] != 'object' or not a.get('bbox_pitch_raw') or a['attributes']['role'] == 'ball':
            continue
        b, q = a['bbox_image'], a['bbox_pitch_raw']
        L = g.setdefault(int(str(a['image_id'])[-6:]), [])
        for k, x in (('left', b['x']), ('middle', b['x'] + b['w'] / 2), ('right', b['x'] + b['w'])):
            L.append((x, b['y'] + b['h'], q[f'x_bottom_{k}'], q[f'y_bottom_{k}']))
    G = []
    for f in fn:
        L = np.array(g.get(f, []), float)
        H = None
        if len(L) >= 12:
            H, _ = cv2.findHomography(L[:, :2], L[:, 2:], cv2.RANSAC, .3)
        G.append(H)
    R['GT camera'] = G
    return fn, R


def possm(p, back, ahead, linear):
    """Smooth per-track positions (preds dict, in place copy)."""
    T = defaultdict(list)
    for k, L in p.items():
        for i, d in enumerate(L):
            if d['p'][0] == d['p'][0]:
                T[d['t']].append((k, i, *d['p']))
    q = {k: [dict(d) for d in L] for k, L in p.items()}
    for t, v in T.items():
        if len(v) < 3:
            continue
        v = np.array(sorted(v), float)
        for x in v:
            m = (v[:, 0] >= x[0] - back) & (v[:, 0] <= x[0] + ahead)
            if m.sum() < 3:
                continue
            f = v[m, 0] - x[0]
            if linear and m.sum() >= 5:
                z = np.polyfit(f, v[m, 2:], 1)[-1]
            else:
                z = v[m, 2:].mean(0)
            q[int(x[0])][int(x[1])]['p'] = tuple(z)
    return q


POS = {'': None, ' | track sm +-5': (5, 5, 0), ' | track sm +-8': (8, 8, 0), ' | track sm +-12': (12, 12, 0),
       ' | track lin[-12,+2]': (12, 2, 1), ' | track lin[-25,+2]': (25, 2, 1), ' | track mean[-5,+2]': (5, 2, 0)}


def errs(E):
    E = np.array(E)
    if not len(E):
        return None
    return E.mean(), np.median(E), np.percentile(E, 95), (E > 1).mean(), (E > 2).mean(), np.exp(np.log(.05) * E ** 2 / 25).mean()


def run(a):
    s, col, jobs = a
    fn, R = methods(s)
    o.P = ROOT / f'data/outputs/downstream/tracker/preds/{"test" if s in TEST else "select"}/byte_hi_b30_m0.9'
    g, p = o.load(col, s)
    raw = {}
    for an in json.loads((ROOT / f'data/gsr/valid/{s}/Labels-GameState.json').read_text(encoding='utf8'))['annotations']:
        if an.get('supercategory') == 'object':
            raw.setdefault(int(str(an['image_id'])[-6:]), []).append(o.xy(an.get('bbox_pitch_raw')))
    m = o.match(g, p)
    hota, E = {}, {}
    for n, Hs in R.items():
        H = dict(zip(fn, Hs))
        # (a) H on GT boxes; (b) H on our boxes; against smoothed GT, and raw GT
        e = defaultdict(list)
        for k in p:
            if H.get(k) is None:
                continue
            for i, x in enumerate(g.get(k, [])):
                if x['r'] == 'ball' or x['p'][0] != x['p'][0]:
                    continue
                z = ap(H[k], np.array([[x['b'][0] + x['b'][2] / 2, x['b'][1] + x['b'][3]]]))[0]
                e['gtbox'].append(np.hypot(*(z - x['p'])))
                if raw[k][i][0] == raw[k][i][0]:
                    e['gtbox_raw'].append(np.hypot(*(z - raw[k][i])))
            for j, i in m[k].items():
                x, d = g[k][i], p[k][j]
                if x['r'] == 'ball' or x['p'][0] != x['p'][0]:
                    continue
                z = ap(H[k], np.array([[d['b'][0] + d['b'][2] / 2, d['b'][1] + d['b'][3]]]))[0]
                e['ourbox'].append(np.hypot(*(z - x['p'])))
        E[n] = {k: np.array(v, np.float32) for k, v in e.items()}
        q = {}
        for k, L in p.items():
            q[k] = []
            for d in L:
                d = dict(d)
                if H.get(k) is not None:
                    z = ap(H[k], np.array([[d['b'][0] + d['b'][2] / 2, d['b'][1] + d['b'][3]]]))[0]
                    d['p'] = tuple(z) if np.isfinite(z).all() else (np.nan, np.nan)
                elif n != 'GT camera':
                    d['p'] = (np.nan, np.nan)
                q[k].append(d)
        for pn, w in POS.items():
            if pn and not (n in ('k5 (today)','k1','k1 ransac10','winner','GT camera') or '[-12,+2]' in n or '[-12,+12]' in n):
                continue
            hota[n + pn] = o.score(g, possm(q, *w) if w else q)
    # GT positions, unsmoothed
    q = {}
    for k, L in p.items():
        q[k] = [dict(d, p=raw[k][m[k][j]]) if j in m[k] and raw[k][m[k][j]][0] == raw[k][m[k][j]][0] else d
                for j, d in enumerate(L)]
    hota['ORACLE raw GT pos'] = o.score(g, q)
    q = {k: [dict(d, p=g[k][m[k][j]]['p']) if j in m[k] else d for j, d in enumerate(L)] for k, L in p.items()}
    hota['ORACLE GT pos'] = o.score(g, q)
    return s, hota, E


if __name__ == '__main__':
    split, col = sys.argv[1], sys.argv[2]
    seqs = sys.argv[3:] if len(sys.argv) > 3 else TEST if split == 'test' else sorted(x.stem for x in (S / 'cal/nbjw').glob('*.pkl') if x.stem not in TEST)
    with Pool(min(8, len(seqs))) as po:
        r = po.map(run, [(s, col, None) for s in seqs], chunksize=1)
    pickle.dump(r, open(S / f'ana_{split}_{col}.pkl', 'wb'))
    print(f'# {split} {col} ({len(seqs)} seqs)')
    print('## position error, athletes (mean / p50 / p95 m, >1 m, >2 m, mean LocSim)')
    for n in r[0][2]:
        for kind in ('gtbox', 'ourbox', 'gtbox_raw'):
            if kind == 'gtbox_raw' and 'sm[' in n:
                continue
            v = errs(np.concatenate([x[2][n].get(kind, np.zeros(0)) for x in r]))
            if v:
                print(f'{n:28s} {kind:9s} {v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}  {v[3]:.1%} {v[4]:.1%}  {v[5]:.3f}')
    print('## GS-HOTA (Det, Ass), w/o 050')
    for n in r[0][1]:
        v = np.mean([x[1][n] for x in r], 0) * 100
        v2 = np.mean([x[1][n][0] for x in r if x[0] != 'SNGS-050']) * 100
        print(f'{n:50s} {v[0]:.2f} ({v[1]:.2f} {v[2]:.2f}) {v2:.2f}')
    print('## per seq GS-HOTA')
    for x in r:
        print(x[0], ' '.join(f'{n}:{x[1][n][0] * 100:.1f}' for n in
                             ('k5 (today)', 'k1', 'k1 ransac10', 'winner', 'GT camera', 'ORACLE GT pos') if n in x[1]),
              ' med-err', ' '.join(f'{n}:{np.mean(x[2][n]["ourbox"]):.2f}' for n in ('k5 (today)', 'k1', 'k1 ransac10', 'winner', 'GT camera') if 'ourbox' in x[2][n]))
