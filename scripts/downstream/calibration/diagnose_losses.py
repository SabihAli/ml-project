"""diagnose_losses.py -- replace one part of the saved predictions by ground truth at a time, score GS-HOTA (CPU).
CALIBRATION_IMPROVEMENT_PLAN.md step 0."""
import json
import numpy as np
from pathlib import Path
from collections import Counter
from multiprocessing import Pool
from scipy.optimize import linear_sum_assignment as lsa

R = Path(__file__).resolve().parents[3]
P = R / 'data/outputs/downstream/tracker/preds/test/byte_hi_b30_m0.9'
PG = ('player', 'goalkeeper')


def nj(v):
    return None if v is None or v != v else str(v)


def xy(b):
    if isinstance(b, dict) and b.get('x_bottom_middle') is not None:
        return (b['x_bottom_middle'], b['y_bottom_middle'])
    return (np.nan, np.nan)


def load(col, s):
    g, p = {}, {}
    for a in json.loads((R / f'data/gsr/valid/{s}/Labels-GameState.json').read_text(encoding='utf8'))['annotations']:
        if a.get('supercategory') != 'object':
            continue
        t, b = a['attributes'], a['bbox_image']
        g.setdefault(int(str(a['image_id'])[-6:]), []).append(dict(
            t=a['track_id'], r=t.get('role'), m=t.get('team'), j=nj(t.get('jersey')), p=xy(a.get('bbox_pitch')),
            b=(b['x'], b['y'], b['w'], b['h'])))
    for f in json.loads((P / col / s / 'predictions.json').read_text())['predictions']:
        p[int(str(f['image_id'])[-6:])] = [dict(
            t=d['track_id'], r=d['role'], m=d.get('team'), j=nj(d.get('jersey_number')), p=xy(d.get('bbox_pitch')),
            b=d['bbox_ltwh']) for d in f['detections']]
    return g, p


def score(g, p):
    A = np.linspace(.05, .95, 19)
    ids = sorted(set(k for k in g if g[k]) & set(k for k in p if p[k]))
    gc = Counter(d['t'] for k in ids for d in g[k])
    pc = Counter(d['t'] for k in ids for d in p[k])
    tp = np.zeros(19)
    nG = nP = 0
    M = [Counter() for _ in A]
    for k in ids:
        G = [d for d in g[k] if d['p'][0] == d['p'][0]]
        Q = [d for d in p[k] if d['p'][0] == d['p'][0]]
        nG += len(G)
        nP += len(Q)
        if not G or not Q:
            continue
        a = np.array([d['p'] for d in G])
        b = np.array([d['p'] for d in Q])
        S = np.exp(np.log(.05) * ((a[:, None] - b[None]) ** 2).sum(2) / 25)
        for i, x in enumerate(G):
            for j, y in enumerate(Q):
                if x['r'] != y['r'] or (x['r'] in PG and x['m'] and x['m'] != y['m']) or \
                        (x['j'] is not None and x['j'] != y['j']):
                    S[i, j] = 0
        for q, al in enumerate(A):
            T = np.where(S <= al, 0, S)
            if not T.any():
                continue
            for i, j in zip(*lsa(-T)):
                if T[i, j] > 0:
                    tp[q] += 1
                    M[q][G[i]['t'], Q[j]['t']] += 1
    det = tp / (nG + nP - tp + 1e-6)
    ass = np.array([sum(n * n / (gc[a] + pc[b] - n + 1e-6) for (a, b), n in M[q].items()) / (tp[q] + 1e-6)
                    for q in range(19)])
    return np.array([np.sqrt(det * ass).mean(), det.mean(), ass.mean()])


def match(g, p):
    out = {}
    for k in p:
        G, Q = g.get(k, []), p[k]
        out[k] = {}
        if not G or not Q:
            continue
        C = np.zeros((len(G), len(Q)))
        for i, x in enumerate(G):
            for j, y in enumerate(Q):
                if (x['r'] == 'ball') != (y['r'] == 'ball'):
                    continue
                X, Y = x['b'], y['b']
                if x['r'] == 'ball':
                    d = np.hypot(X[0] + X[2] / 2 - Y[0] - Y[2] / 2, X[1] + X[3] / 2 - Y[1] - Y[3] / 2)
                    C[i, j] = 1 - d / 30 if d <= 15 else 0
                else:
                    w = min(X[0] + X[2], Y[0] + Y[2]) - max(X[0], Y[0])
                    h = min(X[1] + X[3], Y[1] + Y[3]) - max(X[1], Y[1])
                    if w > 0 and h > 0:
                        o = w * h / (X[2] * X[3] + Y[2] * Y[3] - w * h)
                        C[i, j] = o if o >= .5 else 0
        for i, j in zip(*lsa(-C)):
            if C[i, j] > 0:
                out[k][j] = i
    return out


def edit(g, p, m, w, maj):
    o = {}
    for k, Q in p.items():
        L = []
        hit = set(m[k].values())
        for j, d in enumerate(Q):
            d = dict(d)
            i = m[k].get(j)
            if i is None:
                if 'fp' in w or ('fpball' in w and d['r'] == 'ball') or ('fpath' in w and d['r'] != 'ball'):
                    continue
                if 'id' in w:
                    d['t'] = f"u{d['t']}"
            else:
                x = g[k][i]
                if 'loc' in w:
                    d['p'] = x['p']
                if 'role' in w:
                    d['r'] = x['r']
                if 'team' in w:
                    d['m'] = x['m']
                if 'jer' in w:
                    d['j'] = x['j']
                if 'id' in w:
                    d['t'] = f"g{x['t']}"
            L.append(d)
        for i, x in enumerate(g.get(k, [])):
            if i in hit:
                continue
            if 'fn' in w or ('fnball' in w and x['r'] == 'ball') or ('fnath' in w and x['r'] != 'ball'):
                gid = f"g{x['t']}"
                L.append(dict(x, t=gid if 'id' in w else maj.get(x['t'], gid)))
        o[k] = L
    return o


W = {'actual': '', 'location': 'loc', 'role': 'role', 'team': 'team', 'jersey': 'jer',
     'role+team+jersey': 'role team jer', 'track ids': 'id', 'no false athletes': 'fpath',
     'missed athletes': 'fnath', 'ball fp+fn': 'fpball fnball', 'all boxes': 'fp fn',
     'ALL BUT location': 'role team jer id fp fn', 'ALL BUT ids': 'loc role team jer fp fn',
     'ALL BUT labels': 'loc id fp fn', 'ALL BUT boxes': 'loc role team jer id'}


def run(a):
    c, s = a
    g, p = load(c, s)
    m = match(g, p)
    cc, st = {}, Counter()
    for k in p:
        for j, d in enumerate(p[k]):
            i = m[k].get(j)
            b = 'ball' if d['r'] == 'ball' else 'ath'
            st[b + '_pred'] += 1
            if i is None:
                continue
            x = g[k][i]
            cc.setdefault(x['t'], Counter())[d['t']] += 1
            st[b + '_tp'] += 1
            if b == 'ath':
                st['rn'] += 1
                st['rok'] += x['r'] == d['r']
                if x['r'] in PG:
                    if x['m']:
                        st['tn'] += 1
                        st['tok'] += x['m'] == d['m']
                        st['tnone'] += d['m'] is None
                    if x['j']:
                        st['jn'] += 1
                        st['jok'] += x['j'] == d['j']
                        st['jnone'] += d['j'] is None
            e = float(np.hypot(x['p'][0] - d['p'][0], x['p'][1] - d['p'][1]))
            if e == e:
                st[b + '_en'] += 1
                st[b + '_e'] += e
                for z in (1, 2, 5):
                    st[f'{b}_e>{z}'] += e > z
        for x in g.get(k, []):
            st[('ball' if x['r'] == 'ball' else 'ath') + '_gt'] += 1
    maj = {t: v.most_common(1)[0][0] for t, v in cc.items()}
    return c, s, {n: score(g, edit(g, p, m, w.split(), maj)) for n, w in W.items()}, st


if __name__ == '__main__':
    seqs = sorted(x.name for x in (P / 'batch_merge').iterdir())
    cols = ['batch_merge', 'online_stored', 'online_emitted']
    with Pool(6) as po:
        r = po.map(run, [(c, s) for c in cols for s in seqs], chunksize=1)
    for c in cols:
        rr = [x for x in r if x[0] == c]
        print('\n##', c)
        b = np.mean([x[2]['actual'] for x in rr], 0)
        for n in W:
            v = np.mean([x[2][n] for x in rr], 0) * 100
            v2 = np.mean([x[2][n][0] for x in rr if x[1] != 'SNGS-050']) * 100
            print(f'{n:20s} HOTA/Det/Ass {v.round(2)} gain {v[0] - b[0] * 100:+.2f}  w/o050 {v2:.2f}')
        S = sum((x[3] for x in rr), Counter())
        print({k: round(float(v), 1) for k, v in S.items()})
        for x in rr:
            q, t = x[2], x[3]
            print(x[1], (q['actual'] * 100).round(1), ' '.join(
                f'{n}:{(q[n][0] - q["actual"][0]) * 100:+.1f}' for n in
                ['location', 'role', 'team', 'jersey', 'track ids', 'all boxes', 'ball fp+fn']),
                'err %.2f m' % (t['ath_e'] / max(1, t['ath_en'])))
