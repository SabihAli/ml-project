"""
make_mock_match.py -- synthetic SoccerNet-GSR annotations for a full match. No images: simulated play seen by a simulated
fixed-position broadcast camera (pan / zoom). Not real data: use it to test loaders, APIs and storage, never to train or score.

<out>/valid/SNGS-500 .. : one Labels-GameState.json per 30 s clip (GSR layout: objects, pitch lines)
<out>/match.json        : teams, clip index, score, totals
<out>/events.json       : simulated passes, shots, tackles, restarts ... with match time and track ids
Track ids are the same in every clip of the match; teams swap left / right at half-time.

    python scripts/mock_data/make_mock_match.py                          # 48 + 50 min at 25 fps, 196 clips
    python scripts/mock_data/make_mock_match.py --half_min 1 1 --out <dir>   # smoke test
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N, GK = 22, (0, 11)
F442 = np.array([(-50, 0), (-32, -22), (-36, -8), (-36, 8), (-32, 22), (-12, -24), (-16, -7), (-16, 7), (-12, 24), (4, -8), (4, 8)], float)
F433 = np.array([(-50, 0), (-32, -23), (-36, -8), (-36, 8), (-32, 23), (-20, 0), (-12, -12), (-12, 12), (6, -24), (9, 0), (6, 24)], float)
JERSEY = [[1, 2, 4, 5, 3, 7, 6, 8, 11, 9, 10], [1, 2, 5, 15, 3, 6, 8, 14, 7, 9, 11]]
SUBS = [[16, 19, 21], [17, 20, 23]]
REF, AR1, AR2, BALL = 101, 102, 103, 200
C = np.array([0.0, 78.0, -19.0])                     # camera centre, metres, z down (GSR / NBJW axes)
PITCH = {
    "Side line top": ((-52.5, -34), (52.5, -34)), "Side line bottom": ((-52.5, 34), (52.5, 34)),
    "Side line left": ((-52.5, -34), (-52.5, 34)), "Side line right": ((52.5, -34), (52.5, 34)),
    "Middle line": ((0, -34), (0, 34)),
    "Big rect. left top": ((-52.5, -20.16), (-36, -20.16)), "Big rect. left bottom": ((-52.5, 20.16), (-36, 20.16)),
    "Big rect. left main": ((-36, -20.16), (-36, 20.16)), "Big rect. right top": ((52.5, -20.16), (36, -20.16)),
    "Big rect. right bottom": ((52.5, 20.16), (36, 20.16)), "Big rect. right main": ((36, -20.16), (36, 20.16)),
    "Small rect. left top": ((-52.5, -9.16), (-47, -9.16)), "Small rect. left bottom": ((-52.5, 9.16), (-47, 9.16)),
    "Small rect. left main": ((-47, -9.16), (-47, 9.16)), "Small rect. right top": ((52.5, -9.16), (47, -9.16)),
    "Small rect. right bottom": ((52.5, 9.16), (47, 9.16)), "Small rect. right main": ((47, -9.16), (47, 9.16))}


class Match:
    def __init__(self, fps, seed):
        self.fps, self.dt, self.rng = fps, 1.0 / fps, np.random.default_rng(seed)
        self.team = np.repeat([0, 1], 11)
        self.ids = np.array([1 + i for i in range(22)])
        self.info = {int(t): dict(team=int(self.team[i]), jersey=JERSEY[self.team[i]][i % 11],
                                  role="goalkeeper" if i in GK else "player") for i, t in enumerate(self.ids)}
        self.form = np.vstack([F442, F433])
        self.score, self.events, self.next_id, self.subs_left = [0, 0], [], 23, [list(SUBS[0]), list(SUBS[1])]

    def log(self, kind, i=None, **kw):
        e = dict(half=self.half, t=round(self.f / self.fps, 2), frame=self.f + 1, type=kind, x=round(float(self.ball[0]), 2),
                 y=round(float(self.ball[1]), 2))
        if i is not None:
            e.update(track_id=int(self.ids[i]), team="AB"[self.team[i]])
        self.events.append({**e, **kw})

    def home(self):
        """Formation targets given the ball and who has it."""
        d = self.dir[self.team]
        b = self.ball[:2]
        adv = np.where(self.team == self.poss, 8.0, -3.0)
        x = d * (self.form[:, 0] + adv) + 0.55 * b[0]
        y = self.form[:, 1] * 1.0 + 0.35 * b[1]
        t = np.c_[np.clip(x, -50, 50), np.clip(y, -33, 33)] + self.wander
        for g in GK:
            s = self.dir[self.team[g]]
            t[g] = (-s * (50.5 - 0.06 * max(0, 52 + s * b[0])), np.clip(0.12 * b[1], -3.5, 3.5))
        return t

    def kickoff(self, team):
        d = self.dir[self.team]
        x = np.minimum(self.form[:, 0] * 0.95, -1.0) * d
        self.reset = np.c_[x, self.form[:, 1] * 0.9]
        self.dead(team, "kick_off", np.zeros(2), 45 if self.f else 3)

    def dead(self, team, kind, spot, sec):
        self.state, self.kind, self.poss = "dead", kind, team
        self.spot, self.until = np.array(spot, float), self.f + int(sec * self.rng.uniform(.8, 1.25) * self.fps)
        c = [i for i in range(N) if self.team[i] == team]
        if kind == "goal_kick":
            self.owner = GK[team]
        else:
            c = [i for i in c if i not in GK]
            p = self.reset if kind == "kick_off" else self.pos
            self.owner = min(c, key=lambda i: np.hypot(*(p[i] - spot)))
        self.maybe_sub()

    def maybe_sub(self):
        if self.half == 2 and self.f > 12 * 60 * self.fps:
            for k in (0, 1):
                if self.subs_left[k] and self.rng.random() < .12:
                    i = int(self.rng.choice([j for j in range(N) if self.team[j] == k and j not in GK and j != self.owner]))
                    old = int(self.ids[i])
                    self.ids[i] = self.next_id
                    self.info[self.next_id] = dict(team=k, jersey=self.subs_left[k].pop(0), role="player")
                    self.next_id += 1
                    self.pos[i], self.vel[i] = (0.5, 33.5), 0
                    self.log("substitution", i, off=old)

    def kick(self, target, speed, recv=None, shot=False, lift=0.0):
        self.start, self.target = self.ball[:2].copy(), np.array(target, float)
        self.f0, self.T = self.f, max(0.25, np.hypot(*(self.target - self.start)) / speed)
        self.state, self.recv, self.shot, self.lift, self.kicker = "flight", recv, shot, lift, self.owner
        self.owner = None

    def choose(self):
        o, r = self.owner, self.rng
        s = self.dir[self.team[o]]
        goal = np.array([52.5 * s, 0.0])
        dg = np.hypot(*(goal - self.pos[o]))
        if o not in GK and dg < 26 and r.random() < np.interp(dg, [8, 26], [.75, .12]):
            on = r.random() < .42
            out = r.uniform(-3.2, 3.2) if on else r.choice([-1, 1]) * r.uniform(4, 8)
            self.log("shot", o, on_target=bool(on))
            return self.kick((52.8 * s, out), 24, shot=True, lift=r.uniform(.2, 2.2))
        m = [i for i in range(N) if self.team[i] == self.team[o] and i != o]
        opp = self.pos[self.team != self.team[o]]
        best = []
        for i in m:
            v = self.pos[i] - self.pos[o]
            d = np.hypot(*v)
            if d < 4 or d > 45:
                continue
            u = np.clip(((opp - self.pos[o]) @ v) / (d * d), 0, 1)
            lane = np.hypot(*(opp - self.pos[o] - u[:, None] * v).T).min()
            best.append((.8 * min(lane, 5) + .05 * s * v[0] - .05 * abs(d - 15) - (3 if i in GK else 0) + r.gumbel() * .8, i, d, lane))
        _, i, d, lane = max(best) if best else (0, m[1], 10, 1)
        T = d / 14
        err = r.normal(0, .5 + .075 * d + (1.2 if lane < 1.5 else 0), 2)
        self.log("pass", o, to=int(self.ids[i]))
        self.kick(self.pos[i] + self.vel[i] * T * .8 + err, r.uniform(12, 18), recv=i, lift=3.5 * max(0, d - 25) / 20)

    def gain(self, i):
        if self.team[i] != self.poss:
            self.log("turnover", i)
        self.state, self.owner, self.poss = "carry", i, int(self.team[i])
        self.act = self.f + int(self.rng.uniform(.4, 2.6) * self.fps)

    def out(self, last):
        b, other = self.ball[:2], 1 - last
        if abs(b[0]) > 52.5:
            defend = 0 if self.dir[0] * b[0] < 0 else 1
            s = np.sign(b[0])
            if last == defend:
                self.log("corner")
                return self.dead(other, "corner", (52.3 * s, 33.8 * (np.sign(b[1]) or 1)), 26)
            self.log("goal_kick")
            return self.dead(defend, "goal_kick", (47 * s, 4 * self.rng.choice([-1, 1])), 22)
        self.log("throw_in")
        return self.dead(other, "throw_in", (np.clip(b[0], -51, 51), 34 * np.sign(b[1])), 9)

    def step(self):
        r, dt = self.rng, self.dt
        self.wander += -self.wander * dt / 6 + r.normal(0, 1.7 * np.sqrt(dt), (N, 2))
        tgt = self.home()
        cap = np.full(N, 4.5)
        if self.state == "dead":
            cap[:] = 2.4
            if self.kind == "kick_off":
                tgt = self.reset + .15 * self.wander
                cap[:] = 3.2
            self.ball = np.r_[self.spot, 0.0]
            tgt[self.owner], cap[self.owner] = self.spot, 4.0
            if self.f >= self.until and np.hypot(*(self.pos[self.owner] - self.spot)) < 1.2:
                self.log(self.kind + "_taken", self.owner)
                o = self.owner
                if self.kind == "corner":
                    s = np.sign(self.spot[0])
                    self.kick((s * r.uniform(41, 48), r.uniform(-7, 7)), 17, lift=3)
                else:
                    self.choose()
                self.last = int(self.team[o])
        else:
            chase = self.target if self.state == "flight" and not self.shot else self.ball[:2]
            dist = np.hypot(*(self.pos - chase).T)
            for k in (0, 1):
                c = [i for i in np.argsort(dist) if self.team[i] == k and i not in GK]
                n = 2 if k != self.poss else (1 if self.state != "carry" else 0)
                for i in c[:n]:
                    tgt[i], cap[i] = chase, 7.2
                if self.state != "carry" and dist[GK[k]] < 9:
                    tgt[GK[k]], cap[GK[k]] = chase, 5
            if self.state == "flight" and self.recv is not None:
                tgt[self.recv], cap[self.recv] = self.target, 7.2
            if self.state == "carry":
                o = self.owner
                s = self.dir[self.team[o]]
                tgt[o] = self.pos[o] + (6 * s, np.clip(-.1 * self.pos[o][1], -2, 2) + self.wander[o][1] * .5)
                tgt[o] = np.clip(tgt[o], (-51, -33), (51, 33))
                cap[o] = 2.0 if o in GK else 5.2
        want = (tgt - self.pos) * 1.1
        sp = np.hypot(*want.T) + 1e-9
        want *= np.minimum(1, cap / sp)[:, None]
        dv = want - self.vel
        a = np.hypot(*dv.T) + 1e-9
        self.vel += dv * np.minimum(1, 5.0 * dt / a)[:, None]
        diff = self.pos[:, None] - self.pos[None]
        d2 = (diff ** 2).sum(2) + np.eye(N) * 99
        push = (diff * (np.maximum(0, .9 - np.sqrt(d2)) / np.sqrt(d2 + 1e-6))[:, :, None]).sum(1)
        self.pos += self.vel * dt + np.clip(push, -.05, .05)

        if self.state == "carry":
            o = self.owner
            v = self.vel[o]
            h = v / (np.hypot(*v) + 1e-6) if np.hypot(*v) > .3 else np.array([self.dir[self.team[o]], 0.0])
            lead = .7 + .25 * np.sin(self.f * dt * 7)
            self.ball[:2] += (self.pos[o] + h * lead - self.ball[:2]) * min(1, 10 * dt)
            self.ball[2] = 0
            self.last = int(self.team[o])
            opp = np.where(self.team != self.team[o])[0]
            j = opp[np.argmin(np.hypot(*(self.pos[opp] - self.ball[:2]).T))]
            if o not in GK and np.hypot(*(self.pos[j] - self.ball[:2])) < 1.4 and r.random() < .7 * dt:
                if r.random() < .16 and abs(self.ball[0]) < 50:
                    self.log("foul", int(j))
                    self.dead(int(self.team[o]), "free_kick", self.ball[:2].copy(), 24)
                else:
                    self.log("tackle", int(j))
                    self.gain(int(j))
            elif self.f >= self.act:
                self.choose()
        elif self.state == "flight":
            u = (self.f - self.f0) * dt / self.T
            self.ball[:2] = self.start + (self.target - self.start) * min(u, 1)
            self.ball[2] = 4 * self.lift * max(0, u * (1 - u))
            if self.shot and u >= 1:
                k = 1 - self.last
                if abs(self.target[1]) < 3.66 and r.random() < .3:
                    self.score[self.last] += 1
                    self.log("goal", self.kicker, score=list(self.score))
                    self.kickoff(k)
                elif abs(self.target[1]) < 3.66:
                    self.log("save", GK[k])
                    if r.random() < .3:
                        self.last = k
                        self.ball[1] = 5 * np.sign(self.ball[1] or 1)
                        self.out(k)
                    else:
                        self.ball[:2] = self.pos[GK[k]]
                        self.gain(GK[k])
                else:
                    self.out(self.last)
            elif not self.shot:
                if abs(self.ball[0]) > 52.5 or abs(self.ball[1]) > 34:
                    self.out(self.last)
                elif u > .12 and self.ball[2] < 2:
                    d = np.hypot(*(self.pos - self.ball[:2]).T)
                    d[self.kicker] = 99 if u < 1 else d[self.kicker]
                    i = int(np.argmin(d))
                    reach = 1.1 if u >= .9 or i == self.recv else .75
                    if d[i] < reach and (self.team[i] == self.last or u >= .9 or r.random() < .35):
                        if self.team[i] != self.last:
                            self.log("interception", i)
                        self.gain(i)
                    elif u >= 1:
                        self.state, self.lv = "loose", (self.target - self.start) / self.T * .35
        elif self.state == "loose":
            self.ball[:2] += self.lv * dt
            self.lv = self.lv * (1 - .9 * dt)
            d = np.hypot(*(self.pos - self.ball[:2]).T)
            if abs(self.ball[0]) > 52.5 or abs(self.ball[1]) > 34:
                self.out(self.last)
            elif d.min() < 1.1:
                self.gain(int(np.argmin(d)))

    def officials(self):
        b, dt = self.ball[:2], self.dt
        tr = np.array([b[0] * .85, np.clip(b[1] - 10 * (1 if b[1] > -5 else -1), -28, 28)])
        xs = np.sort(self.pos[:, 0])
        ta = np.array([[np.clip(max(xs[-2], b[0]), 0, 52.5), -34.9], [np.clip(min(xs[1], b[0]), -52.5, 0), 34.9]])
        for k, t in enumerate([tr, ta[0], ta[1]]):
            v = (t - self.off[k]) * .9
            self.off[k] += v * min(1, 5.0 / (np.hypot(*v) + 1e-9)) * dt

    def play(self, half, frames):
        self.half, self.f = half, 0
        self.dir = np.array([1, -1]) * (1 if half == 1 else -1)
        self.pos, self.vel, self.wander = np.zeros((N, 2)), np.zeros((N, 2)), np.zeros((N, 2))
        self.ball, self.poss, self.last = np.zeros(3), half - 1, half - 1
        self.off = np.array([[0, -8], [10, -34.9], [-10, 34.9]], float)
        self.kickoff(half - 1)
        self.pos = self.reset.copy()
        P, B, I, O, S = np.zeros((frames, N, 2), np.float32), np.zeros((frames, 3), np.float32), \
            np.zeros((frames, N), np.int16), np.zeros((frames, 3, 2), np.float32), np.zeros(frames, bool)
        for f in range(frames):
            self.f = f
            self.step()
            self.officials()
            P[f], B[f], I[f], O[f], S[f] = self.pos, self.ball, self.ids, self.off, self.state == "dead"
        return dict(half=half, P=P, B=B, I=I, O=O, dead=S, left=0 if half == 1 else 1)


# ------------------------------------------------------------------------------------------------------------ camera
def camera(h, fps, rng):
    """Per-frame rotation and focal length: damped follow of the ball, slow zoom, closer at stoppages."""
    n = len(h["B"])
    R, f = np.zeros((n, 3, 3)), np.zeros(n)
    p, v, z = h["B"][0, :2].astype(float) * .8, np.zeros(2), 0.0
    fl = 3000.0
    for t in range(n):
        goal = h["B"][t, :2] * (.88, .55) + (0, 3)
        v += ((goal - p) * 3.2 - v * 3.2) / fps
        p = p + v / fps
        z += -z / (fps * 8) + rng.normal(0, 45 / np.sqrt(fps))
        fl += ((4000 if h["dead"][t] else 3050) + 4 * abs(p[0]) + z * 3 - fl) / (fps * 2.5)
        fl = float(np.clip(fl, 2300, 6000))
        fw = np.r_[p, 0] - C
        fw /= np.linalg.norm(fw)
        rt = np.cross([0, 0, 1.0], fw)
        rt /= np.linalg.norm(rt)
        R[t], f[t] = np.stack([rt, np.cross(fw, rt), fw]), fl
    return R, f


def homs(R, f):
    """pitch -> image homographies."""
    M = np.stack([R[:, :, 0], R[:, :, 1], -(R @ C)], 2)
    K = np.zeros_like(M)
    K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = f, f, 960, 540, 1
    return K @ M


def project(R, f, X):
    """X (n, k, 3) -> px (n, k, 2), depth (n, k)."""
    c = np.einsum("nij,nkj->nki", R, X - C)
    d = np.maximum(c[..., 2], .1)
    return np.stack([960 + f[:, None] * c[..., 0] / d, 540 + f[:, None] * c[..., 1] / d], 2), c[..., 2]


def unproject(Hi, p):
    q = np.einsum("nij,nkj->nki", Hi, np.concatenate([p, np.ones(p.shape[:2] + (1,))], 2))
    return q[..., :2] / q[..., 2:]


def smooth(a, ok, w=8):
    """Centred mean over visible frames (GSR's bbox_pitch is bbox_pitch_raw smoothed)."""
    n = len(a)
    c = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(np.where(ok[..., None], a, 0), 0)])
    m = np.concatenate([np.zeros((1,) + ok.shape[1:]), np.cumsum(ok, 0)])
    lo, hi = np.maximum(np.arange(n) - w, 0), np.minimum(np.arange(n) + w + 1, n)
    return (c[hi] - c[lo]) / np.maximum(m[hi] - m[lo], 1)[..., None]


def observe(h, fps, seed):
    """Boxes and pitch positions of 22 players, 3 officials and the ball for a half."""
    rng = np.random.default_rng(seed)
    R, f = camera(h, fps, rng)
    n = len(f)
    G = np.concatenate([h["P"], h["O"], h["B"][:, None, :2]], 1).astype(float)           # n, 26, 2
    foot = np.concatenate([G, np.zeros((n, 26, 1))], 2)
    foot[:, 25, 2] = -h["B"][:, 2]
    head = foot.copy()
    ht = np.r_[rng.normal(1.83, .06, 25), .22]
    head[:, :, 2] -= ht
    pf, d = project(R, f, foot)
    ph, _ = project(R, f, head)
    sp = np.zeros((n, 26))
    sp[1:] = np.hypot(*np.moveaxis(np.diff(G, axis=0), 2, 0)) * fps
    gait = .40 + .05 * np.minimum(sp, 7) / 7 * (1 + np.sin(np.arange(n)[:, None] * 2 * np.pi * 1.6 / fps + np.arange(26)))
    hh = np.maximum(pf[..., 1] - ph[..., 1], 6)
    ww = hh * gait
    ww[:, 25] = hh[:, 25] = np.maximum(hh[:, 25], 10)
    jit = rng.normal(0, .5, (n, 26, 4))
    x0, y1 = pf[..., 0] - ww / 2 + jit[..., 0], pf[..., 1] + jit[..., 1]
    x1, y0 = x0 + ww + jit[..., 2], y1 - hh + jit[..., 3]
    cx0, cx1, cy0, cy1 = np.clip(x0, 0, 1920), np.clip(x1, 0, 1920), np.clip(y0, 0, 1080), np.clip(y1, 0, 1080)
    ok = (d > 1) & ((cx1 - cx0) * (cy1 - cy0) > .45 * (x1 - x0) * (y1 - y0)) & (cx1 - cx0 >= 3) & (cy1 - cy0 >= 3)
    t = 0                                                                                # the ball is hidden now and then
    while t < n:
        t += int(rng.exponential(14) * fps)
        ok[t:t + int(rng.exponential(.4) * fps) + 1, 25] = False
    box = np.rint(np.stack([cx0, cy0, cx1, cy1], 2)).astype(int)
    H = homs(R, f)
    Hi = np.linalg.inv(H)
    raw = np.concatenate([unproject(Hi, np.stack([bx, box[..., 3]], 2).astype(float))
                          for bx in (box[..., 0], box[..., 2], (box[..., 0] + box[..., 2]) / 2)], 2)
    # a substituted player's smoothing must not reach across the change of track id
    ids = np.concatenate([h["I"], np.tile([REF, AR1, AR2, BALL], (n, 1))], 1)
    sm = smooth(raw, ok)
    chg = np.argwhere(np.diff(ids, axis=0) != 0)
    for tt, k in chg:
        a, b = max(0, tt - 8), min(n, tt + 10)
        sm[a:b, k] = raw[a:b, k]
    return dict(R=R, f=f, H=H, box=box, ok=ok, raw=raw, sm=sm, ids=ids)


def lines_of(H):
    out = {}
    for name, (a, b) in PITCH.items():
        p = np.linspace(a, b, 41)
        c = np.c_[p, np.ones(41)] @ H.T
        m = c[:, 2] > 1e-6 if H[2] @ (0, 0, 1) > 0 else c[:, 2] != 0
        q = c[:, :2] / c[:, 2:] / (1920, 1080)
        m &= (q >= 0).all(1) & (q <= 1).all(1)
        q = q[m]
        if len(q) >= 2:
            q = q[np.unique(np.linspace(0, len(q) - 1, min(6, len(q))).astype(int))]
            out[name] = [{"x": round(float(x), 5), "y": round(float(y), 5)} for x, y in q]
    for name, cx in (("Circle central", 0.0), ("Circle left", -41.5), ("Circle right", 41.5)):
        th = np.linspace(0, 2 * np.pi, 60, endpoint=False)
        p = np.c_[cx + 9.15 * np.cos(th), 9.15 * np.sin(th)]
        if cx:
            p = p[np.abs(p[:, 0]) < 36]
        c = np.c_[p, np.ones(len(p))] @ H.T
        q = c[:, :2] / c[:, 2:] / (1920, 1080)
        q = q[(q >= 0).all(1) & (q <= 1).all(1)]
        if len(q) >= 3:
            q = q[np.unique(np.linspace(0, len(q) - 1, min(8, len(q))).astype(int))]
            out[name] = [{"x": round(float(x), 5), "y": round(float(y), 5)} for x, y in q]
    return out


def pitch_dict(v):
    k = ("x_bottom_left", "y_bottom_left", "x_bottom_right", "y_bottom_right", "x_bottom_middle", "y_bottom_middle")
    return {a: round(float(b), 4) for a, b in zip(k, v)}


def write_clip(a):
    out, num, half, s0, o, info, left, fps, per = a
    name = f"SNGS-{num}"
    n = len(o["f"])
    anns, images, k = [], [], 0

    def add(**kw):
        nonlocal k
        k += 1
        anns.append({"id": f"2{num}{k:06d}", **kw})
    tracks = set()
    for t in range(n):
        iid = f"2{num}{t + 1:06d}"
        images.append({"is_labeled": True, "image_id": iid, "file_name": f"{t + 1:06d}.jpg", "height": 1080, "width": 1920,
                       "has_labeled_person": True, "has_labeled_pitch": True, "has_labeled_camera": True,
                       "ignore_regions_y": [], "ignore_regions_x": []})
        for j in np.flatnonzero(o["ok"][t]):
            tid = int(o["ids"][t, j])
            tracks.add(tid)
            if j < 22:
                m = info[tid]
                cat = 2 if m["role"] == "goalkeeper" else 1
                att = {"role": m["role"], "jersey": str(m["jersey"]), "team": "left" if m["team"] == left else "right"}
            else:
                cat, att = (4, {"role": "ball", "jersey": None, "team": None}) if j == 25 else \
                    (3, {"role": "referee", "jersey": None, "team": None})
            x0, y0, x1, y1 = (int(v) for v in o["box"][t, j])
            add(image_id=iid, track_id=tid, supercategory="object", category_id=cat, attributes=att,
                bbox_image={"x": x0, "y": y0, "x_center": (x0 + x1) / 2, "y_center": (y0 + y1) / 2, "w": x1 - x0, "h": y1 - y0},
                bbox_pitch=pitch_dict(o["sm"][t, j]), bbox_pitch_raw=pitch_dict(o["raw"][t, j]))
        add(image_id=iid, supercategory="pitch", category_id=5, lines=lines_of(o["H"][t]))
    sec = s0 / fps

    def clock(x):
        return f"{half} - {int(x // 60):02d}:{int(x % 60):02d}"
    cats = [{"supercategory": "object", "id": i, "name": nm} for i, nm in ((1, "player"), (2, "goalkeeper"), (3, "referee"), (4, "ball"))]
    cats += [{"supercategory": "pitch", "id": 5, "name": "pitch", "lines": list(PITCH) + ["Circle central", "Circle left", "Circle right"]},
             {"supercategory": "camera", "id": 6, "name": "camera"}, {"supercategory": "object", "id": 7, "name": "other"}]
    d = {"info": {"version": "1.3", "game_id": "mock", "id": str(num), "num_tracklets": str(len(tracks)),
                  "action_position": str(int(sec * 1000)), "action_class": "Mock", "visibility": "visible",
                  "game_time_start": clock(sec), "game_time_stop": clock(sec + n / fps), "clip_start": str(int(sec * 1000)),
                  "clip_stop": str(int((sec + n / fps) * 1000)), "name": name, "im_dir": "img1", "frame_rate": fps, "seq_length": n,
                  "im_ext": ".jpg", "synthetic": True},
         "images": images, "annotations": anns, "categories": cats}
    p = out / "valid" / name / "Labels-GameState.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, separators=(",", ":")), encoding="utf8")
    return {"name": name, "half": half, "first_frame": s0 + 1, "frames": n, "start_s": round(sec, 2), "objects": int(o["ok"].sum()),
            "bytes": p.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "mock_match")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--half_min", type=float, nargs=2, default=[48, 50], help="minutes per half, stoppage time included")
    ap.add_argument("--clip_s", type=int, default=30)
    ap.add_argument("--first", type=int, default=500, help="first clip number (real GSR uses 021-200)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    m = Match(a.fps, a.seed)
    num, index, per = a.first, [], a.fps * a.clip_s
    halves = [m.play(h + 1, int(a.half_min[h] * 60 * a.fps)) for h in (0, 1)]
    print("simulated:", m.score, len(m.events), "events", flush=True)
    for h in halves:
        o = observe(h, a.fps, a.seed + h["half"])
        jobs = []
        for s0 in range(0, len(o["f"]), per):
            jobs.append((a.out, num, h["half"], s0, {k: v[s0:s0 + per] for k, v in o.items()}, m.info, h["left"], a.fps, per))
            num += 1
        with Pool(a.procs) as po:
            index += po.map(write_clip, jobs, chunksize=1)
    tally = {}
    for e in m.events:
        tally[e["type"]] = tally.get(e["type"], 0) + 1
    (a.out / "events.json").write_text(json.dumps(m.events))
    (a.out / "match.json").write_text(json.dumps({
        "synthetic": True, "fps": a.fps, "half_min": a.half_min, "score_A_B": m.score, "left_team": {"1": "A", "2": "B"},
        "players": {str(k): {**v, "team": "AB"[v["team"]]} for k, v in m.info.items()},
        "officials": {str(REF): "referee", str(AR1): "assistant", str(AR2): "assistant"}, "ball": BALL,
        "events": tally, "clips": index}, indent=1))
    (a.out / "valid" / "sequences_info.json").write_text(json.dumps(
        {"version": "1.3", "valid": [{"id": i, "name": c["name"], "n_frames": c["frames"]} for i, c in enumerate(index)]}, indent=1))
    print(len(index), "clips,", sum(c["frames"] for c in index), "frames,", sum(c["objects"] for c in index), "objects,",
          round(sum(c["bytes"] for c in index) / 1e9, 2), "GB", tally)


if __name__ == "__main__":
    main()
