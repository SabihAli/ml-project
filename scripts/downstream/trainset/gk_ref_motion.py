"""
gk_ref_motion.py -- goalkeeper or referee from how a track moves (docs/plans/FULL_MATCH_PLAN.md step 5), checked on GSR.

Every track whose GSR majority role is goalkeeper or referee (tracks from role_autolabel/autolabel.py's cache: our detector's
boxes matched to GSR, pitch positions from the adopted calibration). Per track:
  speed   metres per second along its pitch path, positions median-smoothed over 9 frames, steps over gaps > 5 frames skipped
  box     share of positions inside an 18-yard box (|x| >= 36, |y| <= 20.16)
  touch   share of positions within 4 m of a touchline (|y| >= 30): linesmen
Rule: goalkeeper when box >= B and speed <= S (thresholds chosen on select tracks, frozen for test); everything else referee.
Scored per track and per box, against the kit-group labeller (gkref.decide) on the same tracks.

    python scripts/downstream/trainset/gk_ref_motion.py
"""
import itertools
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in ("scripts/downstream/calibration", "scripts/downstream/tracker", "scripts/downstream/role_autolabel",
          "scripts/downstream/jersey_ocr"):
    sys.path.insert(0, str(ROOT / p))
FPS = 25.0
MIN_POS = 25


def feats(v):
    """speed (m/s), box share, touchline share from a track's per-box positions (xyb, pos = frame index)."""
    pts = [(f, xy) for f, xy in zip(v["pos"], v["xyb"]) if xy is not None]
    if len(pts) < MIN_POS:
        return None
    f = np.array([p[0] for p in pts], float)
    xy = np.array([p[1] for p in pts], float)
    k = 4
    sm = np.array([np.median(xy[max(0, i - k): i + k + 1], 0) for i in range(len(xy))])
    d = np.linalg.norm(np.diff(sm, axis=0), axis=1)
    df = np.diff(f)
    ok = (df > 0) & (df <= 5)
    t = df[ok].sum() / FPS
    speed = d[ok].sum() / t if t > 0 else 0.0
    box = float(np.mean((np.abs(xy[:, 0]) >= 36) & (np.abs(xy[:, 1]) <= 20.16)))
    touch = float(np.mean(np.abs(xy[:, 1]) >= 30))
    return dict(speed=speed, dist=float(d[ok].sum()), secs=float(t), box=box, touch=touch, n=len(v["boxes"]))


def rule(F, B, S):
    return "goalkeeper" if F["box"] >= B and F["speed"] <= S else "referee"


def main():
    import autolabel as al
    import calib_replay as cr
    import gkref
    data = [al.prepare(("select", s)) for s in cr.SELECT] + [al.prepare(("test", s)) for s in cr.TEST]
    rows = []
    minis = defaultdict(list)
    for split, s, tr in data:
        minis[split, gkref.game_of(s)].append((s, tr, al.label(tr, **gkref.BASE)))
    kitg = {}
    for mini in minis.values():
        kitg.update(gkref.decide(mini, {}, **dict(link=0.25, num=1.01, conc=2, goal=0.3, touch=0.2, crowd=4)))
    for split, s, tr in data:
        for t, v in tr.items():
            g = Counter(b[0] for b in v["boxes"] if b is not None)
            if not g:
                continue
            gr, m = g.most_common(1)[0]
            if gr not in ("goalkeeper", "referee") or m < 0.8 * sum(g.values()):
                continue
            F = feats(v)
            if F is None:
                continue
            rows.append(dict(split=split, seq=s, track=t, gt=gr, kit=kitg.get((s, t)), **F))
    L = ["# Goalkeeper or referee from track motion (GSR tracks with a goalkeeper / referee majority)", ""]
    for gr in ("goalkeeper", "referee"):
        r = [x for x in rows if x["gt"] == gr]
        q = lambda k: np.percentile([x[k] for x in r], [10, 50, 90]).round(2).tolist()  # noqa: E731
        L.append(f"- {gr}: {len(r)} tracks; speed m/s p10/50/90 {q('speed')}; box share {q('box')}; touchline share {q('touch')}")
    sel = [x for x in rows if x["split"] == "select"]

    def acc(rs, f, w=False):
        wt = [x["n"] if w else 1 for x in rs]
        return sum(wi for wi, x in zip(wt, rs) if f(x) == x["gt"]) / max(1, sum(wt))

    best = max(itertools.product((0.2, 0.3, 0.4, 0.5, 0.6, 0.7), (0.8, 1.0, 1.2, 1.5, 2.0, 99.0)),
               key=lambda bs: (acc(sel, lambda x: rule(x, *bs), True), -bs[1]))
    L += ["", f"Rule chosen on select: goalkeeper when box share >= {best[0]} and speed <= {best[1]} m/s.", "",
          "| method | split | tracks right | boxes right | goalkeeper P / R (boxes) | referee P / R (boxes) |", "|---|---|---|---|---|---|"]
    meths = {"motion rule": lambda x: rule(x, *best), "box share only": lambda x: rule(x, best[0], 99.0),
             "kit groups (gkref, current)": lambda x: x["kit"] or "player"}
    for name, f in meths.items():
        for sp in ("select", "test"):
            rs = [x for x in rows if x["split"] == sp]
            pr = defaultdict(float)
            for x in rs:
                p = f(x)
                pr["pred", p] += x["n"]
                pr["gt", x["gt"]] += x["n"]
                pr["tp", p] += x["n"] * (p == x["gt"])
            pp = lambda r: f"{pr['tp', r] / max(1, pr['pred', r]):.1%} / {pr['tp', r] / max(1, pr['gt', r]):.1%}"  # noqa: E731
            L.append(f"| {name} | {sp} | {acc(rs, f):.1%} of {len(rs)} | {acc(rs, f, True):.1%} | {pp('goalkeeper')} | {pp('referee')} |")
    md = "\n".join(L)
    print(md)
    out = ROOT / "data/outputs/downstream/trainset/gk_ref_motion.md"
    out.write_text(md + "\n", encoding="utf-8")
    pickle.dump(rows, open(out.with_suffix(".pkl"), "wb"))


if __name__ == "__main__":
    main()
