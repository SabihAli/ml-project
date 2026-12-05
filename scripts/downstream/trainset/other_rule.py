"""
other_rule.py -- "other" (stewards, ball boys, staff) from position, checked on GSR (docs/plans/FULL_MATCH_PLAN.md step 5).

Rule: a track with >= MIN_POS pitch positions, more than SHARE of them outside the lines by more than MARGIN m, is "other".
For every track it fires on: its GSR role per box (boxes matched to a GSR person), or none (no GSR person at that box).
Grid over SHARE and MARGIN on select, frozen for test. Tracks from role_autolabel/autolabel.py's cache.

    python scripts/downstream/trainset/other_rule.py
"""
import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in ("scripts/downstream/calibration", "scripts/downstream/tracker", "scripts/downstream/role_autolabel"):
    sys.path.insert(0, str(ROOT / p))
MIN_POS = 25


def is_other(v, share, margin):
    xy = np.array([q for q in v["xyb"] if q is not None], float).reshape(-1, 2)
    if len(xy) < MIN_POS:
        return False
    out = (np.abs(xy[:, 0]) > 52.5 + margin) | (np.abs(xy[:, 1]) > 34 + margin)
    return out.mean() > share


def main():
    import autolabel as al
    import calib_replay as cr
    data = [al.prepare(("select", s)) for s in cr.SELECT] + [al.prepare(("test", s)) for s in cr.TEST]
    gt_other = {sp: sum(1 for d in data if d[0] == sp for v in d[2].values() for b in v["boxes"] if b and b[0] == "other")
                for sp in ("select", "test")}
    print("GSR boxes labelled other (matched to our boxes):", gt_other)

    def run(sp, share, margin):
        c = Counter()
        for split, s, tr in data:
            if split != sp:
                continue
            for v in tr.values():
                if is_other(v, share, margin):
                    for b in v["boxes"]:
                        c[b[0] if b else "no GSR person"] += 1
        return c

    def prec(c):
        n = sum(c.values())
        return (c["other"] + c["no GSR person"]) / max(1, n), n

    best = max(itertools.product((0.5, 0.8, 0.9), (0.0, 1.0, 2.0)),
               key=lambda p: (prec(run("select", *p))[0] >= 0.98, prec(run("select", *p))[1]))
    for sp in ("select", "test"):
        for p in ((0.8, 1.0), best):
            c = run(sp, *p)
            pr, n = prec(c)
            print(f"{sp} share > {p[0]}, margin {p[1]} m: {n} boxes; not a player/goalkeeper/referee {pr:.1%}; {dict(c)}")


if __name__ == "__main__":
    main()
