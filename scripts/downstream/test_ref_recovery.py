"""
test_ref_recovery.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 2: the three kit fixes plus referee recovery
(kit_roles.KitRoles split_ref), on GT boxes, positions and tracks, as test_kit_fixes.py. Configs chosen on select
by role + team accuracy, frozen for test.

    python scripts/downstream/test_ref_recovery.py
"""

from __future__ import annotations

import itertools
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "ball_temporal"))
import test_kit_fixes as tkf  # noqa: E402
from kit_roles import KitRoles  # noqa: E402
from gsr_io import discover  # noqa: E402

CONFIGS = [("today", dict()), ("three fixes", dict(R=2.0, l_weight=0.0, per_track=True))] +           [(f"R {r}, L {lw}, track, split {sp}", dict(R=r, l_weight=lw, per_track=True, split_ref=sp))
           for r, lw, sp in itertools.product((1.5, 2.0, 3.0), (0.25, 0.5), (None, 0.75, 1.5))] +           [(f"R {r}, L {lw}, track, split {sp}", dict(R=r, l_weight=lw, per_track=True, split_ref=sp))
           for r, lw, sp in itertools.product((1.5, 2.0, 3.0), (0.0,), (0.75, 1.5))]
OUT = tkf.OUT.parent / "ref_recovery"


def one(job):
    name, path, split = job
    cfg = yaml.safe_load((ROOT / "gsr_pipeline" / "configs" / "default.yaml").read_text())["athlete_roles"]
    desc, keep = tkf.load(Path(path))
    pos = np.array([r[0] for r in keep])
    xy = np.array([(r[5], r[6]) for r in keep])
    fit = pos < tkf.FIT
    idx = np.flatnonzero(~fit)
    res = {}
    for n, kw in CONFIGS:
        kr = KitRoles(cfg, **kw).fit(desc[fit], xy[fit], pos[fit])
        pred = kr.predict(desc[idx], xy[idx], [keep[i][7] for i in idx])
        res[n] = tkf.score(pred, [keep[i] for i in idx])
    return name, split, res


def main() -> None:
    refs = [r for r in discover(ROOT / "data" / "gsr") if r.split in ("select", "test")]
    with Pool(12) as p:
        out = p.map(one, [(r.name, r.container, r.split) for r in refs])
    by = {sp: {n: res for n, s, res in out if s == sp} for sp in ("select", "test")}
    m = lambda sp, k, met: float(np.nanmean([by[sp][s][k][met] for s in by[sp]]))  # noqa: E731
    split_cfgs = [n for n, _ in CONFIGS if n.startswith("R ")]
    best = max(split_cfgs, key=lambda k: m("select", k, "role_team"))
    met = ("role", "p2ref", "ref_recall", "team", "role_team")
    L = ["# Referee recovery on GT boxes (step 2)", "", "Chosen on select by role + team accuracy, frozen for test.", "",
         "| config | select role+team | test role | test players->referee | test referee recall | test team | "
         "test role+team |", "|---|---|---|---|---|---|---|"]
    for n, _ in CONFIGS:
        mark = " **(chosen)**" if n == best else ""
        L.append(f"| {n}{mark} | {m('select', n, 'role_team'):.1%} | " +
                 " | ".join(f"{m('test', n, x):.1%}" for x in met) + " |")
    L += ["", f"## Per test sequence: referee recall, today / three fixes / {best}", "",
          "| seq | today | three fixes | chosen | role+team today | chosen |", "|---|---|---|---|---|---|"]
    for s in sorted(by["test"]):
        r = by["test"][s]
        L.append(f"| {s} | {r['today']['ref_recall']:.1%} | {r['three fixes']['ref_recall']:.1%} | "
                 f"{r[best]['ref_recall']:.1%} | {r['today']['role_team']:.1%} | {r[best]['role_team']:.1%} |")
    md = "\n".join(L) + "\n"
    print(md)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
