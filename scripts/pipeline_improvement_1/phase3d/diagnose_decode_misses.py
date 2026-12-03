"""
diagnose_decode_misses.py -- Phase 3d step 1b: on select, why the live decode (W 25, L 2, Phase 3b knobs) misses
balls that are among a frame's top-5 candidates. Each labelled ball frame is one of: hit; no candidate on the
ball (detector miss); ball in top 5 but the decode output nothing; ball in top 5 but the decode output another
candidate (rank of the ball and of the chosen one, and their confidences).

    python scripts/pipeline_improvement_1/phase3d/diagnose_decode_misses.py --cands fuse_t2m_s1920_ft+t1_r34_a0.7
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "phase3b"))
import decode_trajectory as dt  # noqa: E402
import live_decode_ceiling as ldc  # noqa: E402
import trajectory_pass as tp  # noqa: E402

MATCH = 15.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--split", default="select")
    ap.add_argument("--thr", type=float, default=0.002)
    a = ap.parse_args()
    c, g = tp.load(ldc.CANDS / a.cands / f"{a.split}.json")
    arrs = {s: dt.arrays(fr, cs) for s, (fr, cs) in c.items()}
    with Pool(12) as pool:
        wins = ldc.decode_live(arrs, 25, 2, pool)
    preds = ldc.live_preds(wins, a.thr)
    cnt, ranks, confs = collections.Counter(), collections.Counter(), {"ball": [], "chosen": [], "none_ball": []}
    for s, (fr, cs) in c.items():
        for f, cc in zip(fr, cs):
            balls = g[s][f]
            if not balls:
                continue
            d = lambda x, y: min(np.hypot(x - bx, y - by) for bx, by in balls)  # noqa: E731
            cc = sorted(cc, key=lambda z: -z[2])
            on = [i for i, (x, y, p) in enumerate(cc) if d(x, y) <= MATCH]
            p = preds[s].get(f)
            if p is not None and d(p[0], p[1]) <= MATCH:
                cnt["hit"] += 1
            elif not on:
                cnt["no candidate on ball"] += 1
            elif p is None:
                cnt["ball in top 5, decode output none"] += 1
                confs["none_ball"].append(cc[on[0]][2])
                ranks[("none", on[0] + 1)] += 1
            else:
                cnt["ball in top 5, decode chose another"] += 1
                ch = min(range(len(cc)), key=lambda i: np.hypot(cc[i][0] - p[0], cc[i][1] - p[1]))
                ranks[(f"ball rank {on[0] + 1}", f"chosen rank {ch + 1}")] += 1
                confs["ball"].append(cc[on[0]][2]); confs["chosen"].append(cc[ch][2])
    n = sum(cnt.values())
    L = [f"# Live decode misses: `{a.cands}`, {a.split}, W 25, L 2, thr {a.thr}", "", "| outcome | frames | share |",
         "|---|---|---|"] + [f"| {k} | {v} | {v / n:.2%} |" for k, v in cnt.most_common()]
    L += ["", "| ranks | frames |", "|---|---|"] + [f"| {k} | {v} |" for k, v in ranks.most_common(12)]
    L += ["", "median conf: " + ", ".join(f"{k} {np.median(v):.3f} (n {len(v)})" for k, v in confs.items() if v)]
    print("\n".join(L))
    out = ldc.OUT.parent / "diagnose_decode_misses"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.cands}_{a.split}.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
