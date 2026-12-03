"""
side_whole_clip.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 1: name team sides from the WHOLE clip instead of the
first 250 frames. On gshota_live.py's variant C predictions: if the players we called left have the higher mean
pitch x over the whole clip, swap left/right for every detection; re-score GS-HOTA (jersey ignored, evaluate.py
unchanged). Clusters, roles and tracks are untouched: only the side naming changes.

    python scripts/downstream/side_whole_clip.py
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "pipeline_improvement_1" / "phase3d"))
import diagnose_identity_loss as dil  # noqa: E402
from gsr_pipeline.evaluate import load_gt, load_preds  # noqa: E402

PRED = dil.OUT / "C_student_t2ball"


def one(s):
    gt = load_gt(ROOT / "data" / "gsr" / "valid" / s / "Labels-GameState.json")
    pr = load_preds(PRED / s / "predictions.json")
    pl = pr[pr["role"] == "player"]
    ml, mr = pl[pl["team"] == "left"]["x"].mean(), pl[pl["team"] == "right"]["x"].mean()
    swap = ml > mr
    q = pr.copy()
    if swap:
        q["team"] = q["team"].map({"left": "right", "right": "left"}).where(q["team"].notna(), None)
    return s, swap, mr - ml, dil.hota(gt, pr, False)["gs_hota"], dil.hota(gt, q, False)["gs_hota"]


def main():
    with Pool(15) as p:
        res = sorted(p.map(one, dil.TEST))
    L = ["# Side named from the whole clip (step 1)", "", "| seq | whole-clip margin (m) | swapped | GS-HOTA before | after |",
         "|---|---|---|---|---|"]
    L += [f"| {s} | {m:+.1f} | {'**yes**' if sw else ''} | {b:.2%} | {a:.2%} |" for s, sw, m, b, a in res]
    L += ["", f"Mean: {np.mean([r[3] for r in res]):.2%} -> {np.mean([r[4] for r in res]):.2%}; w/o SNGS-050: "
          f"{np.mean([r[3] for r in res if r[0] != 'SNGS-050']):.2%} -> {np.mean([r[4] for r in res if r[0] != 'SNGS-050']):.2%}"]
    md = "\n".join(L) + "\n"
    print(md)
    (ROOT / "data" / "outputs" / "downstream" / "team_side" / "side_whole_clip.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
