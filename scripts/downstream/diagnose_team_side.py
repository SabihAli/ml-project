"""
diagnose_team_side.py -- docs/plans/DOWNSTREAM_IMPROVEMENT_PLAN.md step 1: why team sides come out swapped.

For each test sequence, over the role fit window (first 250 frames) and over the whole clip, from the GROUND TRUTH:
mean pitch x of each GT team's players, their 10th-percentile x (the players nearest the left goal), and where each team's
goalkeeper stands. From the PREDICTIONS (gshota_live.py variant C): mean x of the players we called left / right
in the fit window, and team accuracy. A swap is explained when GT's left team does NOT have the lower mean x in
the fit window.

    python scripts/downstream/diagnose_team_side.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "pipeline_improvement_1" / "phase3d"))
import diagnose_identity_loss as dil  # noqa: E402
from gsr_pipeline.evaluate import load_gt, load_preds  # noqa: E402

FIT = 250
PRED = dil.OUT / "C_student_t2ball"


def main() -> None:
    rows = []
    for s in dil.TEST:
        gt = load_gt(ROOT / "data" / "gsr" / "valid" / s / "Labels-GameState.json")
        pr = load_preds(PRED / s / "predictions.json")
        gt["nid"], pr["nid"] = gt["image_id"].map(dil.nid), pr["image_id"].map(dil.nid)
        f0 = gt["nid"].min()
        r = {"seq": s}
        for scope, g in (("fit", gt[gt["nid"] < f0 + FIT]), ("all", gt)):
            pl = g[(g["role"] == "player") & g["x"].notna()]
            for t in ("left", "right"):
                x = pl[pl["team"] == t]["x"]
                r[f"{scope}_{t}_mean"] = x.mean()
                r[f"{scope}_{t}_deep"] = x.quantile(0.1)
            gk = g[(g["role"] == "goalkeeper") & g["x"].notna()]
            for t in ("left", "right"):
                x = gk[gk["team"] == t]["x"]
                r[f"{scope}_gk_{t}"] = x.mean() if len(x) else np.nan
                r[f"{scope}_gk_{t}_frames"] = g[(g["role"] == "goalkeeper") & (g["team"] == t)]["nid"].nunique()
        pf = pr[(pr["nid"] < f0 + FIT) & (pr["role"] == "player") & pr["x"].notna()]
        for t in ("left", "right"):
            r[f"pred_{t}_mean"] = pf[pf["team"] == t]["x"].mean()
        m = dil.match(gt, pr)
        gm, pm = gt.loc[list(m.values())].reset_index(drop=True), pr.loc[list(m)].reset_index(drop=True)
        k = (gm["role"] == "player") & gm["team"].notna()
        r["team_acc"] = (gm.loc[k, "team"] == pm.loc[k, "team"]).mean()
        rows.append(r)
    d = pd.DataFrame(rows)
    f = lambda v: "" if pd.isna(v) else f"{v:+.1f}"  # noqa: E731
    L = ["# Team side diagnosis (step 1)", "",
         f"Pitch x in metres (left goal at -52.5). Fit window = first {FIT} frames. GT columns from the labels; "
         "`mean rule ok` = GT's left team has the lower mean player x in the fit window (what our rule assumes).", "",
         "| seq | team acc | fit: GT left / right mean x | mean rule ok | fit: GT left / right p10 x (leftmost players) | "
         "deep rule ok | fit: GT keeper left / right x (frames) | whole clip: GT left / right mean x |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        mean_ok = r["fit_left_mean"] < r["fit_right_mean"]
        deep_ok = r["fit_left_deep"] < -r["fit_right_deep"] * -1 if False else \
            (r["fit_left_deep"] + 52.5) < (52.5 - r["fit_right_deep"])
        L.append(f"| {r['seq']} | {r['team_acc']:.1%} | {f(r['fit_left_mean'])} / {f(r['fit_right_mean'])} | "
                 f"{'yes' if mean_ok else '**no**'} | {f(r['fit_left_deep'])} / {f(r['fit_right_deep'])} | "
                 f"{'yes' if deep_ok else '**no**'} | {f(r['fit_gk_left'])} ({r['fit_gk_left_frames']}) / "
                 f"{f(r['fit_gk_right'])} ({r['fit_gk_right_frames']}) | {f(r['all_left_mean'])} / "
                 f"{f(r['all_right_mean'])} |")
    md = "\n".join(L) + "\n"
    print(md)
    out = ROOT / "data" / "outputs" / "downstream" / "team_side"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(md, encoding="utf-8")
    d.to_csv(out / "team_side.csv", index=False)


if __name__ == "__main__":
    main()
