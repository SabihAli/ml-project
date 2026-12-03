"""
side_signals_gt.py -- docs/plans/DOWNSTREAM_IMPROVEMENT_PLAN.md step 1: which signal names the team sides, tested
on GROUND TRUTH positions and teams in the 250-frame fit window (so only the signal is tested, not our classifier).

Per frame, the "active goal" is the end the outfield players are nearer on average.
  mean       today's rule: the team with the lower mean x is left (one decision per window)
  last_man   offside line: the outfield player nearest the active goal is almost always a defender. Vote per frame.
  goal_side  marking: for each pair of opponents within 3 m in the active half, the one nearer the active goal
             is the defender. Vote per pair.
A vote for "team T defends the left goal" counts for T = left. Per sequence: the share of votes that are right,
and whether the majority names the sides correctly.

    python scripts/downstream/side_signals_gt.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "pipeline_improvement_1" / "phase3d"))
import diagnose_identity_loss as dil  # noqa: E402
from gsr_pipeline.evaluate import load_gt  # noqa: E402

FIT, PAIR_M = 250, 3.0


def main() -> None:
    L = ["# Side signals on GT (step 1)", "", f"Fit window {FIT} frames. Votes right / total; `ok` = majority right.", "",
         "| seq | mean rule margin (m) | mean ok | last man right | ok | goal side right | ok |",
         "|---|---|---|---|---|---|---|"]
    tot = {"mean": 0, "last": 0, "pair": 0}
    for s in dil.TEST:
        gt = load_gt(ROOT / "data" / "gsr" / "valid" / s / "Labels-GameState.json")
        gt["nid"] = gt["image_id"].map(dil.nid)
        g = gt[(gt["nid"] < gt["nid"].min() + FIT) & (gt["role"] == "player") & gt["team"].isin(["left", "right"])
               & gt["x"].notna()]
        ml, mr = g[g["team"] == "left"]["x"].mean(), g[g["team"] == "right"]["x"].mean()
        mean_ok = ml < mr
        last, pair = [0, 0], [0, 0]
        for _, fr in g.groupby("nid"):
            if fr["team"].nunique() < 2:
                continue
            goal = -52.5 if fr["x"].mean() < 0 else 52.5           # active goal
            defends_left_goal = goal < 0
            d = np.abs(fr["x"].values - goal)
            team = fr["team"].values
            # last man: nearest outfield player to the active goal defends it
            right = (team[np.argmin(d)] == "left") == defends_left_goal
            last[0] += right
            last[1] += 1
            xy = fr[["x", "y"]].values
            for i in range(len(fr)):
                for j in range(i + 1, len(fr)):
                    if team[i] == team[j] or np.hypot(*(xy[i] - xy[j])) > PAIR_M or d[i] > 52.5 or d[j] > 52.5:
                        continue
                    k = i if d[i] < d[j] else j                      # goal-side player
                    pair[0] += (team[k] == "left") == defends_left_goal
                    pair[1] += 1
        lo, po = last[0] * 2 > last[1], pair[0] * 2 > pair[1]
        tot["mean"] += mean_ok
        tot["last"] += lo
        tot["pair"] += po
        L.append(f"| {s} | {mr - ml:+.1f} | {'yes' if mean_ok else '**no**'} | {last[0]}/{last[1]} "
                 f"({last[0] / max(last[1], 1):.0%}) | {'yes' if lo else '**no**'} | {pair[0]}/{pair[1]} "
                 f"({pair[0] / max(pair[1], 1):.0%}) | {'yes' if po else '**no**'} |")
    L += ["", f"Sequences named correctly: mean {tot['mean']}/15, last man {tot['last']}/15, goal side {tot['pair']}/15."]
    md = "\n".join(L) + "\n"
    print(md)
    out = ROOT / "data" / "outputs" / "downstream" / "team_side"
    out.mkdir(parents=True, exist_ok=True)
    (out / "side_signals_gt.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
