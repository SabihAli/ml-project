"""
side_range_rule.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 1, the user's range rule (2026-11-22).

Per frame, each team's horizontal range = [leftmost, rightmost] outfield player x. A frame is AMBIGUOUS when the two
ranges overlap a lot (overlap / union >= IOU) AND both lie in one half (the union of the ranges does not cross the
halfway line). Every frame votes with today's mean rule (lower mean x = left). Decision at frame t: the majority of
the CONFIDENT (not ambiguous) votes so far; while there are none, a tentative majority of all votes so far. Batch
uses the decision at the last frame.

  gt     the rule on ground-truth positions and teams: is the side right? IOU chosen on `select` (most sequences
         right in batch, then most frames right live), frozen for `test`.
  pred   the frozen rule on gshota_live.py's variant C predictions: our teams relabelled per frame (live) or per
         sequence (batch) by the decision, then GS-HOTA (jersey ignored, evaluate.py unchanged).

    python scripts/downstream/side_range_rule.py
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "pipeline_improvement_1" / "phase3d"))
sys.path.insert(0, str(ROOT / "scripts" / "ball_temporal"))
import diagnose_identity_loss as dil  # noqa: E402
from gsr_io import discover  # noqa: E402
from gsr_pipeline.evaluate import load_gt, load_preds  # noqa: E402

IOUS = (None, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)     # None = today's rule (no frame is ambiguous)
OUT = ROOT / "data" / "outputs" / "downstream" / "team_side"
PRED = dil.OUT / "C_student_t2ball"
MIN_PLAYERS = 2


def frame_votes(df: pd.DataFrame) -> pd.DataFrame:
    """Per frame: vote (True = 'left' has the lower mean x), range IoU, both ranges in one half."""
    rows = []
    for f, fr in df.groupby("nid"):
        l, r = fr[fr["team"] == "left"]["x"].values, fr[fr["team"] == "right"]["x"].values
        if len(l) < MIN_PLAYERS or len(r) < MIN_PLAYERS:
            continue
        inter = max(0.0, min(l.max(), r.max()) - max(l.min(), r.min()))
        lo, hi = min(l.min(), r.min()), max(l.max(), r.max())
        rows.append((f, l.mean() < r.mean(), inter / max(hi - lo, 1e-6), hi <= 0 or lo >= 0))
    return pd.DataFrame(rows, columns=["nid", "vote", "iou", "one_half"])


def decisions(v: pd.DataFrame, iou) -> np.ndarray:
    """Live decision per frame (True = keep labels: 'left' is left)."""
    amb = np.zeros(len(v), bool) if iou is None else ((v["iou"] >= iou) & v["one_half"]).values
    vote = v["vote"].values
    cy = np.cumsum(vote & ~amb)
    cn = np.cumsum(~vote & ~amb)
    ay, an = np.cumsum(vote), np.cumsum(~vote)
    conf = (cy + cn) > 0
    return np.where(conf, cy >= cn, ay >= an), amb


def players(df):
    return df[(df["role"] == "player") & df["team"].isin(["left", "right"]) & df["x"].notna()]


def gt_job(job):
    name, path = job
    gt = load_gt(Path(path))
    gt["nid"] = gt["image_id"].map(dil.nid)
    v = frame_votes(players(gt))
    out = {}
    for iou in IOUS:
        d, amb = decisions(v, iou)
        out[iou] = (bool(d[-1]), float(d.mean()), float(amb.mean()))   # GT: right = True
    return name, out


def pred_job(job):
    s, iou = job
    gt = load_gt(ROOT / "data" / "gsr" / "valid" / s / "Labels-GameState.json")
    pr = load_preds(PRED / s / "predictions.json")
    pr["nid"] = pr["image_id"].map(dil.nid)
    v = frame_votes(players(pr))
    d, amb = decisions(v, iou)
    keep = dict(zip(v["nid"], d))
    swap = {"left": "right", "right": "left"}

    def relabel(q, keep_of):
        q = q.copy()
        flip = q["nid"].map(keep_of).fillna(True) == False  # noqa: E712
        q.loc[flip, "team"] = q.loc[flip, "team"].map(lambda t: swap.get(t, t))
        return q.drop(columns="nid")

    batch = relabel(pr, lambda n: bool(d[-1]))
    live = relabel(pr, keep)
    return s, {"before": dil.hota(gt, pr.drop(columns="nid"), False)["gs_hota"],
               "batch": dil.hota(gt, batch, False)["gs_hota"], "live": dil.hota(gt, live, False)["gs_hota"],
               "batch_swapped": not bool(d[-1]), "live_swapped_frames": float((~d).mean()),
               "ambiguous": float(amb.mean())}


def main() -> None:
    refs = {s: [r for r in discover(ROOT / "data" / "gsr") if r.split == s] for s in ("select", "test")}
    jobs = [(r.name, str(Path(r.container) / "Labels-GameState.json")) for v in refs.values() for r in v]
    with Pool(15) as p:
        gt_res = dict(p.map(gt_job, jobs))
    L = ["# Range rule (user, 2026-11-22), step 1", "",
         "Ambiguous frame: team ranges overlap >= IOU (overlap / union) and both in one half. Decision = majority of "
         "confident votes so far, else tentative majority of all votes.", "", "## On ground truth", "",
         "| IOU | select: seqs right (batch) | select: frames right (live) | test: seqs right | test: frames right | "
         "test: ambiguous frames |", "|---|---|---|---|---|---|"]
    sel, tst = [r.name for r in refs["select"]], [r.name for r in refs["test"]]
    score = {}
    for iou in IOUS:
        sb = sum(gt_res[s][iou][0] for s in sel)
        sf = np.mean([gt_res[s][iou][1] for s in sel])
        score[iou] = (sb, sf)
        L.append(f"| {iou if iou is not None else 'today'} | {sb}/{len(sel)} | {sf:.1%} | "
                 f"{sum(gt_res[s][iou][0] for s in tst)}/{len(tst)} | {np.mean([gt_res[s][iou][1] for s in tst]):.1%} | "
                 f"{np.mean([gt_res[s][iou][2] for s in tst]):.1%} |")
    best = max((i for i in IOUS if i is not None), key=lambda i: score[i])
    wrong = {i: [s for s in tst if not gt_res[s][i][0]] for i in (None, best)}
    L += ["", f"Chosen on select: IOU {best}. Test sequences wrong in batch: today {wrong[None] or 'none'}, "
          f"range rule {wrong[best] or 'none'}.", "", f"## On our predictions (variant C), IOU {best}", "",
          "| seq | ambiguous frames | batch swapped | frames swapped (live) | GS-HOTA before | batch | live |",
          "|---|---|---|---|---|---|---|"]
    with Pool(15) as p:
        pr = dict(p.map(pred_job, [(s, best) for s in dil.TEST]))
    for s in dil.TEST:
        r = pr[s]
        L.append(f"| {s} | {r['ambiguous']:.0%} | {'**yes**' if r['batch_swapped'] else ''} | "
                 f"{r['live_swapped_frames']:.0%} | {r['before']:.2%} | {r['batch']:.2%} | {r['live']:.2%} |")
    nl = [s for s in dil.TEST if s != "SNGS-050"]
    m = lambda k, ss=dil.TEST: np.mean([pr[s][k] for s in ss])  # noqa: E731
    L += ["", f"Mean GS-HOTA: before {m('before'):.2%}, batch {m('batch'):.2%}, live {m('live'):.2%}; w/o SNGS-050: "
          f"{m('before', nl):.2%} / {m('batch', nl):.2%} / {m('live', nl):.2%}."]
    md = "\n".join(L) + "\n"
    print(md)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "side_range_rule.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
