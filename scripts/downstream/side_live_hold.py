"""
side_live_hold.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 1: the range rule, live, with a hold. At frame t the side
stays as the role classifier named it (no swap) until at least K confident frames have voted; after that, the
majority of the confident votes so far decides. K and IOU are chosen on `select` (gshota_live.py --split select,
variant C) by mean GS-HOTA, frozen for `test`. K = inf is today (never swap); the batch row is the range rule's
decision at the last frame applied to the whole clip.

    python scripts/downstream/side_live_hold.py
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "pipeline_improvement_1" / "phase3d"))
sys.path.insert(0, str(ROOT / "scripts" / "downstream"))
import diagnose_identity_loss as dil  # noqa: E402
import side_range_rule as srr  # noqa: E402
from gsr_pipeline.evaluate import load_gt, load_preds  # noqa: E402

KS = (0, 10, 25, 50, 100, 200)
IOUS = (0.6, 0.7, 0.8, 0.9)
PRED = {"select": dil.OUT.parent / "gshota_live_select" / "C_student_t2ball",
        "test": dil.OUT / "C_student_t2ball"}
SWAP = {"left": "right", "right": "left"}


def relabel(pr, keep_of_nid):
    q = pr.copy()
    flip = ~q["nid"].map(keep_of_nid).fillna(True).astype(bool)
    q.loc[flip, "team"] = q.loc[flip, "team"].map(lambda t: SWAP.get(t, t))
    return q.drop(columns="nid")


def job(args):
    split, s, cfgs = args
    gt = load_gt(ROOT / "data" / "gsr" / "valid" / s / "Labels-GameState.json")
    pr = load_preds(PRED[split] / s / "predictions.json")
    pr["nid"] = pr["image_id"].map(dil.nid)
    v = srr.frame_votes(srr.players(pr))
    out = {"today": dil.hota(gt, pr.drop(columns="nid"), False)["gs_hota"]}
    for iou in {c[0] for c in cfgs}:
        amb = ((v["iou"] >= iou) & v["one_half"]).values
        vote = v["vote"].values
        cy, cn = np.cumsum(vote & ~amb), np.cumsum(~vote & ~amb)
        last = bool(cy[-1] >= cn[-1]) if cy[-1] + cn[-1] else bool(vote.sum() * 2 >= len(vote))
        out[("batch", iou)] = dil.hota(gt, relabel(pr, lambda n: last), False)["gs_hota"]
        for k in {c[1] for c in cfgs if c[0] == iou}:
            keep = np.where(cy + cn >= max(k, 1), cy >= cn, True)
            out[(k, iou)] = dil.hota(gt, relabel(pr, dict(zip(v["nid"], keep))), False)["gs_hota"]
    return split, s, out


def main() -> None:
    cfgs = [(i, k) for i in IOUS for k in KS]
    seqs = {"select": sorted(p.name for p in PRED["select"].iterdir() if p.is_dir()), "test": dil.TEST}
    with Pool(15) as p:
        res = p.map(job, [(sp, s, cfgs) for sp, ss in seqs.items() for s in ss])
    r = {(sp, s): o for sp, s, o in res}
    m = lambda sp, key, ss=None: np.mean([r[(sp, s)][key] for s in (ss or seqs[sp])])  # noqa: E731
    best = max(cfgs, key=lambda c: m("select", (c[1], c[0])))
    best_b = max(IOUS, key=lambda i: m("select", ("batch", i)))
    nl = [s for s in dil.TEST if s != "SNGS-050"]
    L = ["# Range rule, live hold (step 1)", "", "Mean GS-HOTA (variant C, jersey ignored). Live: no swap until K "
         "confident frames have voted. Chosen on select, frozen for test.", "",
         "| IOU | " + " | ".join(f"K={k}" for k in KS) + " | batch |", "|---|" + "---|" * (len(KS) + 1)]
    for i in IOUS:
        L.append(f"| {i} | " + " | ".join(f"{m('select', (k, i)):.2%}" for k in KS) + f" | {m('select', ('batch', i)):.2%} |")
    L += ["", f"select today: {m('select', 'today'):.2%}. Chosen live: IOU {best[0]}, K {best[1]}; batch: IOU {best_b}.",
          "", "| test | mean | w/o SNGS-050 |", "|---|---|---|",
          f"| today | {m('test', 'today'):.2%} | {m('test', 'today', nl):.2%} |",
          f"| live, IOU {best[0]}, K {best[1]} | {m('test', (best[1], best[0])):.2%} | {m('test', (best[1], best[0]), nl):.2%} |",
          f"| batch, IOU {best_b} | {m('test', ('batch', best_b)):.2%} | {m('test', ('batch', best_b), nl):.2%} |",
          "", "| test seq | today | live | batch |", "|---|---|---|---|"]
    L += [f"| {s} | {r[('test', s)]['today']:.2%} | {r[('test', s)][(best[1], best[0])]:.2%} | "
          f"{r[('test', s)][('batch', best_b)]:.2%} |" for s in dil.TEST]
    md = "\n".join(L) + "\n"
    print(md)
    (srr.OUT / "side_live_hold.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
