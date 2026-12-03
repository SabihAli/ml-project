"""
diagnose_identity_loss.py -- Phase 3d (docs/plans/PIPELINE_IMPROVEMENT_PLAN_1.md): how much GS-HOTA the identity
attributes (role, team, jersey) cost, on gshota_live.py's predictions. Positions and track ids stay as predicted;
only the attributes are swapped for ground truth, then evaluate.py's GS-HOTA (unchanged) scores each scenario:

  actual                 predictions as written (jersey ignored in IdSim, as gshota_live.py reports)
  oracle_track_rt        role + team = the majority GT role / team of the GT boxes the track was matched to
  oracle_det_rt          role + team = the matched GT box's, per detection (upper bound: location + tracking only)
  actual_jersey          predictions as written, jersey SCORED (official rule; no OCR ran, so every GT jersey fails)
  oracle_track_rt_jersey_none  tracklet oracle role + team, jersey scored, no jersey predicted
  oracle_track_rtj       tracklet oracle role + team + jersey, jersey scored

Matching for the oracles: per frame, Hungarian on pitch distance, pairs within 5 m (GS-HOTA's tau). Also reports
attribute accuracy over matched detections (role, team for GT players/goalkeepers).

    python scripts/pipeline_improvement_1/phase3d/diagnose_identity_loss.py --variant C_student_t2ball
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from gsr_pipeline.evaluate import evaluate_gs_hota, load_gt, load_preds  # noqa: E402

OUT = ROOT / "data" / "outputs" / "pipeline_improvement_1" / "phase3d" / "gshota_live"
TEST = [f"SNGS-{n:03d}" for n in (21, 22, 23, 26, 30, 33, 36, 40, 44, 47, 50, 54, 80, 86, 90)]
SCEN = ("actual", "oracle_track_rt", "oracle_det_rt", "actual_jersey", "oracle_track_rt_jersey_none",
        "oracle_track_rtj")
MAX_M = 5.0


def nid(x) -> int:
    s = str(x)
    return int(s[-6:]) if len(s) > 6 else int(s)


def match(gt: pd.DataFrame, pr: pd.DataFrame) -> dict:
    """{pred row index: gt row index} per frame, Hungarian on pitch distance <= MAX_M."""
    out = {}
    g_by = {k: v for k, v in gt.dropna(subset=["x", "y"]).groupby("nid")}
    for f, p in pr.dropna(subset=["x", "y"]).groupby("nid"):
        g = g_by.get(f)
        if g is None:
            continue
        d = np.sqrt(((p[["x", "y"]].values[:, None] - g[["x", "y"]].values[None]) ** 2).sum(-1))
        pi, gi = linear_sum_assignment(d)
        for a, b in zip(pi, gi):
            if d[a, b] <= MAX_M:
                out[p.index[a]] = g.index[b]
    return out


def hota(gt, pr, jersey: bool) -> dict:
    g = gt.copy()
    if not jersey:
        g["jersey"] = None
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        h = evaluate_gs_hota(g, pr.copy())
    row = [ln for ln in buf.getvalue().splitlines() if ln.startswith("MEAN")][0]
    det_a, ass_a = (float(v.strip().rstrip("%")) / 100 for v in row.split("|")[1:3])
    return {"det_a": det_a, "ass_a": ass_a, "gs_hota": float(h)}


def one(job):
    seq, variant, data_root = job
    gt = load_gt(Path(data_root) / seq / "Labels-GameState.json")
    pr = load_preds(OUT / variant / seq / "predictions.json")
    gt["nid"], pr["nid"] = gt["image_id"].map(nid), pr["image_id"].map(nid)
    m = match(gt, pr)
    mi = pd.Series(m)
    acc = {"pred": len(pr), "matched": len(m)}
    gm = gt.loc[mi.values].reset_index(drop=True)
    pm = pr.loc[mi.index].reset_index(drop=True)
    acc["role_acc"] = float((gm["role"] == pm["role"]).mean()) if len(m) else 0.0
    pl = gm["role"].isin(["player", "goalkeeper"]) & gm["team"].notna()
    acc["team_acc"] = float((gm.loc[pl, "team"] == pm.loc[pl, "team"]).mean()) if pl.any() else 0.0
    ok = (gm["role"] == pm["role"]) & (~pl | (gm["team"] == pm["team"]))
    acc["role_team_acc"] = float(ok.mean()) if len(m) else 0.0
    acc["gt_with_jersey"] = float(gt["jersey"].notna().mean())
    acc["role_confusion"] = {f"{a}->{b}": int(n) for (a, b), n in Counter(zip(gm["role"], pm["role"])).items()}

    # per-track majority of matched GT attributes
    by_track = defaultdict(list)
    for p_i, g_i in m.items():
        by_track[pr.at[p_i, "track_id"]].append(g_i)
    maj = {}
    for t, gis in by_track.items():
        rows = gt.loc[gis]
        role = Counter(rows["role"]).most_common(1)[0][0]
        rr = rows[rows["role"] == role]
        team = Counter(rr["team"].dropna()).most_common(1)[0][0] if rr["team"].notna().any() else None
        jer = Counter(rr["jersey"].dropna()).most_common(1)[0][0] if rr["jersey"].notna().any() else None
        maj[t] = (role, team, jer)

    def track_oracle(with_jersey):
        q = pr.copy()
        for t, (r, tm_, j) in maj.items():
            sel = q["track_id"] == t
            q.loc[sel, "role"], q.loc[sel, "team"] = r, tm_
            q.loc[sel, "jersey"] = j if with_jersey else None
        return q

    det = pr.copy()
    for p_i, g_i in m.items():
        det.at[p_i, "role"], det.at[p_i, "team"] = gt.at[g_i, "role"], gt.at[g_i, "team"]
    res = {"actual": hota(gt, pr, False), "oracle_track_rt": hota(gt, track_oracle(False), False),
           "oracle_det_rt": hota(gt, det, False), "actual_jersey": hota(gt, pr, True),
           "oracle_track_rt_jersey_none": hota(gt, track_oracle(False), True),
           "oracle_track_rtj": hota(gt, track_oracle(True), True)}
    return seq, {"hota": res, "acc": acc}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="C_student_t2ball")
    ap.add_argument("--data_root", default=str(ROOT / "data" / "gsr" / "valid"))
    ap.add_argument("--procs", type=int, default=15)
    a = ap.parse_args()
    with Pool(a.procs) as pool:
        res = dict(pool.imap_unordered(one, [(s, a.variant, a.data_root) for s in TEST]))
    mean = lambda sc, k, ss=TEST: float(np.mean([res[s]["hota"][sc][k] for s in ss]))  # noqa: E731
    L = [f"# Identity loss in GS-HOTA: `{a.variant}` (15 test seqs, with ball)", "",
         "Positions and track ids as predicted; attributes swapped for GT where noted. evaluate.py unchanged.", "",
         "| scenario | jersey in IdSim | DetA | AssA | GS-HOTA | w/o SNGS-050 |", "|---|---|---|---|---|---|"]
    nl = [s for s in TEST if s != "SNGS-050"]
    for sc in SCEN:
        L.append(f"| {sc} | {'scored' if ('jersey' in sc or sc.endswith('rtj')) else 'ignored'} | {mean(sc, 'det_a'):.2%} | "
                 f"{mean(sc, 'ass_a'):.2%} | {mean(sc, 'gs_hota'):.2%} | {mean(sc, 'gs_hota', nl):.2%} |")
    am = lambda k: float(np.mean([res[s]["acc"][k] for s in TEST]))  # noqa: E731
    conf = Counter()
    for s in TEST:
        conf.update(res[s]["acc"]["role_confusion"])
    L += ["", f"Matched detections (<= {MAX_M} m), mean over seqs: role accuracy {am('role_acc'):.2%}, team accuracy "
          f"(GT players/goalkeepers with a team) {am('team_acc'):.2%}, role+team {am('role_team_acc'):.2%}; GT boxes "
          f"with a jersey {am('gt_with_jersey'):.2%}.", "", "Role confusion (GT -> predicted, matched detections):", "",
          "| GT -> pred | count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in conf.most_common(15)]
    L += ["", "| seq | actual | oracle track r+t | oracle det r+t | actual, jersey scored | oracle track r+t+j |",
          "|---|---|---|---|---|---|"]
    for s in TEST:
        h = res[s]["hota"]
        L.append(f"| {s} | " + " | ".join(f"{h[k]['gs_hota']:.2%}" for k in
                                          ("actual", "oracle_track_rt", "oracle_det_rt", "actual_jersey",
                                           "oracle_track_rtj")) + " |")
    md = "\n".join(L) + "\n"
    print(md)
    (OUT / f"identity_loss_{a.variant}.md").write_text(md, encoding="utf-8")
    (OUT / f"identity_loss_{a.variant}.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
