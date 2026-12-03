"""
diagnose_kit_clusters.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 2: why a team's kit is classed as referee.

On GROUND-TRUTH boxes and pitch positions (no detector, no calibration), per test sequence: fit
AthleteRoleTeamClassifier (configs/default.yaml athlete_roles) on the first 250 frames exactly as the pipeline does,
then report every colour cluster after merging: its size per frame, which GT roles / teams fall in it, and whether it
was picked as a team. Then predict on the rest of the clip and report role accuracy, the player -> referee share,
and team accuracy (up to the side naming: the better of the two namings).

    python scripts/downstream/diagnose_kit_clusters.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from gsr_pipeline.athlete_roles import AthleteRoleTeamClassifier, torso_descriptor  # noqa: E402

TEST = [f"SNGS-{n:03d}" for n in (21, 22, 23, 26, 30, 33, 36, 40, 44, 47, 50, 54, 80, 86, 90)]
FIT, STEP = 250, 5
OUT = ROOT / "data" / "outputs" / "downstream" / "kit_clusters"


def load(seq: str):
    d = json.loads((ROOT / "data" / "gsr" / "valid" / seq / "Labels-GameState.json").read_text())
    files = {im["image_id"]: im["file_name"] for im in d["images"]}
    order = {iid: i for i, iid in enumerate(sorted(files, key=lambda k: files[k]))}
    rows = []
    for a in d["annotations"]:
        at, bb, bp = a.get("attributes") or {}, a.get("bbox_image"), a.get("bbox_pitch")
        if a.get("supercategory") != "object" or at.get("role") not in ("player", "goalkeeper", "referee", "other") \
                or not isinstance(bb, dict) or not isinstance(bp, dict) or a["image_id"] not in order:
            continue
        rows.append((order[a["image_id"]], a["image_id"], (bb["x"], bb["y"], bb["x"] + bb["w"], bb["y"] + bb["h"]),
                     at.get("role"), at.get("team"), bp["x_bottom_middle"], bp["y_bottom_middle"]))
    return files, rows


def one(seq: str):
    cfg = yaml.safe_load((ROOT / "gsr_pipeline" / "configs" / "default.yaml").read_text())["athlete_roles"]
    files, rows = load(seq)
    rows = [r for r in rows if r[0] % STEP == 0]
    img_dir = ROOT / "data" / "gsr" / "valid" / seq / "img1"
    desc, keep, cache = [], [], {}
    for r in rows:
        if r[1] not in cache:
            cache.clear()
            cache[r[1]] = cv2.imread(str(img_dir / files[r[1]]))
        dsc = torso_descriptor(cache[r[1]], r[2])
        if dsc is not None:
            desc.append(dsc)
            keep.append(r)
    desc = np.array(desc)
    pos = np.array([r[0] for r in keep])
    xy = np.array([(r[5], r[6]) for r in keep])
    gt = [(r[3], r[4]) for r in keep]
    fit = pos < FIT
    clf = AthleteRoleTeamClassifier(**cfg).fit(desc[fit], xy[fit], list(pos[fit]))
    n_fit_frames = len(set(pos[fit]))

    # cluster membership in the fit window (nearest merged centre, as predict does)
    ids = list(clf._centers)
    C = np.array([clf._centers[c] for c in ids])
    near = np.array([ids[i] for i in np.argmin(np.linalg.norm(clf._weight(desc)[:, None] - C[None], axis=2), 1)])
    teams = {c: t for t, c in clf._team_cluster.items()}
    clusters = []
    for c in ids:
        m = fit & (near == c)
        comp = Counter(f"{r}/{t}" if r in ("player", "goalkeeper") else r for (r, t), k in zip(gt, m) if k)
        clusters.append({"cluster": int(c), "team": teams.get(c, "minor"), "per_frame": m.sum() / n_fit_frames,
                         "centre_lab": [round(float(v), 1) for v in clf._centers[c]],
                         "gt": dict(comp.most_common(4))})
    # pairwise distances between merged centres
    dist = {f"{a}-{b}": round(float(np.linalg.norm(clf._centers[a] - clf._centers[b])), 1)
            for i, a in enumerate(ids) for b in ids[i + 1:]}

    pred = clf.predict(desc[~fit], xy[~fit])
    g = [gt[i] for i in np.flatnonzero(~fit)]
    role_of = lambda p: "player" if p.startswith("player") else "goalkeeper" if p.startswith("goalkeeper") else p  # noqa: E731
    role_ok = np.mean([role_of(p) == r for p, (r, _) in zip(pred, g)])
    players = [(p, t) for p, (r, t) in zip(pred, g) if r == "player" and t in ("left", "right")]
    p2ref = np.mean([p == "referee" for p, _ in players])
    pp = [(p, t) for p, t in players if p.startswith("player")]
    a_left = np.mean([(p.endswith("_a")) == (t == "left") for p, t in pp]) if pp else 0.0
    return seq, {"clusters": clusters, "dist": dist, "role_acc": float(role_ok), "player_to_referee": float(p2ref),
                 "team_acc": float(max(a_left, 1 - a_left)), "side_right": bool(a_left >= 0.5)}


def main() -> None:
    with Pool(15) as p:
        res = dict(p.map(one, TEST))
    L = ["# Kit clusters on GT boxes (step 2)", "",
         f"AthleteRoleTeamClassifier as configured, fitted on GT boxes of the first {FIT} frames (every {STEP}th "
         "frame), predicted on the rest. Team accuracy is up to side naming (better of the two).", "",
         "| seq | role acc | GT players -> referee | team acc | side right |", "|---|---|---|---|---|"]
    for s in TEST:
        r = res[s]
        L.append(f"| {s} | {r['role_acc']:.1%} | {r['player_to_referee']:.1%} | {r['team_acc']:.1%} | "
                 f"{'yes' if r['side_right'] else '**no**'} |")
    L += ["", "## Clusters (fit window)", ""]
    for s in TEST:
        L.append(f"**{s}** (distances between merged centres: {res[s]['dist']})")
        L += [f"- c{c['cluster']} {c['team']}: {c['per_frame']:.1f}/frame, Lab {c['centre_lab']}, GT {c['gt']}"
              for c in res[s]["clusters"]]
        L.append("")
    md = "\n".join(L) + "\n"
    print(md)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text(md, encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
