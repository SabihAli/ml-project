"""
test_kit_fixes.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 2: three fixes for team kits classed as referee, tested
on GROUND-TRUTH boxes, positions and track ids (the classifier isolated), every 5th frame. Fit on the first 250
frames, scored on the rest. Settings chosen on `select` (best role + team accuracy), frozen for `test`.

  count rule   R: a minor colour cluster with more than R people per frame in the fit window cannot be officials
               (<= ~3 in view); it joins the nearest team cluster. None = off.
  lightness    l_weight: weight of Lab L in the colour distance (config 0.5; lighting changes L most).
  per track    classify a track's colour once, from the median descriptor of all its boxes, instead of per box
               (position rules -- goal zone, off pitch -- stay per box).

Metrics on GT players / goalkeepers / referees: role accuracy, GT players called referee, GT referees called
referee (so a fix that just removes the referee class shows), team accuracy (up to side naming), and role + team.

    python scripts/downstream/test_kit_fixes.py
"""

from __future__ import annotations

import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "ball_temporal"))
from gsr_io import discover  # noqa: E402
from gsr_pipeline.athlete_roles import AthleteRoleTeamClassifier, torso_descriptor  # noqa: E402

FIT, STEP = 250, 5
RS = (None, 1.0, 1.5, 2.0, 3.0)
LWS = (0.0, 0.25, 0.5)
TRACK = (False, True)
OUT = ROOT / "data" / "outputs" / "downstream" / "kit_fixes"


def load(seq_dir: Path):
    d = json.loads((seq_dir / "Labels-GameState.json").read_text())
    files = {im["image_id"]: im["file_name"] for im in d["images"]}
    order = {iid: i for i, iid in enumerate(sorted(files, key=lambda k: files[k]))}
    rows = []
    for a in d["annotations"]:
        at, bb, bp = a.get("attributes") or {}, a.get("bbox_image"), a.get("bbox_pitch")
        if a.get("supercategory") != "object" or at.get("role") not in ("player", "goalkeeper", "referee", "other") \
                or not isinstance(bb, dict) or not isinstance(bp, dict) or a["image_id"] not in order:
            continue
        if order[a["image_id"]] % STEP:
            continue
        rows.append((order[a["image_id"]], a["image_id"], (bb["x"], bb["y"], bb["x"] + bb["w"], bb["y"] + bb["h"]),
                     at.get("role"), at.get("team"), bp["x_bottom_middle"], bp["y_bottom_middle"], a.get("track_id")))
    rows.sort(key=lambda r: r[0])
    desc, keep, img, cur = [], [], None, None
    for r in rows:
        if r[1] != cur:
            cur, img = r[1], cv2.imread(str(seq_dir / "img1" / files[r[1]]))
        dsc = torso_descriptor(img, r[2])
        if dsc is not None:
            desc.append(dsc)
            keep.append(r)
    return np.array(desc), keep


def classify(desc, keep, cfg, R, lw, per_track):
    pos = np.array([r[0] for r in keep])
    xy = np.array([(r[5], r[6]) for r in keep])
    fit = pos < FIT
    clf = AthleteRoleTeamClassifier(**{**cfg, "l_weight": lw}).fit(desc[fit], xy[fit], list(pos[fit]))
    ids = list(clf._centers)
    C = np.array([clf._centers[c] for c in ids])
    team_of = {c: t for t, c in clf._team_cluster.items()}
    nearest = lambda D: np.array([ids[i] for i in np.argmin(  # noqa: E731
        np.linalg.norm(clf._weight(D)[:, None] - C[None], axis=2), 1)])
    if R is not None:                       # count rule
        n_frames = len(set(pos[fit]))
        nf = nearest(desc[fit])
        tc = [clf._team_cluster["a"], clf._team_cluster["b"]]
        for c in ids:
            if c not in team_of and (nf == c).sum() / n_frames > R:
                d = [np.linalg.norm(clf._centers[c] - clf._centers[t]) for t in tc]
                team_of[c] = "a" if tc[int(np.argmin(d))] == clf._team_cluster["a"] else "b"
    idx = np.flatnonzero(~fit)
    cl = nearest(desc[idx])
    if per_track:
        tracks = np.array([keep[i][7] for i in idx])
        for t in set(tracks):
            m = tracks == t
            cl[m] = nearest(np.median(desc[idx][m], axis=0, keepdims=True))[0]
    out = []
    for c, i in zip(cl, idx):
        x, y = xy[i]
        if abs(x) > clf.offpitch_x or abs(y) > clf.offpitch_y:
            out.append(("other", None))
        elif c in team_of:
            out.append(("player", team_of[c]))
        elif clf.half_length - abs(x) < clf.gk_zone_m:
            out.append(("goalkeeper", "a" if x < 0 else "b"))
        else:
            out.append(("referee", None))
    return out, [keep[i] for i in idx]


def score(pred, gt):
    rows = [(p, g) for p, g in zip(pred, gt) if g[3] in ("player", "goalkeeper", "referee")]
    role = np.mean([p[0] == g[3] for p, g in rows])
    pl = [(p, g) for p, g in rows if g[3] == "player"]
    p2r = np.mean([p[0] == "referee" for p, g in pl])
    rf = [(p, g) for p, g in rows if g[3] == "referee"]
    ref_rec = np.mean([p[0] == "referee" for p, g in rf]) if rf else np.nan
    tm = [(p[1], g[4]) for p, g in rows if p[0] in ("player", "goalkeeper") and g[3] in ("player", "goalkeeper")
          and g[4] in ("left", "right") and p[1]]
    a = np.mean([(pt == "a") == (gt_ == "left") for pt, gt_ in tm]) if tm else 0.5
    flip = a < 0.5
    ok = []
    for p, g in rows:
        if p[0] != g[3]:
            ok.append(False)
        elif g[3] in ("player", "goalkeeper") and g[4] in ("left", "right"):
            ok.append(((p[1] == "a") != flip) == (g[4] == "left"))
        else:
            ok.append(True)
    return {"role": role, "p2ref": p2r, "ref_recall": ref_rec, "team": max(a, 1 - a), "role_team": np.mean(ok)}


def one(job):
    name, path, split = job
    cfg = yaml.safe_load((ROOT / "gsr_pipeline" / "configs" / "default.yaml").read_text())["athlete_roles"]
    desc, keep = load(Path(path))
    res = {}
    for R, lw, tr in itertools.product(RS, LWS, TRACK):
        pred, gt = classify(desc, keep, cfg, R, lw, tr)
        res[(R, lw, tr)] = score(pred, gt)
    return name, split, res


def main() -> None:
    refs = [r for r in discover(ROOT / "data" / "gsr") if r.split in ("select", "test")]
    with Pool(15) as p:
        out = p.map(one, [(r.name, r.container, r.split) for r in refs])
    by = {sp: {n: res for n, s, res in out if s == sp} for sp in ("select", "test")}
    keys = list(itertools.product(RS, LWS, TRACK))
    m = lambda sp, k, met, ss=None: float(np.nanmean([by[sp][s][k][met] for s in (ss or by[sp])]))  # noqa: E731
    base = (None, 0.5, False)
    best = max(keys, key=lambda k: m("select", k, "role_team"))
    # best single-fix variants (each fix alone, the others at base)
    singles = {"count rule": max([k for k in keys if k[1] == 0.5 and not k[2] and k[0]], key=lambda k: m("select", k, "role_team")),
               "lightness": max([k for k in keys if k[0] is None and not k[2] and k[1] != 0.5], key=lambda k: m("select", k, "role_team")),
               "per track": (None, 0.5, True)}
    rows = [("today", base)] + [(n, k) for n, k in singles.items()] + [("best combination", best)]
    met = ("role", "p2ref", "ref_recall", "team", "role_team")
    L = ["# Kit fixes on GT boxes (step 2)", "",
         f"Fit first {FIT} frames, every {STEP}th frame, scored on the rest. Chosen on select by role + team "
         "accuracy, frozen for test. Config (R, l_weight, per track).", "",
         "| fix | config | select role+team | test role | test players->referee | test referee recall | test team | "
         "test role+team |", "|---|---|---|---|---|---|---|---|"]
    for n, k in rows:
        L.append(f"| {n} | {k} | {m('select', k, 'role_team'):.1%} | " +
                 " | ".join(f"{m('test', k, x):.1%}" for x in met) + " |")
    L += ["", f"## Per test sequence: today vs best {best}", "",
          "| seq | role today | role best | players->referee today | best | referee recall today | best |",
          "|---|---|---|---|---|---|---|"]
    for s in sorted(by["test"]):
        a, b = by["test"][s][base], by["test"][s][best]
        L.append(f"| {s} | {a['role']:.1%} | {b['role']:.1%} | {a['p2ref']:.1%} | {b['p2ref']:.1%} | "
                 f"{a['ref_recall']:.1%} | {b['ref_recall']:.1%} |")
    L += ["", "## All configs (select role+team / test role+team)", "", "| R | l_weight | per track | select | test |",
          "|---|---|---|---|---|"]
    L += [f"| {k[0]} | {k[1]} | {k[2]} | {m('select', k, 'role_team'):.1%} | {m('test', k, 'role_team'):.1%} |"
          for k in keys]
    md = "\n".join(L) + "\n"
    print(md)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
