"""
jersey_abstain.py -- when to leave a player's jersey blank, scored with SoccerNet's own HOTA (sn-trackeval).

The crop model's digit heads were trained only on crops with a labelled number, so the batch vote gives nearly every
player a number; sn-trackeval counts a number as wrong when the label has none. Rules on each final (merged) track's votes:
  thr    crops below this confidence do not vote
  total  summed confidence of the winning number must reach this
  share  winner / all votes must reach this
  frac   winner's summed confidence / number of the track's crops must reach this
Merging itself keeps the original votes (thr 0.5, no minimum). Positions: make_codabench.py's (frozen calibration + tracks
+-8). Rule chosen on select, frozen for test. CPU.

    python scripts/downstream/submission/jersey_abstain.py --trackeval G:/Sabih/SoccernetGSR/sn-trackeval
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import pickle
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for d in ("", "scripts/downstream", "scripts/downstream/crop_model", "scripts/downstream/tracker",
          "scripts/downstream/calibration", "scripts/downstream/submission"):
    sys.path.insert(0, str(ROOT / d))
OUT = ROOT / "data/outputs/downstream/submission"
TODAY = (0.5, 0.0, 0.0, 0.0)
GRID = [TODAY] + [g for g in itertools.product((0.3, 0.5, 0.7, 0.9, 0.97), (0.0, 2.0, 5.0, 10.0, 20.0, 40.0),
                                               (0.0, 0.5, 0.7, 0.9), (0.0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6))
                  if g != TODAY]


def final_tracks(split, s):
    """Batch records with merged ids, roles, teams; per-track votes; positions. Reproduces batch_merge."""
    import e2e_crop_model as e2e
    import tracker_replay as tr
    d = pickle.loads((tr.TR / f"run_{split}" / "dets" / s / "dets.pkl").read_bytes())
    E = dict(np.load(tr.TR / "emb" / split / f"{s}.npz"))
    kw = dict(tr.TRACKERS["byte_hi_b30_m0.9"])
    kw.pop("kind")
    recs, z = tr.build_records(d, E, tr.byte_track(d["frames"], **kw))
    e2e.crop_roles_teams(recs, z, "max_margin")
    votes = e2e.crop_jersey_votes(recs, z)
    before = {i: r["track_id"] for i, r in enumerate(recs)}
    e2e.apply_jersey(recs, votes, 0.5, 0.0)
    e2e.merge_tracks(recs, max_gap=750)
    pooled, ncrop = defaultdict(list), defaultdict(int)
    root = {}
    for i, r in enumerate(recs):
        root[before[i]] = r["track_id"]
    for t, v in votes.items():
        pooled[root[t]] += v
    for i in z["idx"]:
        ncrop[recs[int(i)]["track_id"]] += 1
    return recs, pooled, ncrop


def decide(pooled, ncrop, rule):
    thr, total, share, frac = rule
    out = {}
    for t, vs in pooled.items():
        c = defaultdict(float)
        for n, p in vs:
            if p >= thr:
                c[n] += p
        if c:
            n, w = max(c.items(), key=lambda kv: kv[1])
            if w >= total and w >= share * sum(c.values()) and w >= frac * max(1, ncrop[t]):
                out[t] = n
    return out


def prepare(a):
    split, s, dumps = a
    import calib_replay as cr
    import make_codabench as mc
    recs, pooled, ncrop = final_tracks(split, s)
    H, _ = mc.homographies(s)
    p = defaultdict(list)
    for r in recs:
        if r["kind"] == "athlete":
            p[int(str(r["image_id"])[-6:])].append(dict(t=r["track_id"], r=r["role"], m=r["team"], j=None, p=(np.nan, np.nan),
                                                        b=r["ltwh"]))
    q = cr.track_smooth(cr.project(p, H), mc.TRACK)
    gt = cr.load_gt(s)
    sigma2 = 25 / (-2 * np.log(0.05))
    gmap, tmap, F, jg_all = {}, {}, [], []
    labels = json.loads((ROOT / f"data/gsr/valid/{s}/Labels-GameState.json").read_text(encoding="utf8"))
    frames = [int(i["image_id"][-6:]) for i in labels["images"]
              if i["has_labeled_pitch"] and i["has_labeled_camera"] and i["has_labeled_person"]]

    def nm(v):
        return v if v in ("left", "right") else "nan"
    for k in frames:
        G = [x for x in gt.get(k, []) if x["r"] != "ball"]
        seen, Q = set(), []
        for x in q.get(k, []):
            if x["r"] in mc.ROLES and np.isfinite(x["p"][0]) and x["t"] not in seen:
                seen.add(x["t"])
                Q.append(x)
        S = np.zeros((len(G), len(Q)))
        if G and Q:
            D = ((np.array([x["p"] for x in G])[:, None] - np.array([x["p"] for x in Q])[None]) ** 2).sum(2)
            S = np.exp(-0.5 * D / sigma2)
            for i, x in enumerate(G):
                for j, y in enumerate(Q):
                    if x["r"] != y["r"] or (x["r"] in cr.PG and nm(x["m"]) != nm(y["m"])):
                        S[i, j] = 0
        F.append((np.array([gmap.setdefault(x["t"], len(gmap)) for x in G], int),
                  np.array([tmap.setdefault(x["t"], len(tmap)) for x in Q], int), S,
                  np.array([(x["j"] or "") if x["r"] == "player" else "*" for x in G], object),
                  [x["t"] for x in Q], np.array([x["r"] == "player" for x in Q], bool)))
    return s, F, len(gmap), len(tmap), pooled, ncrop


def score_rule(prep, rule, HOTA):
    s, F, ng, nt, pooled, ncrop = prep
    j = decide(pooled, ncrop, rule)
    gi, ti, sims = [], [], []
    for g, t, S, jg, tid, pl in F:
        S = S.copy()
        if S.size:
            jt = np.array([j.get(x, "") if p else "*" for x, p in zip(tid, pl)], object)
            S[jg[:, None] != jt[None]] = 0
        gi.append(g)
        ti.append(t)
        sims.append(S)
    return HOTA.eval_sequence(dict(num_tracker_dets=sum(map(len, ti)), num_gt_dets=sum(map(len, gi)), num_tracker_ids=nt,
                                   num_gt_ids=ng, gt_ids=gi, tracker_ids=ti, similarity_scores=sims))


_HOTA = None


def run_seq(a):
    global _HOTA
    prep, rules, te = a
    if _HOTA is None:
        sys.path.insert(0, te)
        with contextlib.redirect_stdout(io.StringIO()):
            from trackeval.metrics.hota import HOTA
            _HOTA = HOTA()
    return prep[0], {r: score_rule(prep, r, _HOTA) for r in rules}


def combined(out, rule, H, skip=()):
    r = H.combine_sequences({s: x[rule] for s, x in out.items() if s not in skip})
    return tuple(100 * float(np.mean(r[k])) for k in ("HOTA", "DetA", "AssA"))


def main() -> None:
    import calib_replay as cr
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trackeval", required=True)
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    sys.path.insert(0, a.trackeval)
    with contextlib.redirect_stdout(io.StringIO()):
        from trackeval.metrics.hota import HOTA
        H = HOTA()
    with Pool(a.procs) as po:
        pre = {sp: po.map(prepare, [(sp, s, None) for s in L], chunksize=1)
               for sp, L in (("select", cr.SELECT), ("test", cr.TEST))}
        sel = dict(po.map(run_seq, [(p, GRID, a.trackeval) for p in pre["select"]], chunksize=1))
        rank = sorted(GRID, key=lambda g: -combined(sel, g, H)[0])
        best = rank[0]
        tst = dict(po.map(run_seq, [(p, [TODAY, best], a.trackeval) for p in pre["test"]], chunksize=1))
    print("select top 8 (thr, total, share, frac):")
    for g in rank[:8]:
        print("  ", g, "%.2f / %.2f / %.2f" % combined(sel, g, H))
    L = []
    for nm, g in (("today", TODAY), ("chosen", best)):
        L.append(f"{nm} {g}: select %.2f (Det %.2f Ass %.2f) | " % combined(sel, g, H)
                 + "test %.2f (Det %.2f Ass %.2f) | " % combined(tst, g, H)
                 + "test w/o SNGS-050 %.2f" % combined(tst, g, H, ("SNGS-050",))[0])
    print("\n".join(L))
    for s in tst:
        print(s, "%.2f -> %.2f" % tuple(100 * tst[s][g]["HOTA"].mean() for g in (TODAY, best)))
    (OUT / "jersey_abstain.json").write_text(json.dumps({"chosen": best, "lines": L}, indent=1))


if __name__ == "__main__":
    main()
