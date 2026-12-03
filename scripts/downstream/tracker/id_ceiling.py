"""
id_ceiling.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 6.1: what track-id errors cost the 76.60 batch pipeline (CPU, saved
detections / crop-model outputs / calibration dumps), and how many are swaps (one track, several people) or breaks (one
person, several tracks). Boxes are matched to the labels by IoU >= 0.5. Uses labels: a diagnosis, not a tracker.

  actual        ByteTrack match 0.9 -> votes -> merge -> calibration + smoothing (must reproduce 76.60)
  ids only      output ids replaced by the labels' ids, roles / teams / jerseys kept
  split         every track cut where the person under it changes, then votes -> merge (no swaps left)
  join          every ByteTrack track given its majority person's id (no merge, swaps stay; no time overlaps)
  perfect       ids from the labels before the votes, no merge (= split and join)

    python scripts/downstream/tracker/id_ceiling.py
"""
import argparse
import pickle
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for _d in ("", "scripts/downstream", "scripts/downstream/crop_model", "scripts/downstream/tracker",
           "scripts/downstream/calibration", "scripts/downstream/submission"):
    sys.path.insert(0, str(ROOT / _d))
U = 1_000_000            # id offsets: unmatched boxes' tracks; perfect ids; split pieces
MIN_RUN = 5              # frames: an identity change counts when the runs on both sides are at least this long


def key(r):
    return int(str(r["image_id"])[-6:])


def runs(seq, min_run):
    """[(frame, value)] -> runs of equal value [value, first, last, n], short runs dropped, equal neighbours joined."""
    out = []
    for f, v in seq:
        if out and out[-1][0] == v:
            out[-1][2], out[-1][3] = f, out[-1][3] + 1
        else:
            out.append([v, f, f, 1])
    j = []
    for r in out:
        if r[3] < min_run:
            continue
        if j and j[-1][0] == r[0]:
            j[-1][2] = r[2]
        else:
            j.append(list(r))
    return j


def gt_of(recs, g, m_fn):
    """{record index: gt track id} by per-frame IoU matching (people only)."""
    by = defaultdict(list)
    for i, r in enumerate(recs):
        if r["kind"] == "athlete":
            by[key(r)].append(i)
    p = {k: [dict(r="player", b=recs[i]["ltwh"]) for i in ii] for k, ii in by.items()}
    gp = {k: [d for d in L if d["r"] != "ball"] for k, L in g.items()}
    m = m_fn(gp, p)
    return {by[k][j]: int(gp[k][i]["t"]) for k in m for j, i in m[k].items()}


def downstream(recs, z, merge):
    import e2e_crop_model as e2e
    recs = [dict(r) for r in recs]
    e2e.crop_roles_teams(recs, z, "max_margin")
    e2e.apply_jersey(recs, e2e.crop_jersey_votes(recs, z), 0.5, 0.0)
    if merge:
        e2e.merge_tracks(recs, max_gap=750)
    return recs


def final(recs, H, g, cr, mc):
    p = defaultdict(list)
    for r in recs:
        p[key(r)].append(dict(t=r["track_id"], r=r["role"], m=r["team"], j=r.get("jersey_number"), p=(np.nan, np.nan),
                              b=r["ltwh"]))
    return cr.score(g, cr.track_smooth(cr.project(p, H), mc.TRACK))


def count(recs, gt, g):
    """Swaps per predicted track, breaks per person."""
    T, P = defaultdict(list), defaultdict(list)
    for i, r in enumerate(recs):
        if i in gt:
            T[r["track_id"]].append((key(r), gt[i]))
            P[gt[i]].append((key(r), r["track_id"]))
    c = Counter()
    for v in T.values():
        rr = runs(sorted(v), MIN_RUN)
        c["tracks"] += 1
        c["swap"] += max(0, len(rr) - 1)
        c["mixed_tracks"] += len(rr) > 1
        n = Counter(x for _, x in v)
        c["boxes"] += len(v)
        c["minority_boxes"] += len(v) - max(n.values())
    here = defaultdict(set)                              # person -> labelled frames (was the person away?)
    for k, L in g.items():
        for d in L:
            here[int(d["t"])].add(k)
    for t, v in P.items():
        rr = runs(sorted(v), MIN_RUN)
        c["people"] += 1
        c["break"] += max(0, len(rr) - 1)
        for a, b in zip(rr, rr[1:]):
            away = any(f not in here[t] for f in range(a[2] + 1, b[1]))
            c["break_left_view" if away else "break_in_view"] += 1
    return c


def run(j):
    split, s = j
    import calib_replay as cr
    import diagnose_losses as dl
    import make_codabench as mc
    import tracker_replay as tr
    d = pickle.loads((tr.TR / f"run_{split}" / "dets" / s / "dets.pkl").read_bytes())
    E = dict(np.load(tr.TR / "emb" / split / f"{s}.npz"))
    kw = dict(tr.TRACKERS["byte_hi_b30_m0.9"])
    kw.pop("kind")
    recs, z = tr.build_records(d, E, tr.byte_track(d["frames"], **kw))
    g, H = cr.load_gt(s), mc.homographies(s)[0]
    gt = gt_of(recs, g, dl.match)
    T = defaultdict(list)
    for i, r in enumerate(recs):
        if r["kind"] == "athlete":
            T[r["track_id"]].append(i)
    res, cnt = {}, {}

    def fin(rs):
        return final(rs, H, g, cr, mc)

    def ids(base, f):
        return [dict(r, track_id=f(i, r)) if r["kind"] == "athlete" else dict(r) for i, r in enumerate(base)]

    # identity of every box: the nearest stable run (>= MIN_RUN frames) of its track, else the track's majority person
    who = {}
    for ii in T.values():
        v = sorted((recs[i]["pos"], gt[i]) for i in ii if i in gt)
        rr = runs(v, MIN_RUN) or ([[Counter(x for _, x in v).most_common(1)[0][0], v[0][0], v[-1][0], len(v)]] if v else [])
        for i in ii:
            f = recs[i]["pos"]
            if rr:
                who[i] = min(rr, key=lambda r: max(r[1] - f, f - r[2], 0))[0]
    taken, true = set(), {}                              # one box per person and frame: matched boxes first
    for i in sorted(who, key=lambda i: gt.get(i) != who[i]):
        k = (recs[i]["pos"], who[i])
        if k not in taken:
            taken.add(k)
            true[i] = who[i]

    def true_id(i, r):
        return 2 * U + true[i] if i in true else U + r["track_id"]

    act = downstream(recs, z, True)
    res["actual"] = fin(act)
    cnt["bytetrack"], cnt["after merge"] = count(recs, gt, g), count(act, gt, g)
    res["ids only"] = fin(ids(act, true_id))
    piece = {i: (t, who.get(i)) for t, ii in T.items() for i in ii}
    num = {v: 3 * U + n for n, v in enumerate(sorted(set(piece.values()), key=str))}
    piece = {i: num[v] for i, v in piece.items()}
    res["split"] = fin(downstream(ids(recs, lambda i, r: piece[i]), z, True))
    own, busy = {}, defaultdict(set)
    for t, ii in sorted(T.items(), key=lambda kv: -len(kv[1])):
        c = Counter(gt[i] for i in ii if i in gt)
        fr = {recs[i]["pos"] for i in ii}
        q = c.most_common(1)[0][0] if c else None
        if q is not None and not busy[q] & fr:
            busy[q] |= fr
            own[t] = 2 * U + q
        else:
            own[t] = U + t
    res["join"] = fin(downstream(ids(recs, lambda i, r: own[r["track_id"]]), z, False))
    res["perfect"] = fin(downstream(ids(recs, true_id), z, False))
    return split, s, res, cnt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--sequences", nargs="*", help="smoke test; writes no report")
    a = ap.parse_args()
    import calib_replay as cr
    jobs = [(sp, s) for sp, L in (("select", cr.SELECT), ("test", cr.TEST)) for s in L
            if not a.sequences or s in a.sequences]
    with Pool(a.procs) as po:
        out = po.map(run, jobs, chunksize=1)
    L = []
    for sp in ("select", "test"):
        rr = [x for x in out if x[0] == sp]
        if not rr:
            continue
        L += ["", f"## {sp}, {len(rr)} clips", "", "| scenario | GS-HOTA | DetA | AssA | gain | w/o SNGS-050 |",
              "|---|---|---|---|---|---|"]
        b = np.mean([x[2]["actual"] for x in rr], 0) * 100
        for n in rr[0][2]:
            v = np.mean([x[2][n] for x in rr], 0) * 100
            v2 = np.mean([x[2][n][0] for x in rr if x[1] != cr.LEAK]) * 100
            L.append(f"| {n} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {v[0] - b[0]:+.2f} | {v2:.2f} |")
        L.append("")
        for n in ("bytetrack", "after merge"):
            L.append(f"- {n}: {dict(sum((x[3][n] for x in rr), Counter()))}")
        L += ["", "| clip | actual | ids only | split | join | perfect | swaps | breaks (after merge) |",
              "|---|---|---|---|---|---|---|---|"]
        for _, s, r, c in rr:
            L.append(f"| {s} | {r['actual'][0] * 100:.1f} | " + " | ".join(
                f"{(r[n][0] - r['actual'][0]) * 100:+.1f}" for n in ("ids only", "split", "join", "perfect")) +
                f" | {c['after merge']['swap']} | {c['after merge']['break']} |")
    md = "\n".join(L)
    print(md)
    if not a.sequences:
        (ROOT / "data/outputs/downstream/tracker/id_ceiling.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
