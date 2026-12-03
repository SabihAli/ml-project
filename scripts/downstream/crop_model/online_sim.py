"""
online_sim.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 4.6: can the batch-only parts of the crop-model winner
(larger-margin side naming + track merge on role / team / jersey) run on a stream? Replays variant C's records frame
by frame with the c1 crop model's cached outputs (e2e_crop_model.py embed), using only the past.

Per frame t:
  - per track running role (mean role probs so far), embedding, jersey tally (per-crop conf >= THR);
  - team clusters: KMeans(2) once at frame `fit_at` on player crops seen so far; before that, team unknown;
  - side naming: mean pitch x per cluster over the past `win` frames (or everything so far); `sticky`: the naming
    changes only when the current window's gap between the two means beats the gap the current naming was made on;
    otherwise the latest window always decides;
  - online merge: a track B at least `min_age` frames old, with role / team / jersey known, takes the id of an
    earlier track A that ended before B began, same labels, gap <= 750, reachable (e2e's rule). Never undone.

Two scores per setting (official GS-HOTA, jersey scored):
  emitted  every box labelled as it would have gone out at its frame (running labels, id as known then);
  revised  the stored record after late corrections: final per-track labels, final side naming, online merges
           applied to the whole of the merged track.
Settings chosen on select, frozen for test.

    python scripts/downstream/crop_model/online_sim.py --weights runs/crop_model/c1_osnet_256/weights/best.pt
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import e2e_crop_model as e2e  # noqa: E402

ROOT, OUT, REC, ROLES = e2e.ROOT, e2e.OUT, e2e.REC, e2e.ROLES
THR, MAX_GAP, VMAX, SLACK = 0.5, 750, 10.0, 5.0
FIT_AT = (75, 250)
WIN = (250, 0)         # 0 = everything so far
STICKY = (True, False)
MIN_AGE = (50, 250, None)  # None = no merge


def crop_number(z):
    a1, a2 = z["d1"].argmax(1), z["d2"].argmax(1)
    conf = z["d1"].max(1) * z["d2"].max(1)
    out = []
    for k in range(len(a1)):
        if a2[k] == 10 or (a1[k] == 0):
            out.append(None)
        else:
            out.append(str(a2[k]) if a1[k] == 10 else f"{a1[k]}{a2[k]}")
    return out, conf


def simulate(recs, z, fit_at, win, sticky, min_age):
    from sklearn.cluster import KMeans
    pos_of = {int(i): k for k, i in enumerate(z["idx"])}
    nums, conf = crop_number(z)
    E = z["emb"].astype(np.float32)
    frames = defaultdict(list)
    for i, r in enumerate(recs):
        frames[r["pos"]].append(i)
    T = max(frames) + 1
    rsum, esum, jt = defaultdict(lambda: np.zeros(4)), {}, defaultdict(lambda: defaultdict(float))
    first, last, p0, p1 = {}, {}, {}, {}
    seen_crops = []                     # (k, track) for KMeans fit
    C = None
    cl_x = []                           # (pos, cluster, x) of player boxes
    naming, naming_gap = None, -1.0
    parent, used_head, used_tail = {}, set(), set()
    emitted = {}

    def root(t):
        while t in parent:
            t = parent[t]
        return t

    def role(t):
        return ROLES[int(np.argmax(rsum[t]))] if rsum[t].any() else "player"

    def cluster(t):
        if C is None or t not in esum:
            return None
        e = esum[t] / (np.linalg.norm(esum[t]) + 1e-9)
        return int(np.argmax(C @ e))

    def jersey(t):
        return max(jt[t].items(), key=lambda kv: kv[1])[0] if jt[t] else None

    def team(t, x_mean=None):
        ro = role(t)
        if ro == "player":
            c = cluster(t)
            return naming[c] if (c is not None and naming) else None
        if ro == "goalkeeper" and x_mean is not None:
            return "left" if x_mean < 0 else "right"
        return None

    gk_x = defaultdict(list)
    for t_ in range(T):
        idx = frames.get(t_, [])
        for i in idx:
            r = recs[i]
            if r["kind"] != "athlete":
                continue
            tr = r["track_id"]
            first.setdefault(tr, t_)
            last[tr] = t_
            if r["pitch"]:
                p1[tr] = r["pitch"]
                p0.setdefault(tr, r["pitch"])
                gk_x[tr].append(r["pitch"]["x_bottom_middle"])
            k = pos_of.get(i)
            if k is None:
                continue
            rsum[tr] += z["role"][k]
            esum[tr] = esum.get(tr, 0) + E[k]
            if nums[k] and conf[k] >= THR:
                jt[tr][nums[k]] += float(conf[k])
            if t_ < fit_at:
                seen_crops.append((k, tr))
        if t_ == fit_at - 1 or (t_ == T - 1 and C is None):
            ks = [k for k, tr in seen_crops if role(tr) == "player"]
            if len(ks) >= 4:
                km = KMeans(2, n_init=10, random_state=0).fit(E[ks])
                C = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
                for i2 in (i for tt in range(t_ + 1) for i in frames.get(tt, [])):   # backfill cluster x history
                    r2 = recs[i2]
                    if r2["kind"] == "athlete" and r2["pitch"] and role(r2["track_id"]) == "player":
                        c = cluster(r2["track_id"])
                        cl_x.append((r2["pos"], c, r2["pitch"]["x_bottom_middle"]))
        elif C is not None:
            for i in idx:
                r = recs[i]
                if r["kind"] == "athlete" and r["pitch"] and role(r["track_id"]) == "player":
                    cl_x.append((t_, cluster(r["track_id"]), r["pitch"]["x_bottom_middle"]))
        if C is not None and cl_x:
            lo = t_ - win if win else -1
            xs = {0: [], 1: []}
            for p, c, x in reversed(cl_x):
                if p <= lo:
                    break
                xs[c].append(x)
            if xs[0] and xs[1]:
                g = abs(np.mean(xs[1]) - np.mean(xs[0]))
                nm = {0: "left", 1: "right"} if np.mean(xs[0]) <= np.mean(xs[1]) else {0: "right", 1: "left"}
                if not sticky or naming is None or g > naming_gap:
                    naming, naming_gap = nm, g
        if min_age is not None and C is not None:
            for i in idx:
                b = recs[i]["track_id"] if recs[i]["kind"] == "athlete" else None
                if b is None or b in used_head or t_ - first[b] < min_age or (t_ - first[b] - min_age) % 25:
                    continue
                lb = (role(b), team(b, np.mean(gk_x[b]) if gk_x[b] else None), jersey(b))
                if lb[0] not in ("player", "goalkeeper") or not lb[1] or not lb[2]:
                    continue
                best = None
                for a in list(last):
                    if a == b or a in used_tail or last[a] >= first[b] or first[b] - last[a] > MAX_GAP:
                        continue
                    if root(a) == root(b):
                        continue
                    la = (role(a), team(a, np.mean(gk_x[a]) if gk_x[a] else None), jersey(a))
                    if la != lb:
                        continue
                    gap = first[b] - last[a]
                    if a in p1 and b in p0:
                        d = np.hypot(p1[a]["x_bottom_middle"] - p0[b]["x_bottom_middle"],
                                     p1[a]["y_bottom_middle"] - p0[b]["y_bottom_middle"])
                        if d > VMAX * gap / 25.0 + SLACK:
                            continue
                    if best is None or gap < best[0]:
                        best = (gap, a)
                if best:
                    parent[b] = best[1]
                    used_tail.add(best[1])
                    used_head.add(b)
        for i in idx:
            r = recs[i]
            if r["kind"] == "athlete":
                tr = r["track_id"]
                ro = role(tr)
                emitted[i] = (root(tr), ro, team(tr, np.mean(gk_x[tr]) if gk_x[tr] else None),
                              jersey(tr) if ro in ("player", "goalkeeper") else None)
    em = [dict(r) for r in recs]
    rv = [dict(r) for r in recs]
    for i, r in enumerate(recs):
        if r["kind"] == "ball":
            for L in (em, rv):
                L[i].update(role="ball", team=None, jersey_number=None)
            continue
        tr = r["track_id"]
        tid, ro, te, je = emitted[i]
        em[i].update(track_id=tid, role=ro, team=te, jersey_number=je)
        ro = role(tr)
        rv[i].update(track_id=root(tr), role=ro, team=team(tr, np.mean(gk_x[tr]) if gk_x[tr] else None),
                     jersey_number=jersey(tr) if ro in ("player", "goalkeeper") else None)
    return em, rv


def job(j):
    import rescore_roles as rr
    split, seq, tag = j
    d = pickle.loads((REC[split] / seq / "records.pkl").read_bytes())
    z = dict(np.load(OUT / tag / split / f"{seq}.npz"))
    gt = ROOT / "data" / "gsr" / "valid" / seq
    res = {}
    for fa, w, st, ma in itertools.product(FIT_AT, WIN, STICKY, MIN_AGE):
        name = f"fit{fa}_win{w}_{'sticky' if st else 'latest'}_age{ma}"
        em, rv = simulate(d["records"], z, fa, w, st, ma)
        res[name] = {}
        for kind, recs in (("emitted", em), ("revised", rv)):
            p = OUT / tag / "online" / split / kind / seq / "predictions.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            rr.gl.pbe.write_predictions(recs, d["metadata"], p)
            with contextlib.redirect_stdout(io.StringIO()):
                res[name][kind] = rr.gl.pbe.score_gshota(gt, p, use_jersey=True)["with_ball"]
    print(f"{split} {seq} done", flush=True)
    return split, seq, res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    tag = e2e.tag_of(a.weights)
    jobs = [(sp, p.stem, tag) for sp in ("select", "test") for p in sorted((OUT / tag / sp).glob("*.npz"))]
    with Pool(a.procs) as pool:
        out = pool.map(job, jobs)
    by = defaultdict(dict)
    for sp, s, r in out:
        by[sp][s] = r
    m = lambda sp, n, k, f="gs_hota", ss=None: float(np.mean([by[sp][s][n][k][f] for s in (ss or by[sp])]))  # noqa: E731
    names = list(next(iter(by["select"].values())))
    nl = [s for s in by["test"] if s != "SNGS-050"]
    L = [f"# Online side naming + track merge: `{a.weights}`", "",
         "Frame-by-frame replay with only the past. GS-HOTA with ball, jersey scored (official). Each row chosen on "
         "select by its own column; batch reference (whole clip): select 71.93%, test 69.45%; crop model with "
         "today's side rule, no merge: test 60.60%.", "",
         "| chosen for | setting | select emitted | select revised | test emitted | test revised | "
         "test emitted w/o 050 | test revised w/o 050 |", "|---|---|---|---|---|---|---|---|"]
    picks = {"emitted (live feed)": max(names, key=lambda n: m("select", n, "emitted")),
             "revised (stored record)": max(names, key=lambda n: m("select", n, "revised")),
             "emitted, no merge": max([n for n in names if n.endswith("ageNone")], key=lambda n: m("select", n, "emitted")),
             "revised, no merge": max([n for n in names if n.endswith("ageNone")], key=lambda n: m("select", n, "revised"))}
    for lab, n in picks.items():
        L.append(f"| {lab} | `{n}` | {m('select', n, 'emitted'):.2%} | {m('select', n, 'revised'):.2%} | "
                 f"**{m('test', n, 'emitted'):.2%}** | **{m('test', n, 'revised'):.2%}** | "
                 f"{m('test', n, 'emitted', ss=nl):.2%} | {m('test', n, 'revised', ss=nl):.2%} |")
    L += ["", "All settings (select emitted / revised, test emitted / revised):", "",
          "| setting | sel em | sel rv | test em | test rv |", "|---|---|---|---|---|"]
    for n in sorted(names, key=lambda n: -m("select", n, "revised")):
        L.append(f"| `{n}` | {m('select', n, 'emitted'):.2%} | {m('select', n, 'revised'):.2%} | "
                 f"{m('test', n, 'emitted'):.2%} | {m('test', n, 'revised'):.2%} |")
    md = "\n".join(L) + "\n"
    print(md)
    (OUT / tag / "online_report.md").write_text(md, encoding="utf-8")
    (OUT / tag / "online_results.json").write_text(json.dumps(by, default=float))


if __name__ == "__main__":
    main()
