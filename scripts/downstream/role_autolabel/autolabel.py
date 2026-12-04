"""
autolabel.py -- role labels without a role model, for training data on unlabelled footage; checked against GSR's labels (CPU).

Per clip, on tracks (the adopted pitch-metre ByteTrack) of the saved detections:
  1. kit feature per track: mean of its crops' features, either the crop model's team embedding (`emb`) or a torso colour
     histogram (`hist`, no learned model: what transfers to new footage)
  2. teams: KMeans(k) on tracks off the touchlines (median |y| <= 30 m), weighted by length; the two heaviest clusters
  3. a track outside them, or not close to its team (cosine < kit_thr), is an official or a goalkeeper: goalkeeper when its median
     |x| >= gk_x (it stays near a goal), else referee (referee and linesmen; GSR labels both `referee`)
  4. tracks shorter than min_len crops, or whose median position is off the pitch, get no label (not used for training)
Settings chosen on select (macro F1 over player / goalkeeper / referee on labelled boxes), frozen for test. Baseline: the crop
model's own role head, voted per track (trained on GSR, so in-domain here; it does not transfer, see the Barcelona-City diagnosis).

    python scripts/downstream/role_autolabel/autolabel.py
"""
import argparse
import itertools
import json
import pickle
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/downstream/tracker"))
import id_ceiling as ic  # noqa: E402  (sets up the other paths)
import oc_replay as ocr  # noqa: E402

OUT = ROOT / "data/outputs/downstream/role_autolabel"
ROLES = ("player", "goalkeeper", "referee", "other")
GRID = dict(kit_thr={"emb": (0.3, 0.4, 0.5, 0.6, 0.7, 0.8), "hist": (0.5, 0.6, 0.7, 0.8, 0.85, 0.9)},
            gk_x=(25.0, 30.0, 35.0, 40.0), min_len=(10, 25), k=(3, 4, 5), gap=(0.0, 0.05, 0.1, 0.2))


def hist(frame, ltrb):
    """Torso colour: 8 x 4 x 4 HSV histogram of the non-grass pixels of the upper body, Hellinger-normalised."""
    l, t, r, b = ltrb
    w, h = r - l, b - t
    x0, x1 = int(max(0, l + .2 * w)), int(min(frame.shape[1], r - .2 * w))
    y0, y1 = int(max(0, t + .15 * h)), int(min(frame.shape[0], t + .5 * h))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    grass = (hsv[:, 0] >= 30) & (hsv[:, 0] <= 90) & (hsv[:, 1] > 40) & (hsv[:, 2] > 30)
    px = hsv[~grass] if (~grass).sum() >= 0.25 * len(hsv) else hsv
    H, _ = np.histogramdd(px.astype(float), bins=(8, 4, 4), range=((0, 180), (0, 256), (0, 256)))
    v = np.sqrt(H.ravel() / max(1, H.sum()))
    return v / (np.linalg.norm(v) + 1e-9)


def prepare(j):
    """Tracks of one clip with both kit features, positions, the role head's vote, and the matched label per box."""
    split, s = j
    dst = OUT / "cache" / f"{s}.pkl"
    if dst.exists():
        return pickle.loads(dst.read_bytes())
    import calib_replay as cr
    import diagnose_losses as dl
    import make_codabench as mc
    import tracker_replay as tr
    d = pickle.loads((tr.TR / f"run_{split}" / "dets" / s / "dets.pkl").read_bytes())
    E = dict(np.load(tr.TR / "emb" / split / f"{s}.npz"))
    H = mc.homographies(s)[0]
    ids = ocr.track(d["frames"], Ms=None, Hs=H, **ocr.TRACKERS[ocr.ADOPTED])
    recs, z = tr.build_records(d, E, ids)
    g = cr.load_gt(s)
    gp = {k: [x for x in L if x["r"] != "ball"] for k, L in g.items()}
    by = defaultdict(list)
    for i, r in enumerate(recs):
        if r["kind"] == "athlete":
            by[ic.key(r)].append(i)
    m = dl.match(gp, {k: [dict(r="player", b=recs[i]["ltwh"]) for i in ii] for k, ii in by.items()})
    lab = {by[k][j]: (gp[k][i]["r"], gp[k][i]["m"]) for k in m for j, i in m[k].items()}
    pos_of = {int(i): k for k, i in enumerate(z["idx"])}
    files = {int(f.stem): f for f in (ROOT / "data/gsr/valid" / s / "img1").glob("*.jpg")}
    T = defaultdict(lambda: {"emb": [], "hist": [], "role": [], "xy": [], "boxes": [], "pos": [], "xyb": [], "ltwh": []})
    for k, ii in sorted(by.items()):
        im = cv2.imread(str(files[k]))
        for i in ii:
            r = recs[i]
            t = T[r["track_id"]]
            l_, t_, w, h = r["ltwh"]
            hv = hist(im, (l_, t_, l_ + w, t_ + h))
            if i in pos_of and hv is not None:
                t["emb"].append(z["emb"][pos_of[i]].astype(np.float32))
                t["role"].append(z["role"][pos_of[i]])
                t["hist"].append(hv)
            if r["pitch"]:
                t["xy"].append((r["pitch"]["x_bottom_middle"], r["pitch"]["y_bottom_middle"]))
            t["boxes"].append(lab.get(i))                    # (gt role, gt team) or None
            t["pos"].append(r["pos"])                        # per box: frame, pitch xy (or None), image box
            t["xyb"].append((r["pitch"]["x_bottom_middle"], r["pitch"]["y_bottom_middle"]) if r["pitch"] else None)
            t["ltwh"].append(tuple(r["ltwh"]))
    out = {}
    for tid, t in T.items():
        if not t["emb"]:
            continue
        e = np.mean(t["emb"], 0)
        hm = np.mean(t["hist"], 0)
        out[tid] = dict(n=len(t["emb"]), emb=e / (np.linalg.norm(e) + 1e-9), hist=hm / (np.linalg.norm(hm) + 1e-9),
                        head=ROLES[int(np.argmax(np.mean(t["role"], 0)))], xy=np.array(t["xy"]).reshape(-1, 2), boxes=t["boxes"],
                        pos=t["pos"], xyb=t["xyb"], ltwh=t["ltwh"])
    res = (split, s, out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(pickle.dumps(res))
    return res


def label(tracks, feat, kit_thr, gk_x, min_len, k=4, gap=0.0):
    """{track id: (role, team cluster or None)}; tracks without a label are absent. KMeans(k) on the kits of every track not on
    a touchline (linesmen); the two heaviest clusters are the teams. A track is a player of a team when it is in that cluster and
    its cosine to the team centroid is >= kit_thr; any other track is a goalkeeper (median |x| >= gk_x) or a referee."""
    from sklearn.cluster import KMeans
    ok = {t: v for t, v in tracks.items() if v["n"] >= min_len and len(v["xy"])}
    med = {t: np.median(np.abs(v["xy"]), 0) for t, v in ok.items()}
    ok = {t: v for t, v in ok.items() if med[t][0] <= 54.5 and med[t][1] <= 36}      # off the pitch: no label
    fit = [t for t in ok if med[t][1] <= 30]
    if len(fit) < k + 2:
        return {}
    X = np.stack([ok[t][feat] for t in fit])
    w = np.array([ok[t]["n"] for t in fit], float)
    km = KMeans(k, n_init=10, random_state=0).fit(X, sample_weight=w)
    teams = np.argsort([-w[km.labels_ == c].sum() for c in range(k)])[:2]
    C = km.cluster_centers_[teams] / np.linalg.norm(km.cluster_centers_[teams], axis=1, keepdims=True)
    allc = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    out = {}
    for t, v in ok.items():
        s = C @ v[feat]
        if int(np.argmax(allc @ v[feat])) in teams and s.max() >= kit_thr:
            out[t] = ("player", int(s.argmax()))
        elif s.max() < kit_thr - gap:                  # clearly not a team kit; in between: unsure, no label
            out[t] = ("goalkeeper" if med[t][0] >= gk_x else "referee", None)
    return out


def score(data, f):
    """Box-level: role accuracy, per-class precision / recall on labelled boxes, coverage, team split (best permutation per clip)."""
    c, team = Counter(), Counter()
    for split, s, tracks in data:
        lab = f(tracks)
        pairs = Counter()
        for t, v in tracks.items():
            for b in v["boxes"]:
                if b is None:
                    continue
                gr = b[0] if b[0] in ROLES[:3] else "other"
                c["gt", gr] += 1
                if t not in lab:
                    continue
                pr, cl = lab[t]
                c["lab", gr] += 1
                c["pred", pr] += 1
                c["tp", pr] += pr == gr
                if gr == "player" and pr == "player" and b[1] and cl is not None:
                    pairs[cl, b[1]] += 1
        a = pairs[0, "left"] + pairs[1, "right"]
        bb = pairs[0, "right"] + pairs[1, "left"]
        team["ok"] += max(a, bb)
        team["n"] += a + bb
    P = {r: c["tp", r] / max(1, c["pred", r]) for r in ROLES[:3]}
    R = {r: c["tp", r] / max(1, c["gt", r]) for r in ROLES[:3]}
    F = {r: 2 * P[r] * R[r] / max(1e-9, P[r] + R[r]) for r in ROLES[:3]}
    nl = sum(c["lab", r] for r in ROLES)
    return dict(P=P, R=R, F1=float(np.mean(list(F.values()))), acc=sum(c["tp", r] for r in ROLES[:3]) / max(1, nl),
                cover=nl / max(1, sum(c["gt", r] for r in ROLES)), team=team["ok"] / max(1, team["n"]),
                n={r: c["gt", r] for r in ROLES})


def fmt(name, m):
    return (f"| {name} | {m['F1']:.1%} | {m['acc']:.1%} | {m['cover']:.1%} | " +
            " | ".join(f"{m['P'][r]:.1%} / {m['R'][r]:.1%}" for r in ROLES[:3]) + f" | {m['team']:.1%} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    import calib_replay as cr
    with Pool(a.procs) as po:
        data = po.map(prepare, [("select", s) for s in cr.SELECT] + [("test", s) for s in cr.TEST], chunksize=1)
    sp = {k: [x for x in data if x[0] == k] for k in ("select", "test")}
    head = lambda tr: {t: (v["head"], None) for t, v in tr.items() if v["n"] >= 10}  # noqa: E731
    L = ["# Role auto-labeller on GSR (box level, labelled boxes only)", "",
         "| method | macro F1 | accuracy | boxes labelled | player P / R | goalkeeper P / R | referee P / R | team split |",
         "|---|---|---|---|---|---|---|---|"]
    chosen = {}
    for feat in ("emb", "hist"):
        best = None
        for kt, gx, ml, kk, gp in itertools.product(GRID["kit_thr"][feat], GRID["gk_x"], GRID["min_len"], GRID["k"], GRID["gap"]):
            m = score(sp["select"], lambda tr: label(tr, feat, kt, gx, ml, kk, gp))
            # training labels: worst class precision first, then macro F1; at least 90% of boxes labelled
            key = (m["cover"] >= 0.9, min(m["P"].values()), m["F1"])
            if best is None or key > best[2]:
                best = (m, (kt, gx, ml, kk, gp), key)
        chosen[feat] = best[1]
        for k in ("select", "test"):
            L.append(fmt(f"{feat} kit={best[1][0]} gk_x={best[1][1]} min_len={best[1][2]} k={best[1][3]} gap={best[1][4]}, {k}",
                         score(sp[k], lambda tr: label(tr, feat, *best[1]))))
    for k in ("select", "test"):
        L.append(fmt(f"baseline: crop model role head, {k}", score(sp[k], head)))
    m = score(sp["test"], lambda tr: label(tr, "hist", *chosen["hist"]))
    L += ["", f"GT boxes (test): {m['n']}. Settings chosen on select, frozen for test."]
    md = "\n".join(L)
    print(md)
    (OUT / "report.md").write_text(md + "\n", encoding="utf-8")
    (OUT / "chosen.json").write_text(json.dumps(chosen))


if __name__ == "__main__":
    main()
