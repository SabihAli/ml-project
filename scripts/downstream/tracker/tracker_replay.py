"""
tracker_replay.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 5: trackers re-run on variant C's saved raw detections
(gshota_live.py --save_dets: 1920 student athletes conf >= 0.1, T2 live ball, LiveCalibrator H per frame), scored
end to end with the c1 crop model downstream (embed_dets.py outputs).

Trackers:
  byte_*   gsr_pipeline/track.py ByteTracker (Ultralytics BYTETracker), with its buffer / thresholds varied; "hi" feeds
           only detections >= 0.40 (what variant C ran), "lo" feeds >= 0.1 (ByteTrack's second stage gets the low
           boxes; unmatched low boxes are dropped).
  own_*    a ByteTrack-style tracker written here so the pieces can be switched on one at a time:
           cmc   camera-motion compensation: each frame every track's box is warped by inv(H_t) H_{t-1}
                 (the calibrator's homographies; identity when either is missing);
           app   appearance in the first association: cost = (1 - w)(1 - IoU) + w * cosine distance of the crop
                 model's team embedding (running mean per track);
           reid  third association for high boxes left over: lost tracks up to `reid` frames old, gated by pitch
                 distance (<= 10 m/s x gap + 4 m), same role, no jersey conflict (both known and different), team
                 embedding cosine distance <= 0.3; Hungarian on distance + appearance. `need_jersey`: the box's
                 number (conf >= 0.5) must equal the track's;
           short frames a lost track stays in the IoU association (default 30, ByteTrack's buffer).
Downstream per tracker (all frozen from earlier steps): batch best (larger-margin sides + merge, thr 0.5), batch no
merge, online stored record (fit 250, sticky sides, merge age 50) and online emitted feed (fit 75, no merge).
Official GS-HOTA with ball, jersey scored. Tracker chosen on select per column, frozen for test.

    python scripts/downstream/tracker/tracker_replay.py
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import pickle
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "crop_model"))
TR = ROOT / "data" / "outputs" / "downstream" / "tracker"
HI = 0.40
BALL_TRACK_ID, SINGLETON = 90_000, 100_000

TRACKERS = {
    "byte_hi_b30 (variant C)": dict(kind="byte", feed=HI, track_buffer=30),
    "byte_lo_b30": dict(kind="byte", feed=0.1, track_buffer=30),
    "byte_hi_b75": dict(kind="byte", feed=HI, track_buffer=75),
    "byte_hi_b150": dict(kind="byte", feed=HI, track_buffer=150),
    "byte_lo_b150": dict(kind="byte", feed=0.1, track_buffer=150),
    "byte_hi_b150_m0.9": dict(kind="byte", feed=HI, track_buffer=150, match_thresh=0.9),
    "byte_hi_b30_m0.9": dict(kind="byte", feed=HI, track_buffer=30, match_thresh=0.9),
    "byte_hi_b75_m0.9": dict(kind="byte", feed=HI, track_buffer=75, match_thresh=0.9),
    "byte_hi_b250_m0.9": dict(kind="byte", feed=HI, track_buffer=250, match_thresh=0.9),
    "byte_lo_b150_m0.9": dict(kind="byte", feed=0.1, track_buffer=150, match_thresh=0.9),
    "byte_hi_b150_m0.95": dict(kind="byte", feed=HI, track_buffer=150, match_thresh=0.95),
    "own_iou": dict(kind="own"),
    "own_cmc": dict(kind="own", cmc=True),
    "own_cmc_app": dict(kind="own", cmc=True, app=0.3),
    "own_reid250": dict(kind="own", reid=250),
    "own_cmc_reid125": dict(kind="own", cmc=True, reid=125),
    "own_cmc_reid250": dict(kind="own", cmc=True, reid=250),
    "own_cmc_reid750": dict(kind="own", cmc=True, reid=750),
    "own_cmc_app_reid250": dict(kind="own", cmc=True, app=0.3, reid=250),
    "own_short75": dict(kind="own", short=75),
    "own_cmc_short75": dict(kind="own", cmc=True, short=75),
    "own_reid250_jersey": dict(kind="own", reid=250, need_jersey=True),
    "own_cmc_reid250_jersey": dict(kind="own", cmc=True, reid=250, need_jersey=True),
    "own_cmc_reid750_jersey": dict(kind="own", cmc=True, reid=750, need_jersey=True),
}


# ------------------------------------------------------------------------------------------------ own tracker
def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    l = np.maximum(a[:, None, 0], b[None, :, 0])
    t = np.maximum(a[:, None, 1], b[None, :, 1])
    r = np.minimum(a[:, None, 2], b[None, :, 2])
    bt = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(r - l, 0, None) * np.clip(bt - t, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def warp_box(box, M):
    pts = np.array([[box[0], box[1], 1], [box[2], box[1], 1], [box[0], box[3], 1], [box[2], box[3], 1]]) @ M.T
    pts = pts[:, :2] / pts[:, 2:3]
    if not np.isfinite(pts).all():
        return box
    return np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])


def pitch_xy(H, box):
    if H is None:
        return None
    p = np.array([(box[0] + box[2]) / 2, box[3], 1.0]) @ H.T
    if abs(p[2]) < 1e-9:
        return None
    p = p[:2] / p[2]
    return p if np.isfinite(p).all() else None


def det_number(d1, d2):
    a1, a2 = int(d1.argmax()), int(d2.argmax())
    if a2 == 10 or a1 == 0:
        return None, 0.0
    return (str(a2) if a1 == 10 else f"{a1}{a2}"), float(d1.max() * d2.max())


def own_track(frames, E, cmc=False, app=0.0, reid=0, short=30, vmax=10.0, slack=4.0, need_jersey=False):
    """Returns per flattened detection a track id (or None = drop)."""
    tracks, nid, out, j0 = {}, 1, [], 0
    H_prev = None
    for f in frames:
        n = len(f["conf"])
        boxes, conf = f["ltrb"].astype(np.float64), f["conf"]
        H = f.get("H")
        M = None
        if cmc and H is not None and H_prev is not None:
            try:
                M = np.linalg.inv(H) @ H_prev
            except np.linalg.LinAlgError:
                M = None
        H_prev = H if H is not None else H_prev
        for tr in tracks.values():
            if M is not None:
                tr["box"] = warp_box(tr["box"], M)
            if tr["lost"] < 10:
                tr["box"] = tr["box"] + np.r_[tr["v"], tr["v"]]
        ids = [None] * n
        ok = E["ok"][j0:j0 + n]
        emb = E["emb"][j0:j0 + n].astype(np.float32)
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
        hi = [i for i in range(n) if conf[i] >= HI]
        lo = [i for i in range(n) if conf[i] < HI]

        def temb(t):
            e = tracks[t]["emb"]
            return None if e is None else e / (np.linalg.norm(e) + 1e-9)

        def assign(tids, dets, cost, thr):
            if not tids or not dets:
                return [], tids, dets
            C = np.where(np.isfinite(cost), cost, 1e6)
            r, c = linear_sum_assignment(C)
            m = [(tids[i], dets[k]) for i, k in zip(r, c) if C[i, k] <= thr]
            mt, md = {a for a, _ in m}, {b for _, b in m}
            return m, [t for t in tids if t not in mt], [d for d in dets if d not in md]

        # stage 1: high boxes vs tracks lost <= short
        t1 = [t for t, tr in tracks.items() if tr["lost"] <= short]
        tb = np.array([tracks[t]["box"] for t in t1]).reshape(-1, 4)
        iou = iou_matrix(tb, boxes[hi])
        cost = 1 - iou
        if app > 0:
            for a_, t in enumerate(t1):
                te = temb(t)
                for b_, i in enumerate(hi):
                    if te is not None and ok[i]:
                        cost[a_, b_] = (1 - app) * cost[a_, b_] + app * (1 - float(te @ emb[i]))
        cost[iou < 0.1] = np.inf
        m1, rest_t, rest_h = assign(t1, hi, cost, 0.8)
        # stage 2: low boxes vs tracks seen last frame
        t2 = [t for t in rest_t if tracks[t]["lost"] == 0]
        iou2 = iou_matrix(np.array([tracks[t]["box"] for t in t2]).reshape(-1, 4), boxes[lo])
        m2, _, _ = assign(t2, lo, 1 - iou2, 0.5)
        # stage 3: long-term re-identification
        m3 = []
        if reid and rest_h:
            matched = {t for t, _ in m1 + m2}
            t3 = [t for t, tr in tracks.items() if t not in matched and 0 < tr["lost"] <= reid]
            C = np.full((len(t3), len(rest_h)), np.inf)
            for a_, t in enumerate(t3):
                tr, te = tracks[t], temb(t)
                tro = int(tr["role"].argmax()) if tr["role"].any() else None
                tj = max(tr["jt"].items(), key=lambda kv: kv[1])[0] if tr["jt"] else None
                for b_, i in enumerate(rest_h):
                    p = pitch_xy(H, boxes[i])
                    if p is None or tr["p"] is None or not ok[i] or te is None:
                        continue
                    d = float(np.hypot(*(p - tr["p"])))
                    if d > vmax * tr["lost"] / 25.0 + slack:
                        continue
                    if tro is not None and int(E["role"][j0 + i].argmax()) != tro:
                        continue
                    num, nc = det_number(E["d1"][j0 + i], E["d2"][j0 + i])
                    if tj and num and nc >= 0.5 and num != tj:
                        continue
                    if need_jersey and not (tj and num and nc >= 0.5 and num == tj):
                        continue
                    cd = 1 - float(te @ emb[i])
                    if cd > 0.3:
                        continue
                    C[a_, b_] = cd + d / (vmax * tr["lost"] / 25.0 + slack)
            m3, _, rest_h = assign(t3, rest_h, C, 1e5)
        for t, i in m1 + m2 + m3:
            tr = tracks[t]
            old_c = (tr["box"][:2] + tr["box"][2:]) / 2
            new_c = (boxes[i][:2] + boxes[i][2:]) / 2
            if tr["lost"] == 0:
                tr["v"] = 0.7 * tr["v"] + 0.3 * (new_c - old_c)
            else:
                tr["v"] = np.zeros(2)
            tr["box"], tr["lost"], ids[i] = boxes[i].copy(), 0, t
            p = pitch_xy(H, boxes[i])
            tr["p"] = p if p is not None else tr["p"]
            if ok[i]:
                tr["emb"] = emb[i].copy() if tr["emb"] is None else tr["emb"] + emb[i]
                tr["role"] = tr["role"] + E["role"][j0 + i]
                num, nc = det_number(E["d1"][j0 + i], E["d2"][j0 + i])
                if num and nc >= 0.5:
                    tr["jt"][num] += nc
        matched_t = {t for t, _ in m1 + m2 + m3}
        for t, tr in list(tracks.items()):
            if t not in matched_t:
                tr["lost"] += 1
                if tr["lost"] > max(short, reid):
                    del tracks[t]
        for i in rest_h:
            tracks[nid] = {"box": boxes[i].copy(), "v": np.zeros(2), "lost": 0, "p": pitch_xy(H, boxes[i]),
                           "emb": emb[i].copy() if ok[i] else None, "role": E["role"][j0 + i].copy() if ok[i]
                           else np.zeros(4), "jt": defaultdict(float)}
            ids[i] = nid
            nid += 1
        out += ids
        j0 += n
    return out


def byte_track(frames, feed, **kw):
    from gsr_pipeline.track import ByteTracker
    tk = ByteTracker(**{"track_high_thresh": 0.25, "track_low_thresh": 0.1, "new_track_thresh": 0.25,
                        "match_thresh": 0.8, **kw})
    out, nxt = [], SINGLETON
    for f in frames:
        keep = np.where(f["conf"] >= feed)[0]
        df = pd.DataFrame({"bbox_ltwh": [(l, t, r - l, b - t) for l, t, r, b in f["ltrb"][keep].tolist()],
                           "bbox_ltrb": [tuple(x) for x in f["ltrb"][keep].tolist()],
                           "conf": f["conf"][keep].astype(float), "bbox_conf": f["conf"][keep].astype(float),
                           "cls_id": 0, "class_id": 0})
        tr = tk.update(df, (1080, 1920))
        ids = [None] * len(f["conf"])
        for k, tid in zip(keep, tr["track_id"].tolist() if len(tr) else []):
            if pd.isna(tid):
                if f["conf"][k] >= HI:
                    ids[k], nxt = nxt, nxt + 1
            else:
                ids[k] = int(tid)
        out += ids
    return out


# ------------------------------------------------------------------------------------------------ records, scoring
def build_records(d, E, ids):
    from gsr_pipeline.calibrate import project_detections
    recs, zi, j0 = [], [], 0
    for f in d["frames"]:
        n = len(f["conf"])
        keep = [i for i in range(n) if ids[j0 + i] is not None]
        rows = [{"bbox_ltwh": (float(l), float(t), float(r - l), float(b - t))}
                for l, t, r, b in f["ltrb"][keep]]
        kinds = ["athlete"] * len(keep)
        if f["ball"] is not None:
            rows.append({"bbox_ltwh": tuple(float(v) for v in f["ball"]["bbox_ltwh"])})
            kinds.append("ball")
        if rows:
            df = project_detections(pd.DataFrame(rows), f.get("H"))
            for k, (row, kind) in enumerate(zip(df.itertuples(), kinds)):
                pitch = row.bbox_pitch if isinstance(row.bbox_pitch, dict) else None
                if kind == "athlete":
                    i = keep[k]
                    if E["ok"][j0 + i]:
                        zi.append((len(recs), j0 + i))
                    tid = ids[j0 + i]
                else:
                    tid = BALL_TRACK_ID
                recs.append({"image_id": f["image_id"], "pos": f["pos"], "kind": kind, "track_id": tid,
                             "ltwh": row.bbox_ltwh, "pitch": pitch, "desc": None})
        j0 += n
    ri, ei = (np.array([a for a, _ in zi]), np.array([b for _, b in zi])) if zi else (np.zeros(0, int),) * 2
    z = {"idx": ri, "role": E["role"][ei], "d1": E["d1"][ei], "d2": E["d2"][ei], "emb": E["emb"][ei]}
    return recs, z


def score_all(recs, z, meta, seq, split, name):
    import e2e_crop_model as e2e
    import online_sim as osim
    import rescore_roles as rr
    gt = ROOT / "data" / "gsr" / "valid" / seq
    res = {}

    def sc(label, rs):
        p = TR / "preds" / split / name / label / seq / "predictions.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        rr.gl.pbe.write_predictions(rs, meta, p)
        with contextlib.redirect_stdout(io.StringIO()):
            res[label] = rr.gl.pbe.score_gshota(gt, p, use_jersey=True)["with_ball"]

    mm = [dict(r) for r in recs]
    e2e.crop_roles_teams(mm, z, "max_margin")
    votes = e2e.crop_jersey_votes(mm, z)
    nomerge = [dict(r) for r in mm]
    e2e.apply_jersey(nomerge, votes, 0.5, 0.0)
    sc("batch_nomerge", nomerge)
    e2e.apply_jersey(mm, votes, 0.5, 0.0)
    e2e.merge_tracks(mm, max_gap=750)
    sc("batch_merge", mm)
    _, rv = osim.simulate(recs, z, 250, 0, True, 50)
    sc("online_stored", rv)
    em, _ = osim.simulate(recs, z, 75, 0, True, None)
    sc("online_emitted", em)
    return res


def job(j):
    split, seq, name = j
    d = pickle.loads((TR / f"run_{split}" / "dets" / seq / "dets.pkl").read_bytes())
    E = dict(np.load(TR / "emb" / split / f"{seq}.npz"))
    kw = dict(TRACKERS[name])
    kind = kw.pop("kind")
    ids = byte_track(d["frames"], **kw) if kind == "byte" else own_track(d["frames"], E, **kw)
    recs, z = build_records(d, E, ids)
    n_ids = len({r["track_id"] for r in recs if r["kind"] == "athlete"})
    res = score_all(recs, z, d["metadata"], seq, split, "".join(c if c.isalnum() or c == "." else "_" for c in name))
    print(f"{split} {seq} {name}: {n_ids} ids, " + ", ".join(f"{k} {v['gs_hota']:.2%}" for k, v in res.items()),
          flush=True)
    return split, seq, name, {"ids": n_ids, **res}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--trackers", nargs="*", default=list(TRACKERS))
    ap.add_argument("--sequences", nargs="*", default=None, help="smoke test")
    a = ap.parse_args()
    jobs = [(sp, p.name, n) for sp in ("select", "test") if (TR / f"run_{sp}" / "dets").exists()
            for p in sorted((TR / f"run_{sp}" / "dets").iterdir()) if (TR / "emb" / sp / f"{p.name}.npz").exists()
            if (a.sequences is None or p.name in a.sequences) for n in a.trackers]
    with Pool(a.procs) as pool:
        out = pool.map(job, jobs, chunksize=1)
    by = defaultdict(lambda: defaultdict(dict))
    for sp, s, n, r in out:
        by[sp][n][s] = r
    cols = ("batch_merge", "batch_nomerge", "online_stored", "online_emitted")

    def m(sp, n, c, f="gs_hota", nl=False):
        ss = [s for s in by[sp][n] if not (nl and s == "SNGS-050")]
        return float(np.mean([by[sp][n][s][c][f] for s in ss])) if ss else float("nan")

    L = ["# Tracker replay (step 5)", "",
         "Variant C raw detections; c1 crop model downstream; official GS-HOTA with ball. Columns: batch with merge "
         "(larger-margin sides, thr 0.5, gap 750), batch no merge, online stored record (fit 250, merge age 50), "
         "online emitted feed (fit 75, no merge). select / test; AssA on test in brackets.", "",
         "| tracker | ids / seq (test) | " + " | ".join(f"{c} select | {c} test" for c in cols) + " |",
         "|---|---|" + "---|---|" * len(cols)]
    for n in a.trackers:
        ids = np.mean([by["test"][n][s]["ids"] for s in by["test"][n]]) if by["test"][n] else float("nan")
        L.append(f"| {n} | {ids:.0f} | " + " | ".join(
            f"{m('select', n, c):.2%} | {m('test', n, c):.2%} ({m('test', n, c, 'ass_a'):.1%})" for c in cols) + " |")
    L += ["", "Chosen on select per column, frozen for test:", "",
          "| column | tracker | select | test | test w/o SNGS-050 | test DetA | test AssA |", "|---|---|---|---|---|---|---|"]
    for c in cols:
        b = max(a.trackers, key=lambda n: m("select", n, c))
        L.append(f"| {c} | `{b}` | {m('select', b, c):.2%} | **{m('test', b, c):.2%}** | {m('test', b, c, nl=True):.2%} | "
                 f"{m('test', b, c, 'det_a'):.2%} | {m('test', b, c, 'ass_a'):.2%} |")
    md = "\n".join(L) + "\n"
    print(md)
    (TR / "report.md").write_text(md, encoding="utf-8")
    (TR / "results.json").write_text(json.dumps(by, default=float))


if __name__ == "__main__":
    main()
