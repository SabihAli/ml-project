"""
compile_match.py -- [CPU] full-match dataset from infer_match.py's raw outputs: the 75 GS-HOTA batch pipeline's tracking, roles,
teams, jerseys, calibration and smoothing, applied shot by shot, written as GSR-format annotations. The annotations are
PREDICTIONS, not ground truth.

What differs from the 30 s clips the pipeline was built on, and how it is handled:
  cuts       tracking, calibration, smoothing and merging run inside one shot; a shot ends at a scene cut
  replays    frames without the live scoreboard (template matched) after the first time it appears are not labelled
  angles     only shots calibrated to the main camera's position are labelled (others, e.g. close-ups: frame kept, no objects)
  teams      one KMeans(2) for the whole match (midfield, non-referee tracks); sides named per half by each kit's mean pitch x
  roles      goalkeeper = near a goal and unlike both kits; referee from the crop model; everyone else player
  jerseys    blanked when too many team-mates share a number in one frame; raw values kept as pipeline_jersey
Track ids are unique in the match but do not continue across shots; `player_key` (kit + jersey) does, when the jersey is known.

    python scripts/mock_data/compile_match.py --infer data/outputs/mock_match_infer --out data/mock_dataset --match "<name>"
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _d in ("", "scripts/downstream", "scripts/downstream/crop_model", "scripts/downstream/tracker",
           "scripts/downstream/calibration", "scripts/downstream/submission",
           "scripts/pipeline_improvement_1/phase3b", "scripts/pipeline_improvement_1/phase3d"):
    sys.path.insert(0, str(ROOT / _d))
FPS, HI, MIN_SHOT, BALL_THR = 25, 0.40, 50, 0.002
KIT_MIN, DUP_MAX = 0.88, 0.05          # kit cosine below which a track is neither kit; jersey trust limit
CENTRE_TOL, INLIER_PX = 15.0, 15.0    # metres from the camera's median position; pixels


def load_half(d):
    return [r for p in sorted(d.glob("*.pkl")) for r in pickle.loads(p.read_bytes())]


# ----------------------------------------------------------------------------------------------- live scoreboard
def live_mask(halves, thr):
    """Per half, per frame: is the live scoreboard on screen. Template = per-pixel median over frames that look alike."""
    B = [(h, r["pos"], r["board"].astype(np.float32)) for h, rows in halves.items() for r in rows if "board" in r]
    A = np.stack([b for _, _, b in B])[:, :, 30:240]          # the team-name part on the left; clock and score change
    g = A - A.mean((1, 2), keepdims=True)
    g /= np.sqrt((g ** 2).sum((1, 2), keepdims=True)) + 1e-6
    t = np.median(A, 0)                                        # the strip is on screen most of the match
    for _ in range(4):
        tn = t - t.mean()
        tn /= np.sqrt((tn ** 2).sum()) + 1e-6
        ncc = (g * tn).sum((1, 2))
        t = np.median(A[ncc >= np.quantile(ncc, .6)], 0)
    out = {}
    for h, rows in halves.items():
        n = rows[-1]["pos"] + 1
        pos = np.array([p for hh, p, _ in B if hh == h])
        v = np.array([x for (hh, _, _), x in zip(B, ncc) if hh == h])
        k = np.abs(np.arange(n)[:, None] // 5 * 5 - 0)[:, 0]
        m = dict(zip(pos, v >= thr))
        out[h] = (np.array([m.get(int(q), False) for q in k]), v)
    return out, t


# ------------------------------------------------------------------------------------------------------ one shot
def anchor_obs(r):
    import calib_replay as cr
    import make_codabench as mc
    c = cr.CFGS[mc.CFG]
    kp, ln = cr.subpixel(r)
    return cr.Obs(kp, ln, c["off"], c.get("wl", 1.0)), cr.fit_points(cr.complete(kp, ln), c["off"]), c


def centre_obs(j):
    """Well-constrained anchors of one shot (>= 12 keypoints, physically possible, plausible height) for the match centre."""
    _, rows = j
    import calib_replay as cr
    out = []
    for r in rows:
        if "kps" in r and len(r["kps"]) >= 12:
            o, H, c = anchor_obs(r)
            if H is not None:
                o.gate(H)
                q = cr.decompose(cr.refine(H, o, c["fs"]))
                if q is not None and o.n >= 14 and -60 < q[6] < -5:
                    out.append((q, o))
    return out


def pose_grid(C):
    """Look-at poses from the fixed camera centre: 4-parameter starts (rvec, log f)."""
    P = []
    for x in np.linspace(-65, 65, 14):
        for y in np.linspace(-40, 30, 8):
            z = np.array([x, y, 0.0]) - C
            z /= np.linalg.norm(z)
            rx = np.cross([0, 0, 1.0], z)                       # world z points down
            rx /= np.linalg.norm(rx)
            rv = cv2.Rodrigues(np.stack([rx, np.cross(z, rx), z]))[0].ravel()
            P += [np.r_[rv, np.log(f)] for f in (1300, 2000, 3000, 4500, 7000)]
    return P


def shot_job(j):
    """Calibration of one shot. The main camera does not move, so its centre C is fixed for the whole match; each keyframe
    fits rotation and zoom only (several starts) and must agree with the detected points, else it has no H.
    Frames further than SMOOTH frames from an accepted keyframe stay without H."""
    h, rows, C, grid = j
    import calib_replay as cr
    import make_codabench as mc
    from scipy.optimize import least_squares
    cv2.setNumThreads(1)
    Ms = [r["M"] if r["inl"] >= .5 else None for r in rows]
    Pg = np.stack([cr.cam_P(np.r_[g, C]) for g in grid])
    anchors, prev, err = [], None, []
    for r in rows:
        anchors.append(None)
        if "kps" not in r:
            continue
        o, H, c = anchor_obs(r)
        if len(o.w) < 4:
            continue
        W, I = o.w.copy(), o.im.copy()
        X = np.c_[W, np.ones(len(W))]

        def res(P):
            q = X @ P.T
            return np.clip(q[:, :2] / np.where(np.abs(q[:, 2:]) < 1e-6, 1e-6, q[:, 2:]) - I, -1e5, 1e5)

        def kp_err(P):
            return np.where((X @ P.T)[:, 2] * np.sign(P[2, 2]) > 0, np.linalg.norm(res(P), axis=1), 1e4)
        q = np.einsum("nij,kj->nki", Pg, X)
        d = np.linalg.norm(q[..., :2] / np.where(np.abs(q[..., 2:]) < 1e-6, 1e-6, q[..., 2:]) - I, axis=2)
        d = np.minimum(np.where(q[..., 2] > 0, d, 1e4), 400).mean(1)
        starts = [grid[i] for i in np.argsort(d)[:3]] + ([prev] if prev is not None else [])
        q = cr.decompose(H) if H is not None else None
        if q is not None:
            starts.append(q[:4])
        best = None
        for s0 in starts:
            try:
                f = least_squares(lambda p: res(cr.cam_P(np.r_[p, C])).ravel(), s0, loss="soft_l1", f_scale=c["fs"], max_nfev=40,
                                  x_scale=cr.POSE_SCALE)
            except (np.linalg.LinAlgError, ValueError):
                continue
            e = kp_err(cr.cam_P(np.r_[f.x, C]))
            if best is None or (-(e < INLIER_PX).sum(), np.median(e)) < best[0]:
                best = (-(e < INLIER_PX).sum(), np.median(e)), f.x, e
        if best is None:
            continue
        _, x, e = best
        ok = e < INLIER_PX
        spread = np.linalg.svd(W[ok] - W[ok].mean(0), compute_uv=False)[-1] if ok.sum() >= 4 else 0
        if ok.sum() < 4 or ok.mean() < .6 or not 800 < np.exp(x[3]) < 12000 or spread < 2:
            continue
        Hi = np.linalg.inv(cr.cam_P(np.r_[x, C]))
        o.gate(Hi / Hi[2, 2])
        try:
            Hf = cr.fit_cam(np.r_[x, C], o, C, c["sig"], c["fs"])
            if np.isfinite(Hf).all() and np.median(np.linalg.norm(cr.ap(np.linalg.inv(Hf), W) - I, axis=1)) <= INLIER_PX:
                Hi = Hf
        except (np.linalg.LinAlgError, ValueError):
            pass
        anchors[-1], prev = Hi / Hi[2, 2], x
        err.append(float(np.median(e)))
    H = cr.smooth(anchors, Ms, *mc.SMOOTH)
    idx = np.flatnonzero([a is not None for a in anchors])
    for t in range(len(H)):
        i = np.searchsorted(idx, t)
        g = min([abs(t - idx[v]) for v in (i - 1, i) if 0 <= v < len(idx)], default=10 ** 9)
        if H[t] is not None and (g > mc.SMOOTH[0] or cr.decompose(H[t]) is None):
            H[t] = None
    return h, H, len(idx), sum("kps" in r for r in rows), err


def track_job(j):
    """ByteTrack inside one labelled shot -> records with pitch positions, crop outputs, votes."""
    sid, rows, H = j
    import tracker_replay as tr
    tr.HI = HI
    frames = [{"pos": r["pos"], "image_id": str(r["pos"]), "fno": r["fno"], "ltrb": r["ltrb"], "conf": r["conf"], "ball": None,
               "H": Hi} for r, Hi in zip(rows, H)]
    # Not the batch pipeline's pitch-metre / 3-frame tracker: its short memory relies on the jersey merge to rejoin tracks,
    # and here jerseys are untrusted, so the merge is off (tried 2026-11-29: 27,338 -> 72,025 ids, boxes in 250+ frame
    # tracks 54% -> 27%). Switch once jerseys are trusted on the match.
    kw = dict(tr.TRACKERS["byte_hi_b30_m0.9"], feed=HI)
    kw.pop("kind")
    ids = tr.byte_track(frames, **kw)
    E = {k: np.concatenate([r[k] for r in rows]) for k in ("ok", "role", "d1", "d2", "emb")}
    recs, z = tr.build_records({"frames": frames}, E, ids)
    return sid, recs, z


def in_pitch(p, m=3.0):
    return p is not None and abs(p["x_bottom_middle"]) <= 52.5 + m and abs(p["y_bottom_middle"]) <= 34 + m


# ------------------------------------------------------------------------------------------------------- writing
def pitch_of(H, box, shift=None):
    import calib_replay as cr
    x, y, w, hh = box
    q = cr.ap(H, np.array([[x, y + hh], [x + w, y + hh], [x + w / 2, y + hh]]))
    raw = q.copy()
    if shift is not None:
        q = q + (np.array(shift) - q[2])
    k = ("x_bottom_left", "y_bottom_left", "x_bottom_right", "y_bottom_right", "x_bottom_middle", "y_bottom_middle")
    return dict(zip(k, (round(float(v), 4) for v in q.ravel()))), dict(zip(k, (round(float(v), 4) for v in raw.ravel())))


def write_clip(j):
    out, num, half, s0, frames, objs, match = j
    name, anns, images, tracks = f"SNGS-{num}", [], [], set()
    for t, f in enumerate(frames):
        iid = f"2{num}{t + 1:06d}"
        images.append({"is_labeled": f["labelled"], "image_id": iid, "file_name": f"{t + 1:06d}.jpg", "height": 1080, "width": 1920,
                       "has_labeled_person": f["labelled"], "has_labeled_pitch": False, "has_labeled_camera": False,
                       "ignore_regions_y": [], "ignore_regions_x": [], "video_frame": f["fno"], "live": f["live"], "shot_id": f["shot"]})
        for o in objs.get(f["pos"], []):
            tracks.add(o["track_id"])
            anns.append({"id": f"2{num}{len(anns) + 1:06d}", "image_id": iid, "supercategory": "object", **o})
    sec = s0 / FPS

    def clock(x):
        return f"{half} - {int(x // 60):02d}:{int(x % 60):02d}"
    n = len(frames)
    cats = [{"supercategory": "object", "id": i, "name": nm}
            for i, nm in ((1, "player"), (2, "goalkeeper"), (3, "referee"), (4, "ball"), (7, "other"))]
    d = {"info": {"version": "1.3", "game_id": match, "id": str(num), "num_tracklets": str(len(tracks)), "action_position": "0",
                  "action_class": "none", "visibility": "visible", "game_time_start": clock(sec),
                  "game_time_stop": clock(sec + n / FPS), "clip_start": str(int(sec * 1000)), "clip_stop": str(int((sec + n / FPS) * 1000)),
                  "name": name, "im_dir": "img1", "frame_rate": FPS, "seq_length": n, "im_ext": ".jpg",
                  "source": "pipeline predictions, not ground truth"},
         "images": images, "annotations": anns, "categories": cats}
    p = out / "valid" / name / "Labels-GameState.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, separators=(",", ":")), encoding="utf8")
    return {"name": name, "half": half, "start_s": round(sec, 2), "frames": n, "labelled_frames": sum(f["labelled"] for f in frames),
            "objects": len(anns), "bytes": p.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--infer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--match", default="match")
    ap.add_argument("--board_thr", type=float, default=0.5)
    ap.add_argument("--first", type=int, default=700)
    ap.add_argument("--clip_s", type=int, default=30)
    ap.add_argument("--procs", type=int, default=10)
    a = ap.parse_args()
    import e2e_crop_model as e2e
    import calib_replay as cr
    import decode_trajectory as dt
    import live_decode_ceiling as ldc
    from sklearn.cluster import KMeans
    halves = {int(p.name[-1]): load_half(p) for p in sorted(a.infer.glob("half*")) if p.is_dir()}
    halves = {h: r for h, r in halves.items() if r}
    live, tmpl = live_mask(halves, a.board_thr)
    for h, rows in halves.items():
        seen = np.flatnonzero(live[h][0])
        first = int(seen[0]) if len(seen) else 0
        live[h][0][:first] = True                              # the strip appears a little after kick-off
        last = int(seen[-1]) if len(seen) else len(rows) - 1   # it goes away at the final whistle
        print(f"half {h}: {len(rows)} frames, scoreboard from {first / FPS:.0f} s to {last / FPS / 60:.1f} min, on screen "
              f"{live[h][0].mean():.0%}; NCC pct 5/25/50/75 {np.percentile(live[h][1], [5, 25, 50, 75]).round(2)}", flush=True)
    # shots
    jobs = []
    for h, rows in halves.items():
        L, s = live[h][0], 0
        for t in range(1, len(rows) + 1):
            if t == len(rows) or rows[t]["cut"] or L[t] != L[t - 1]:
                if t - s >= MIN_SHOT and L[s]:
                    jobs.append((h, rows[s:t]))
                s = t
    import make_codabench as mk
    with Pool(a.procs) as po:
        per_shot = po.map(centre_obs, jobs, chunksize=1)
        good = [x for v in per_shot for x in v[::max(1, len(v) // 12)]]
        m = np.median([q[4:7] for q, _ in good], 0)
        good = [(q, o) for q, o in good if np.linalg.norm(q[4:7] - m) < CENTRE_TOL]
        main_c = cr.estimate_centre([q for q, _ in good], [o for _, o in good], cr.CFGS[mk.CFG]["fs"], n=160)
        grid = pose_grid(main_c)
        shots = po.map(shot_job, [(h, r, main_c, grid) for h, r in jobs], chunksize=1)
    keep = [(h, rows, H) for (h, H, na, _, _), (_, rows) in zip(shots, jobs)
            if na >= 3 and sum(x is not None for x in H) >= MIN_SHOT]
    print(f"{len(shots)} live shots >= {MIN_SHOT} frames; main camera at {main_c.round(1)} from {len(good)} keyframes; keyframes "
          f"accepted {sum(s[2] for s in shots)} of {sum(s[3] for s in shots)}, median residual pct 50/90 "
          f"{np.percentile([e for s in shots for e in s[4]], [50, 90]).round(1)} px; {len(keep)} shots kept, "
          f"{sum(len(r) for _, r, _ in keep) / FPS / 60:.1f} min", flush=True)
    with Pool(a.procs) as po:
        res = po.map(track_job, [(i, r, H) for i, (h, r, H) in enumerate(keep)], chunksize=1)
        arrs = {i: dt.arrays([x["pos"] for x in r], [x["ball"] for x in r]) for i, (h, r, H) in enumerate(keep)}
        balls = ldc.live_preds(ldc.decode_live(arrs, 25, 2, po), BALL_THR)
    # Roles and kits, per match. The crop model's own role head fails on unseen kits (it calls a whole outfield kit
    # goalkeepers), so only its referee call is used: kits = KMeans(2) on midfield non-referee tracks; a goalkeeper is a
    # track near a goal that looks like neither kit. The model's own role and jersey are kept as pipeline_role / pipeline_jersey.
    info, tracks = {}, []
    for sid, recs, z in res:
        pos_of = {int(i): k for k, i in enumerate(z["idx"])}
        tr = defaultdict(list)
        for i, r in enumerate(recs):
            tr[r["track_id"]].append(i)
        for t, ii in tr.items():
            ks = [pos_of[i] for i in ii if i in pos_of]
            if not ks:
                info[sid, t] = ("player", None, 0.0)
                continue
            e = z["emb"][ks].astype(np.float32).mean(0)
            xs = [recs[i]["pitch"]["x_bottom_middle"] for i in ii if in_pitch(recs[i]["pitch"])]
            info[sid, t] = (e2e.ROLES[int(np.argmax(z["role"][ks].mean(0)))], e / (np.linalg.norm(e) + 1e-9),
                            float(np.mean(xs)) if xs else 0.0)
            if info[sid, t][0] != "referee" and len(ks) >= 15 and xs and abs(info[sid, t][2]) < 35:
                tracks.append((info[sid, t][1], len(ks)))
    E, w = np.stack([x[0] for x in tracks]), np.array([x[1] for x in tracks])
    km = KMeans(2, n_init=20, random_state=0).fit(E, sample_weight=w)
    C = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
    top = np.sort(E @ C.T, 1)
    print(f"kits: frames {[int(w[km.labels_ == k].sum()) for k in (0, 1)]}, centroid cosine {C[0] @ C[1]:.3f}, tracks whose two "
          f"kit similarities differ by < 0.01: {w[top[:, 1] - top[:, 0] < .01].sum() / w.sum():.1%} of frames", flush=True)

    def role_kit(sid, t):
        ro, e, x = info[sid, t]
        if ro == "referee" or e is None:
            return ("referee" if ro == "referee" else "player"), None
        s = C @ e
        if s.max() < KIT_MIN:
            return ("goalkeeper" if abs(x) > 25 else "other"), None
        return "player", int(s.argmax())
    X = defaultdict(list)
    for sid, recs, z in res:
        for r in recs:
            ro, k = role_kit(sid, r["track_id"])
            if k is not None and in_pitch(r["pitch"]):
                X[keep[sid][0], k].append(r["pitch"]["x_bottom_middle"])
    side = {}
    for h in halves:
        m0, m1 = (np.mean(X[h, k]) if X[h, k] else 0 for k in (0, 1))
        side[h] = {0: "left", 1: "right"} if m0 <= m1 else {0: "right", 1: "left"}
        print(f"half {h}: mean x kit0 {m0:.2f}, kit1 {m1:.2f} -> kit 0 is {side[h][0]}")
    # labels, merge, smoothing, projection
    objs, base, stats, jers = {h: defaultdict(list) for h in halves}, 0, Counter(), Counter()
    lab = {h: set() for h in halves}
    shot_of = {h: {} for h in halves}
    nj = dup = 0
    for sid, recs, z in res:
        h, rows, H = keep[sid]
        for r in recs:
            ro, k = role_kit(sid, r["track_id"])
            r["role"], r["team"] = ro, side[h][k] if k is not None else None
            r["pr"] = info[sid, r["track_id"]][0] if r["kind"] == "athlete" else None
        gx = defaultdict(list)
        for r in recs:
            if r["role"] == "goalkeeper" and r["pitch"]:
                gx[r["track_id"]].append(r["pitch"]["x_bottom_middle"])
        for r in recs:
            if r["track_id"] in gx and r["role"] == "goalkeeper":
                r["team"] = "left" if np.mean(gx[r["track_id"]]) < 0 else "right"
        e2e.apply_jersey(recs, e2e.crop_jersey_votes(recs, z), 0.5, 0.0)
        c = Counter((r["pos"], r["team"], r["jersey_number"]) for r in recs if r.get("jersey_number") and r["team"])
        nj += sum(c.values())
        dup += sum(v for v in c.values() if v > 1)
    # a number shown by two players of one team in one frame is wrong at least once: do we trust the jerseys at all?
    dup_rate = dup / max(1, nj)
    trusted = dup_rate <= DUP_MAX
    print(f"jerseys: {nj} boxes, {dup_rate:.1%} share their number with a team-mate in the same frame -> "
          f"{'kept' if trusted else 'blanked, no track merging (pipeline_jersey keeps the raw value)'}", flush=True)
    for sid, recs, z in res:
        h, rows, H = keep[sid]
        Hp = {r["pos"]: x for r, x in zip(rows, H)}
        n_ok = Counter(r["pos"] for r in recs if in_pitch(r["pitch"]))
        if trusted:
            e2e.merge_tracks(recs, max_gap=750)                # merges on role + team + jersey
        p = defaultdict(list)
        for r in recs:
            p[r["pos"]].append(dict(t=r["track_id"], r=r["role"], m=r["team"], j=r.get("jersey_number"), p=(np.nan, np.nan), b=r["ltwh"], pr=r["pr"]))
        q = cr.track_smooth(cr.project(p, Hp), 8)
        remap = {}
        for pos in (r["pos"] for r in rows):
            if Hp.get(pos) is None or n_ok[pos] < 4:           # not a usable pitch view
                continue
            lab[h].add(pos)
            shot_of[h][pos] = sid
            seen = set()
            for d in q.get(pos, []):
                if not np.isfinite(d["p"][0]) or d["t"] in seen or abs(d["p"][0]) > 62.5 or abs(d["p"][1]) > 44:
                    stats["dropped"] += 1
                    continue
                seen.add(d["t"])
                tid = remap.setdefault(d["t"], base + len(remap) + 1)
                bp, raw = pitch_of(Hp[pos], d["b"], d["p"])
                x, y, w, hh = (round(float(v), 1) for v in d["b"])
                pg = d["r"] in ("player", "goalkeeper")
                key = None
                if trusted and pg and d["m"] and d["j"]:
                    k = next(k for k in (0, 1) if side[h][k] == d["m"])
                    key = f"kit{k}_{d['j']}"
                    jers[key] += 1
                stats[d["r"]] += 1
                objs[h][pos].append({"track_id": tid, "category_id": {"player": 1, "goalkeeper": 2, "referee": 3}.get(d["r"], 7),
                                     "attributes": {"role": d["r"], "jersey": d["j"] if pg and trusted else None, "team": d["m"] if pg else None},
                                     "bbox_image": {"x": x, "y": y, "x_center": round(x + w / 2, 1), "y_center": round(y + hh / 2, 1),
                                                    "w": w, "h": hh},
                                     "bbox_pitch": bp, "bbox_pitch_raw": raw, "player_key": key,
                                     "pipeline_role": d["pr"], "pipeline_jersey": d["j"] if pg else None})
            b = balls[sid].get(pos)
            if b is not None:
                box = (b[0] - 7, b[1] - 7, 14, 14)
                bp, raw = pitch_of(Hp[pos], box)
                if abs(bp["x_bottom_middle"]) <= 62.5 and abs(bp["y_bottom_middle"]) <= 44:
                    stats["ball"] += 1
                    objs[h][pos].append({"track_id": 0, "category_id": 4, "attributes": {"role": "ball", "jersey": None, "team": None},
                                         "bbox_image": {"x": round(box[0], 1), "y": round(box[1], 1), "x_center": round(b[0], 1),
                                                        "y_center": round(b[1], 1), "w": 14, "h": 14},
                                         "bbox_pitch": bp, "bbox_pitch_raw": raw, "score": round(float(b[2]), 4), "player_key": None})
        base += len(remap)
    if (a.out / "valid").exists():
        shutil.rmtree(a.out / "valid")
    cj, num, per = [], a.first, FPS * a.clip_s
    for h, rows in halves.items():
        fr = [{"pos": r["pos"], "fno": r["fno"], "labelled": r["pos"] in lab[h], "live": bool(live[h][0][r["pos"]]),
               "shot": shot_of[h].get(r["pos"])} for r in rows]
        for s in range(0, len(fr), per):
            f = fr[s:s + per]
            cj.append((a.out, num, h, s, f, {x["pos"]: objs[h][x["pos"]] for x in f if x["pos"] in objs[h]}, a.match))
            num += 1
    with Pool(a.procs) as po:
        idx = po.map(write_clip, cj, chunksize=1)
    (a.out / "valid" / "sequences_info.json").write_text(json.dumps(
        {"version": "1.3", "valid": [{"id": i, "name": c["name"], "n_frames": c["frames"]} for i, c in enumerate(idx)]}, indent=1))
    tot, lb = sum(c["frames"] for c in idx), sum(c["labelled_frames"] for c in idx)
    doc = {"match": a.match, "source": "predictions of the batch pipeline (75.05 GS-HOTA with the repo scorer, 68.27 with sn-trackeval, "
           "15 GSR valid clips); NOT ground truth", "fps": FPS, "frames": tot, "labelled_frames": lb, "kit_side_by_half": side,
           "main_camera_m": main_c.tolist(), "objects": dict(stats), "tracks": base, "jersey_duplicate_rate": dup_rate, "jerseys_trusted": trusted,
           "raw_player_key_frames": dict(jers.most_common()),
           "clips": idx}
    (a.out / "match.json").write_text(json.dumps(doc, indent=1))
    print(f"{len(idx)} clips, {tot} frames, labelled {lb} ({lb / tot:.0%}, {lb / FPS / 60:.1f} min), {dict(stats)}, {base} tracks, "
          f"{sum(c['bytes'] for c in idx) / 1e9:.2f} GB")
    print("player keys:", jers.most_common(40))


if __name__ == "__main__":
    main()
