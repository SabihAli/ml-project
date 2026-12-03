"""
oc_replay.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 6.3: OC-SORT (Ultralytics) against ByteTrack on the saved detections,
through the 76.60 batch chain (votes, merge, calibration, smoothing; id_ceiling.py's code). CPU.

Families (settings chosen on select inside each family; --split test scores the controls and the chosen ones):
  byte_wrap     control: gsr_pipeline.track.ByteTracker, match 0.9 (the 76.60 pipeline)
  byte          the same tracker, ids taken by detection index instead of the wrapper's greedy IoU matching
  byte_cmc      + camera compensation by optical flow (the dumps' frame-to-frame M, not the calibrator's H)
  oc, oc_cmc    OC-SORT, without / with the same compensation
  byte_pitch, oc_pitch   tracked in metres: each person is an S x S m square at the feet, smoothed homography (+-25 frames,
                so batch only)

    python scripts/downstream/tracker/oc_replay.py --split select
    python scripts/downstream/tracker/oc_replay.py --split test --trackers <chosen names>
"""
import argparse
import itertools
import json
import pickle
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/downstream/tracker"))
import id_ceiling as ic  # noqa: E402  (also sets up the other script paths)
from ultralytics.trackers.byte_tracker import BYTETracker  # noqa: E402
from ultralytics.trackers.oc_sort import OCSORT  # noqa: E402

OUT = ROOT / "data/outputs/downstream/tracker"
HI = 0.40
ADOPTED = "byte_pitch_S4.0_m0.9_b3"   # adopted 2026-11-29 for the batch pipeline (user); test 79.77 repo scorer


def warp_pt(M, p):
    q = M @ np.array([p[0], p[1], 1.0])
    return q[:2] / q[2]


def jac(M, p):
    """Local 2x2 linear part of the homography M at p."""
    q = M @ np.array([p[0], p[1], 1.0])
    return (M[:2, :2] - np.outer(q[:2] / q[2], M[2, :2])) / q[2]


def warp_box(M, b):
    c = np.array([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]])
    q = np.array([warp_pt(M, x) for x in c])
    return np.r_[q.min(0), q.max(0)].astype(np.float32)


def warp_mean(M, mean, cov):
    A = jac(M, mean[:2])
    s = np.sqrt(abs(np.linalg.det(A)))
    J = np.eye(8)
    J[:2, :2], J[4:6, 4:6], J[3, 3], J[7, 7] = A, A, s, s
    out = J @ mean
    out[:2] = warp_pt(M, mean[:2])
    return out, J @ cov @ J.T


class CMC:
    """Warp every track's state (and OC-SORT's stored observations) from the previous frame to this one."""
    M = None

    def _pre_first_associate(self, pool, unconfirmed, img, results_high):
        if self.M is None:
            return
        for t in list(pool) + list(unconfirmed):
            t.mean, t.covariance = warp_mean(self.M, t.mean, t.covariance)
            if hasattr(t, "observations"):
                t.observations = {k: warp_box(self.M, b) for k, b in t.observations.items()}
                if t.last_observation[0] >= 0:
                    t.last_observation = warp_box(self.M, t.last_observation)
                if t._saved_mean is not None:
                    t._saved_mean, t._saved_covariance = warp_mean(self.M, t._saved_mean, t._saved_covariance)
                if t.velocity is not None:
                    v = jac(self.M, t.mean[:2]) @ t.velocity
                    n = np.linalg.norm(v)
                    t.velocity = (v / n if n > 1e-6 else v).astype(np.float32)


class ByteCMC(CMC, BYTETracker):
    pass


class OCCMC(CMC, OCSORT):
    pass


class Dets:
    def __init__(self, conf, xyxy):
        self.conf, self.xyxy, self.cls = conf, xyxy, np.zeros(len(conf), np.float32)
        self.xywh = np.c_[(xyxy[:, :2] + xyxy[:, 2:]) / 2, xyxy[:, 2:] - xyxy[:, :2]]

    def __getitem__(self, i):
        return Dets(self.conf[i], self.xyxy[i])

    def __len__(self):
        return len(self.conf)


def track(frames, kind, Ms, Hs, cmc=False, pitch=None, match=0.9, buf=30, inertia=0.2, delta_t=3, use_byte=False, fuse=True):
    """Track id per flattened detection (None = dropped). Ids come from the tracker's own detection index."""
    import tracker_replay as tr
    args = SimpleNamespace(track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25, track_buffer=buf,
                           match_thresh=match, fuse_score=fuse, inertia=inertia, delta_t=delta_t, use_byte=use_byte)
    tk = {"byte": ByteCMC, "oc": OCCMC}[kind](args)
    out, nxt = [], tr.SINGLETON
    for k, f in enumerate(frames):
        keep = np.where(f["conf"] >= HI)[0]
        b = f["ltrb"][keep].astype(np.float32)
        if pitch:
            import calib_replay as cr
            H = Hs.get(f["fno"])
            if H is None or not len(b):
                b, use = np.zeros((0, 4), np.float32), np.zeros(0, int)
            else:
                q = cr.ap(H, np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]])
                use = np.where(np.isfinite(q).all(1) & (np.abs(q).max(1) < 200))[0]
                q = q[use] + 300.0                       # positive coordinates (OC-SORT reads x1 < 0 as "no observation")
                b = np.c_[q - pitch / 2, q + pitch / 2].astype(np.float32)
        else:
            use = np.arange(len(keep))
        tk.M = Ms[k] if cmc else None
        t = tk.update(Dets(f["conf"][keep][use].astype(np.float32), b.reshape(-1, 4)))
        ids = [None] * len(f["conf"])
        for row in np.asarray(t).reshape(-1, 8) if len(t) else []:
            ids[keep[use[int(row[7])]]] = int(row[4])
        for i in keep:
            if ids[i] is None:
                ids[i], nxt = nxt, nxt + 1
        out += ids
    return out


TRACKERS = {"byte_wrap": None, "byte": dict(kind="byte"), "byte_m0.8": dict(kind="byte", match=0.8)}
for m, i, c in itertools.product((0.8, 0.9, 0.95), (0.05, 0.2, 0.4), (False, True)):
    TRACKERS[f"oc{'_cmc' * c}_m{m}_i{i}"] = dict(kind="oc", match=m, inertia=i, cmc=c)
for m, b in itertools.product((0.8, 0.9, 0.95), (30, 75)):
    TRACKERS[f"byte_cmc_m{m}_b{b}"] = dict(kind="byte", match=m, buf=b, cmc=True)
for b in (15, 75):
    for c in (False, True):
        TRACKERS[f"oc{'_cmc' * c}_m0.9_i0.2_b{b}"] = dict(kind="oc", buf=b, cmc=c)
for S, m in itertools.product((1.5, 2.5, 4.0), (0.8, 0.9)):
    TRACKERS[f"byte_pitch_S{S}_m{m}"] = dict(kind="byte", pitch=S, match=m)
    for i in (0.05, 0.2):
        TRACKERS[f"oc_pitch_S{S}_m{m}_i{i}"] = dict(kind="oc", pitch=S, match=m, inertia=i)

# second round: past the first round's edges
for m in (0.6, 0.7, 0.75, 0.85):
    TRACKERS[f"byte_cmc_m{m}_b30"] = dict(kind="byte", match=m, cmc=True)
for m, i in itertools.product((0.6, 0.7, 0.75, 0.8, 0.85), (0.0, 0.02, 0.05)):
    TRACKERS[f"oc_cmc_m{m}_i{i}"] = dict(kind="oc", match=m, inertia=i, cmc=True)
for m in (0.8, 0.9):
    TRACKERS[f"oc_cmc_m{m}_i0.0_byte2"] = dict(kind="oc", match=m, inertia=0.0, cmc=True, use_byte=True)
for b in (5, 10):
    TRACKERS[f"oc_m0.9_i0.2_b{b}"] = dict(kind="oc", buf=b)
    TRACKERS[f"byte_cmc_m0.8_b{b}"] = dict(kind="byte", match=0.8, buf=b, cmc=True)
for S in (6.0, 8.0):
    TRACKERS[f"byte_pitch_S{S}_m0.9"] = dict(kind="byte", pitch=S)
    for i in (0.0, 0.05):
        TRACKERS[f"oc_pitch_S{S}_m0.9_i{i}"] = dict(kind="oc", pitch=S, inertia=i)
TRACKERS["oc_pitch_S4.0_m0.9_i0.0"] = dict(kind="oc", pitch=4.0, inertia=0.0)

# third round: short buffers for every family, so buffer and compensation are not confounded
for b in (1, 2, 3, 5, 10, 15):
    for m in (0.8, 0.9):
        TRACKERS[f"byte_m{m}_b{b}"] = dict(kind="byte", match=m, buf=b)
        TRACKERS[f"byte_cmc_m{m}_b{b}"] = dict(kind="byte", match=m, buf=b, cmc=True)
    TRACKERS[f"oc_cmc_m0.8_i0.02_b{b}"] = dict(kind="oc", inertia=0.02, match=0.8, buf=b, cmc=True)
    TRACKERS[f"oc_cmc_m0.9_i0.2_b{b}"] = dict(kind="oc", buf=b, cmc=True)
    TRACKERS[f"oc_m0.9_i0.2_b{b}"] = dict(kind="oc", buf=b)
    TRACKERS[f"byte_pitch_S4.0_m0.9_b{b}"] = dict(kind="byte", pitch=4.0, buf=b)
    TRACKERS[f"oc_pitch_S4.0_m0.9_i0.05_b{b}"] = dict(kind="oc", pitch=4.0, inertia=0.05, buf=b)


def family(n):
    for f in ("byte_wrap", "byte_cmc", "byte_pitch", "oc_cmc", "oc_pitch", "oc", "byte"):
        if n.startswith(f):
            return f


def run(j):
    split, s, names = j
    import calib_replay as cr
    import diagnose_losses as dl
    import make_codabench as mc
    import tracker_replay as tr
    d = pickle.loads((tr.TR / f"run_{split}" / "dets" / s / "dets.pkl").read_bytes())
    E = dict(np.load(tr.TR / "emb" / split / f"{s}.npz"))
    rows = {r["fno"]: r for r in pickle.loads((cr.DUMPS / f"{s}.pkl").read_bytes())}
    Ms = []
    for f in d["frames"]:
        r = rows.get(f["fno"])
        Ms.append(r["M"] if r is not None and r["M"] is not None and r["inl"] >= .5 else None)
    g, H = cr.load_gt(s), mc.homographies(s)[0]
    res = {}
    for n in names:
        if n == "byte_wrap":
            kw = dict(tr.TRACKERS["byte_hi_b30_m0.9"])
            kw.pop("kind")
            ids = tr.byte_track(d["frames"], **kw)
        else:
            ids = track(d["frames"], Ms=Ms, Hs=H, **TRACKERS[n])
        recs, z = tr.build_records(d, E, ids)
        gt = ic.gt_of(recs, g, dl.match)
        act = ic.downstream(recs, z, True)
        res[n] = (ic.final(act, H, g, cr, mc), ic.count(recs, gt, g), ic.count(act, gt, g))
    return s, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["select", "test"], default="select")
    ap.add_argument("--trackers", nargs="*", default=list(TRACKERS))
    ap.add_argument("--sequences", nargs="*")
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import calib_replay as cr
    seqs = a.sequences or (cr.SELECT if a.split == "select" else cr.TEST)
    with Pool(min(a.procs, len(seqs))) as po:
        out = po.map(run, [(a.split, s, a.trackers) for s in seqs], chunksize=1)
    tot = {}
    for n in a.trackers:
        v = np.mean([r[n][0] for _, r in out], 0) * 100
        nl = np.mean([r[n][0][0] for s, r in out if s != cr.LEAK]) * 100
        b, m = (sum((r[n][k] for _, r in out), Counter()) for k in (1, 2))
        tot[n] = dict(hota=v[0], det=v[1], ass=v[2], nl=nl, b=b, m=m, per={s: r[n][0][0] * 100 for s, r in out})
    L = [f"# OC-SORT replay: {a.split}, {len(seqs)} clips, 76.60 batch chain", "",
         "Swaps / breaks: tracker alone -> after the merge (runs >= 5 frames).", "",
         "| tracker | GS-HOTA | DetA | AssA | w/o SNGS-050 | swaps | breaks | wrong boxes after merge |", "|---|---|---|---|---|---|---|---|"]
    for n, t in sorted(tot.items(), key=lambda kv: -kv[1]["hota"]):
        L.append(f"| {n} | {t['hota']:.2f} | {t['det']:.2f} | {t['ass']:.2f} | {t['nl']:.2f} | {t['b']['swap']} -> {t['m']['swap']} | "
                 f"{t['b']['break']} -> {t['m']['break']} | {t['m']['minority_boxes'] / max(1, t['m']['boxes']):.1%} |")
    best = defaultdict(lambda: (None, -1))
    for n, t in tot.items():
        if t["hota"] > best[family(n)][1]:
            best[family(n)] = (n, t["hota"])
    L += ["", "Best per family: " + ", ".join(f"{f}: `{n}` {h:.2f}" for f, (n, h) in best.items()), ""]
    if "byte_wrap" in tot:
        bs = [n for n, _ in best.values()]
        L += ["| clip | " + " | ".join(bs) + " |", "|---|" + "---|" * len(bs)]
        L += [f"| {s} | " + " | ".join(f"{tot[n]['per'][s]:.1f}" for n in bs) + " |" for s in seqs]
    md = "\n".join(L)
    print(md)
    if not a.sequences:
        (OUT / f"oc_replay_{a.split}{a.tag}.md").write_text(md + "\n", encoding="utf-8")
        (OUT / f"oc_replay_{a.split}{a.tag}.json").write_text(json.dumps(tot, default=float))


if __name__ == "__main__":
    main()
