"""
label_windows.py -- docs/plans/FULL_MATCH_PLAN.md step 5: role and team labels on the SoccerNet windows (no GSR labels).

Input: run_submission.py infer's per-window dumps (data/outputs/downstream/trainset/infer). Per window, as run_submission.py
write: smoothed calibration, ByteTrack in pitch metres. Then:
  wide shot  a frame's pitch positions are used only when it has a smoothed H and >= WIDE_MIN athlete boxes no taller than
             WIDE_H px: close-ups keep a carried H that is wrong (inspect_infer.py), and they give no positions
  tracks     as role_autolabel/autolabel.py prepare: torso colour histogram per track, positions from wide frames only
  roles      autolabel.label (round-2 setting), then gkref.decide per kit group over a whole match (every window of the match
             is one mini-match), settings frozen from GSR select, without jersey numbers (they added nothing on GSR)
Writes labels/<window>.pkl {track: (role, team or None)} plus the track per box, and renders check frames coloured by label.

    python scripts/downstream/trainset/label_windows.py --split val --render 2
"""
import argparse
import json
import pickle
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in ("scripts/downstream/trainset", "scripts/downstream/calibration", "scripts/downstream/tracker", "scripts/downstream/submission",
          "scripts/downstream/role_autolabel", "scripts/downstream/jersey_ocr"):
    sys.path.insert(0, str(ROOT / p))
OUT = ROOT / "data/outputs/downstream/trainset"
IMG = ROOT / "data/pseudo_gsr/test"
WIDE_MIN, WIDE_H = 4, 300
REF_SHARE = 0.2
MOTION = dict(box=0.2, dist=40.0)   # gk_ref_motion.py, chosen on GSR select: goalkeeper = box share >= 0.2 and <= 40 m covered
GK = dict(link=0.25, num=1.01, conc=2, goal=0.3, touch=0.2, crowd=4)   # gkref_report.md, select choice, numbers off


def tracks_of(s):
    dst = OUT / "tracks_v2" / f"{s}.pkl"
    if dst.exists():
        return pickle.loads(dst.read_bytes())
    import autolabel as al
    import kit
    import calib_replay as cr
    import make_codabench as mc
    import oc_replay as ocr
    import tracker_replay as tr
    d = pickle.loads((OUT / "infer" / f"{s}.pkl").read_bytes())
    rows = d["nbjw"]
    Ms = [r["M"] if r["inl"] >= .5 else None for r in rows]
    anchors = cr.build(rows, {mc.CFG: cr.CFGS[mc.CFG]})[0][mc.CFG]
    H = dict(zip([r["fno"] for r in rows], cr.smooth(anchors, Ms, *mc.SMOOTH)))
    ids = ocr.track(d["frames"], Ms=None, Hs=H, **ocr.TRACKERS[ocr.ADOPTED])
    wide = {}
    for f in d["frames"]:
        h = f["ltrb"][:, 3] - f["ltrb"][:, 1] if len(f["ltrb"]) else np.zeros(0)
        wide[f["fno"]] = H.get(f["fno"]) is not None and int((h <= WIDE_H).sum()) >= WIDE_MIN
        f["H"] = H.get(f["fno"]) if wide[f["fno"]] else None          # positions from wide shots only
    recs, z = tr.build_records(d, d["E"], ids)
    pos_of = {int(i): k for k, i in enumerate(z["idx"])}
    T = defaultdict(lambda: {"hist": [], "hist_raw": [], "role": [], "xy": [], "boxes": [], "pos": [], "xyb": [], "ltwh": [], "fno": []})
    by = defaultdict(list)
    for i, r in enumerate(recs):
        if r["kind"] == "athlete":
            by[int(str(r["image_id"])[-6:])].append(i)
    for fno, ii in sorted(by.items()):
        im = cv2.imread(str(IMG / s / "img1" / f"{fno:06d}.jpg"))
        for i in ii:
            r = recs[i]
            t = T[r["track_id"]]
            l_, t_, w, h = r["ltwh"]
            hv = kit.hist_norm(im, (l_, t_, l_ + w, t_ + h))
            hr = al.hist(im, (l_, t_, l_ + w, t_ + h))
            if i in pos_of and hv is not None and hr is not None:
                t["role"].append(z["role"][pos_of[i]])
                t["hist"].append(hv)
                t["hist_raw"].append(hr)
            if r["pitch"]:
                t["xy"].append((r["pitch"]["x_bottom_middle"], r["pitch"]["y_bottom_middle"]))
            t["boxes"].append(None)
            t["pos"].append(r["pos"])
            t["fno"].append(fno)
            t["xyb"].append((r["pitch"]["x_bottom_middle"], r["pitch"]["y_bottom_middle"]) if r["pitch"] else None)
            t["ltwh"].append(tuple(r["ltwh"]))
    out = {}
    for tid, t in T.items():
        if not t["hist"]:
            continue
        hm = np.mean(t["hist"], 0)
        hr = np.mean(t["hist_raw"], 0)
        out[tid] = dict(n=len(t["hist"]), hist=hm / (np.linalg.norm(hm) + 1e-9), hist_raw=hr / (np.linalg.norm(hr) + 1e-9), head=al.ROLES[int(np.argmax(np.mean(t["role"], 0)))],
                        xy=np.array(t["xy"]).reshape(-1, 2), boxes=t["boxes"], pos=t["pos"], xyb=t["xyb"], ltwh=t["ltwh"], fno=t["fno"])
    res = dict(tracks=out, wide=np.mean(list(wide.values())))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(pickle.dumps(res))
    return res


def corner(b, W=1920, H=1080):
    """Box inside a broadcast-graphics zone (channel logo, scoreboard): its centre in the outer 12% of the width and the top 12% /
    bottom 15% of the height. Such boxes get no label; the track keeps its label on its other boxes."""
    x, y = b[0] + b[2] / 2, b[1] + b[3] / 2
    return (x < 0.12 * W or x > 0.88 * W) and (y < 0.12 * H or y > 0.85 * H)


def motion_agree(tr, lab):
    """Keep a goalkeeper / referee label only when the motion rule (time in an 18-yard box and distance covered, gk_ref_motion.py)
    gives the same role; otherwise (or too few positions to tell) no label. GSR: 100% right on select and test, 85% kept."""
    import gk_ref_motion as gm
    out = {}
    for t, (ro, cl) in lab.items():
        if ro in ("goalkeeper", "referee"):
            F = gm.feats(tr[t])
            if F is None:
                continue
            mo = "goalkeeper" if F["box"] >= MOTION["box"] and F["dist"] <= MOTION["dist"] else "referee"
            if mo != ro:
                continue
        out[t] = (ro, cl)
    return out


def fix(tr, lab, ref_share=REF_SHARE):
    """Drop labels of referee tracks on screen with more than 3 referees in >= ref_share of their frames (more officials than
    exist). Logos are handled per box (corner()): stillness rules caught the logo only by also dropping 4-6% of real boxes."""
    lab = dict(lab)
    refs = defaultdict(int)
    for t, (ro, _) in lab.items():
        if ro == "referee":
            for f in tr[t]["fno"]:
                refs[f] += 1
    for t, (ro, _) in list(lab.items()):
        if ro == "referee" and np.mean([refs[f] > 3 for f in tr[t]["fno"]]) >= ref_share:
            del lab[t]
    return lab


def checks(tr, lab):
    """Share of frames with more than 3 referees, more than 11 players of one team, more than 2 goalkeepers."""
    per = defaultdict(lambda: defaultdict(int))
    for t, (ro, cl) in lab.items():
        k = f"team{cl}" if ro == "player" else ro
        for f in tr[t]["fno"]:
            per[f][k] += 1
    n = max(1, len(per))
    return dict(ref4=sum(v["referee"] > 3 for v in per.values()) / n,
                team12=sum(max(v["team0"], v["team1"]) > 11 for v in per.values()) / n,
                gk3=sum(v["goalkeeper"] > 2 for v in per.values()) / n)


CHECK = ["label_check"]
COL = {"player0": (0, 220, 0), "player1": (255, 120, 0), "playerNone": (255, 255, 255), "goalkeeper": (0, 255, 255), "referee": (0, 0, 0), None: (160, 160, 160)}


def render(s, tr, lab, k, rng, frames=None):
    by = defaultdict(list)
    for t, v in tr.items():
        for f, b in zip(v["fno"], v["ltwh"]):
            by[f].append((t, b))
    for f in frames or rng.sample(sorted(by), min(k, len(by))):
        im = cv2.imread(str(IMG / s / "img1" / f"{f:06d}.jpg"))
        for t, (x, y, w, h) in by[f]:
            ro = None if corner((x, y, w, h)) else lab.get(t)
            key = None if ro is None else (f"player{ro[1]}" if ro[0] == "player" else ro[0])
            cv2.rectangle(im, (int(x), int(y)), (int(x + w), int(y + h)), COL[key], 3)
        cv2.imwrite(str(OUT / CHECK[0] / f"{s}_{f:06d}.jpg"), cv2.resize(im, (960, 540)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "train"])
    ap.add_argument("--render", type=int, default=2, help="check frames per window")
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--feat", default="hist", choices=["hist", "hist_raw"], help="kit feature: hist (shade-normalised) or hist_raw")
    ap.add_argument("--nofix", action="store_true", help="skip the logo / too-many-referees fixes")
    ap.add_argument("--same_frames", type=Path, help="render the frames of an earlier check folder")
    ap.add_argument("--check_dir", default="label_check")
    a = ap.parse_args()
    import autolabel as al
    import gkref
    import ref_count as rc
    sp = json.loads((ROOT / "data/pseudo_gsr/split.json").read_text())[a.split]
    idx = json.loads((ROOT / "data/pseudo_gsr/index.json").read_text())
    match = {seq: src.split("/")[0] for src, seq in idx.items()}
    done = [s for s in sp["windows"] if (OUT / "infer" / f"{s}.pkl").exists()]
    print(f"{a.split}: {len(done)} of {len(sp['windows'])} windows inferred", flush=True)
    with Pool(a.procs) as pool:
        T = dict(zip(done, pool.map(tracks_of, done)))
    minis = defaultdict(list)
    for s in done:
        minis[match[s]].append((s, T[s]["tracks"], al.label(T[s]["tracks"], **dict(gkref.BASE, feat=a.feat))))
    (OUT / "labels").mkdir(parents=True, exist_ok=True)
    CHECK[0] = a.check_dir
    (OUT / a.check_dir).mkdir(parents=True, exist_ok=True)
    keep = defaultdict(list)
    if a.same_frames:
        for f in a.same_frames.glob("*.jpg"):
            w, fno = f.stem.split("_")
            keep[w].append(int(fno))
    tot_c = defaultdict(list)
    rng = random.Random(0)
    for m, mini in minis.items():
        if a.feat != "hist":
            mini = [(s_, {t: dict(v, hist=v[a.feat]) for t, v in tr_.items()}, lab_) for s_, tr_, lab_ in mini]
        new = gkref.decide(mini, {}, **GK)
        for s, tr, lab in mini:
            lab = {t: ((new[s, t], None) if (s, t) in new else v) for t, v in lab.items()}
            if not a.nofix:
                lab = motion_agree(tr, rc.one_referee(tr, fix(tr, lab), "drop"))   # ref_count.py: drop won on GSR
            c = checks(tr, lab)
            for k, v in c.items():
                tot_c[k].append(v)
            (OUT / "labels" / f"{s}.pkl").write_bytes(pickle.dumps(lab))
            n = defaultdict(int)
            for t, (ro, _) in lab.items():
                n[ro] += tr[t]["n"]
            tot = sum(v["n"] for v in tr.values())
            print(f"{s} {m[:60]}: wide {T[s]['wide']:.0%}, boxes labelled {sum(n.values()) / max(1, tot):.0%} "
                  + " ".join(f"{r} {v}" for r, v in sorted(n.items())) + " | " + " ".join(f"{k} {v:.1%}" for k, v in c.items()), flush=True)
            if a.render:
                render(s, tr, lab, a.render, rng, keep.get(s))
    print("mean over windows: " + " ".join(f"{k} {np.mean(v):.2%}" for k, v in tot_c.items()))


if __name__ == "__main__":
    main()
