"""
run_submission.py -- the best batch pipeline on any GSR split folder -> codabench submission zip (tracklab/SNGS-XXX.json).

  infer   [GPU] per clip: 1920 student on every frame (raw athletes conf >= 0.1), crop model on every box, LiveCalibrator
          H (as gshota_live.py: what side naming and track merging use), NBJW keypoints + lines every 5th frame and camera
          motion (collect_nbjw_cpu.py's dump). Reads frames only, never labels. Resumable per clip.
  write   [CPU] ByteTrack (match_thresh 0.9) -> roles / teams / jerseys -> merge -> frozen calibration and smoothing -> zip.
  score   [CPU] SoccerNet's own scorer (sn-trackeval) on the written folder, when the split's labels are on disk.

The ball is left out: sn-trackeval ignores it. --student_conf is the athlete threshold chosen on select.

    python scripts/downstream/submission/run_submission.py infer --split test --student <best.pt> --crop <best.pt> --out <dir>
    python scripts/downstream/submission/run_submission.py write --split test --out <dir>
    python scripts/downstream/submission/run_submission.py score --split test --out <dir> --trackeval <sn-trackeval>
"""

from __future__ import annotations

import os

os.environ.setdefault("TEACHER_OFFS", "-1,1")      # the student's channel layout, before the motion module is imported

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zipfile  # noqa: E402
from collections import defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
for _d in ("", "scripts/downstream", "scripts/downstream/crop_model", "scripts/downstream/tracker",
           "scripts/downstream/calibration", "scripts/downstream/submission",
           "scripts/pipeline_improvement_1/phase3b", "scripts/pipeline_improvement_1/phase3d"):
    sys.path.insert(0, str(ROOT / _d))
DIGIT = {"train": 1, "valid": 2, "test": 3}


def clips(a):
    return a.sequences or sorted(p.name for p in (base(a) / a.split).glob("*-*") if p.is_dir())


def base(a):
    """data/gsr, or another folder laid out like it (--data, e.g. data/pseudo_gsr for the SoccerNet windows)."""
    return a.data if a.data else ROOT / "data/gsr"


# --------------------------------------------------------------------------------------------------------- infer [GPU]
def infer(a) -> None:
    import torch
    import yaml
    from ultralytics import YOLO
    import train_crop_model as tcm
    import train_teacher_yolo_motion as tm
    from gsr_pipeline import nbjw_fast_decode as dec
    from gsr_pipeline.calibrate import KP_THRESHOLD, LINE_THRESHOLD, NBJWKeypointDetector
    from gsr_pipeline.calibration_live import LiveCalibrator
    from gsr_pipeline.camera_motion import CameraMotionEstimator
    import gshota_live as gl
    os.chdir(ROOT)
    cfg = yaml.safe_load((ROOT / "gsr_pipeline/configs/default.yaml").read_text())
    c = cfg["calibration"]
    dev = torch.device("cuda:0")
    student = YOLO(str(a.student))
    crop = tcm.CropModel(pretrained=False).to(dev).eval()
    ck = torch.load(a.crop, map_location=dev)
    crop.load_state_dict(ck["model"])
    Hs, Ws = ck.get("size", (tcm.H, tcm.W))
    kd = NBJWKeypointDetector(checkpoint_kp=c["checkpoint_kp"], checkpoint_l=c["checkpoint_l"], device="cuda:0",
                              backend="torch", fast_decode=True)
    kp = NBJWKeypointDetector(
        checkpoint_kp=c.get("checkpoint_kp"), checkpoint_l=c.get("checkpoint_l"), device="cuda:0",
        backend=c.get("backend", "torch"), onnx_kp=c.get("onnx_kp"), onnx_l=c.get("onnx_l"), fp16=c.get("fp16", False),
        fast_decode=c.get("fast_decode", True), auto_build_engine=c.get("auto_build_engine", True))

    def patch(hm, ch, x_, y_):
        q = np.pad(hm[0, ch].float().cpu().numpy(), 3)
        i, j = int(y_ // 2) + 3, int(x_ // 2) + 3
        return q[i - 3:i + 4, j - 3:j + 4].copy()

    for s in clips(a):
        dst = a.out / "infer" / f"{s}.pkl"
        if dst.exists():
            continue
        t0 = time.time()
        files = sorted((base(a) / a.split / s / "img1").glob("*.jpg"))
        files = files[:a.max_frames] if a.max_frames else files
        calib = LiveCalibrator(
            kp, image_width=1920, image_height=1080, use_prev_homography=c.get("use_prev_homography", True),
            compute_cam_params=False, calib_every_k=c.get("calib_every_k", 1), mode="inline",
            max_h_age_frames=c.get("max_h_age_frames", 50), min_inlier_ratio=c.get("min_inlier_ratio", 0.5),
            max_zoom_change=c.get("max_zoom_change", 0.15),
            min_trigger_interval_frames=c.get("min_trigger_interval_frames", 3), motion=c.get("motion"))
        mo, tracker = CameraMotionEstimator(**c["motion"]), None
        from gsr_pipeline.track import ByteTracker
        tracker = ByteTracker(**cfg["tracker"])          # only its boxes mask the calibrator, as gshota_live.py
        cache, frames, rows = {}, [], []
        arr = defaultdict(list)

        def frame_at(p):
            if not 0 <= p < len(files):
                return None
            if p not in cache:
                cache[p] = cv2.imread(str(files[p]))
            return cache[p]

        for pos, f in enumerate(files):
            im, fno = frame_at(pos), int(f.stem)
            stacked = tm.stack(im, [frame_at(pos + o) for o in tm.OFFS])
            det = gl.student_athletes(student, stacked, 0.1, 1920, "cuda:0")
            ltrb = np.asarray(det["bbox_ltrb"].tolist(), np.float32).reshape(-1, 4)
            conf = det["conf"].to_numpy(np.float32)
            ath = det[det["conf"] >= a.student_conf].reset_index(drop=True)
            tr = tracker.update(ath, im.shape[:2])
            boxes = np.asarray(tr["bbox_ltrb"].tolist(), np.float64).reshape(-1, 4) if len(tr) else None
            H = calib.update(pos, im, boxes).H
            frames.append({"pos": pos, "image_id": f"{DIGIT[a.split]}{s.split('-')[1]}{fno:06d}", "fno": fno, "ltrb": ltrb,
                           "conf": conf, "ball": None, "H": None if H is None else np.asarray(H, np.float64)})
            # crop model
            ok, xs, n = np.zeros(len(conf), bool), [], len(conf)
            for i, (l, t, r, b) in enumerate(ltrb):
                w, h = r - l, b - t
                x0, y0 = int(max(0, l - 0.05 * w)), int(max(0, t - 0.05 * h))
                x1, y1 = int(min(im.shape[1], r + 0.05 * w)), int(min(im.shape[0], b + 0.05 * h))
                if x1 - x0 >= 4 and y1 - y0 >= 8:
                    cc = cv2.resize(im[y0:y1, x0:x1, ::-1].astype(np.float32) / 255.0, (Ws, Hs), interpolation=cv2.INTER_LINEAR)
                    xs.append(((cc - tcm.MEAN) / tcm.STD).transpose(2, 0, 1).astype(np.float32))
                    ok[i] = True
            E = {"role": np.zeros((n, 4), np.float32), "d1": np.zeros((n, 11), np.float32),
                 "d2": np.zeros((n, 11), np.float32), "emb": np.zeros((n, 128), np.float16)}
            if xs:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    o = crop(torch.from_numpy(np.stack(xs)).to(dev))
                for k in ("role", "d1", "d2"):
                    E[k][ok] = o[k].float().softmax(1).cpu().numpy()
                E["emb"][ok] = o["emb"].float().cpu().numpy()
            arr["ok"].append(ok)
            for k, v in E.items():
                arr[k].append(v)
            # NBJW dump
            m = mo.update(im, ltrb[conf >= .4])
            row = {"fno": fno, "M": m.M, "inl": m.inlier_ratio, "cut": m.scene_cut, "H5": frames[-1]["H"]}
            if pos % 5 == 0:
                with torch.inference_mode():
                    hk, hl = kd.forward(kd.preprocess(im))
                    kr = dec.coords_to_dict(dec.peaks_kp(hk[:, :-1]), threshold=KP_THRESHOLD)
                    lr = dec.coords_to_dict(dec.peaks_lines(hl[:, :-1]), threshold=LINE_THRESHOLD)
                    row["kraw"], row["lraw"] = pickle.loads(pickle.dumps((kr, lr)))
                    row["kp_patch"] = {i: patch(hk, i - 1, v["x"], v["y"]) for i, v in row["kraw"][0].items()}
                    row["l_patch"] = {i: (patch(hl, i - 1, v["x_1"], v["y_1"]), patch(hl, i - 1, v["x_2"], v["y_2"]))
                                      for i, v in row["lraw"][0].items()}
                    full = dec.complete_keypoints(kr, lr, w=960, h=540, normalize=True)
                row["kps"] = {i: dict(v) for i, v in (full[0] if full else {}).items()}
            rows.append(row)
            for k in [k for k in cache if k < pos - 2]:
                del cache[k]
        calib.close()
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps({"frames": frames, "E": {k: np.concatenate(v) for k, v in arr.items()}, "nbjw": rows,
                                      "student": str(a.student), "crop": str(a.crop)}))
        tmp.replace(dst)
        print(f"{s}: {len(files)} frames, {sum(len(f['conf']) for f in frames)} boxes, {time.time() - t0:.0f} s", flush=True)


# --------------------------------------------------------------------------------------------------------- write [CPU]
def write_one(j):
    s, split, out, conf = j
    import calib_replay as cr
    import e2e_crop_model as e2e
    import make_codabench as mc
    import tracker_replay as tr
    import oc_replay as ocr
    d = pickle.loads((out / "infer" / f"{s}.pkl").read_bytes())
    tr.HI = ocr.HI = conf
    rows = d["nbjw"]
    Ms = [r["M"] if r["inl"] >= .5 else None for r in rows]
    anchors = cr.build(rows, {mc.CFG: cr.CFGS[mc.CFG]})[0][mc.CFG]
    H = dict(zip([r["fno"] for r in rows], cr.smooth(anchors, Ms, *mc.SMOOTH)))
    # tracked in pitch metres on the smoothed calibration, 3-frame memory (DOWNSTREAM_CROP_MODEL.md step 6.3)
    ids = ocr.track(d["frames"], Ms=None, Hs=H, **ocr.TRACKERS[ocr.ADOPTED])
    recs, z = tr.build_records(d, d["E"], ids)
    e2e.crop_roles_teams(recs, z, "max_margin")
    votes = e2e.crop_jersey_votes(recs, z)
    e2e.apply_jersey(recs, votes, 0.5, 0.0)
    e2e.merge_tracks(recs, max_gap=750)
    p = defaultdict(list)
    for r in recs:
        if r["kind"] == "athlete":
            p[int(str(r["image_id"])[-6:])].append(dict(t=r["track_id"], r=r["role"], m=r["team"], j=r["jersey_number"],
                                                        p=(np.nan, np.nan), b=r["ltwh"]))
    q = cr.track_smooth(cr.project(p, H), mc.TRACK)
    js, dup, drop = mc.to_json(q, H, s, DIGIT[split])
    dst = out / f"SoccerNetGS-{split}" / "tracklab" / f"{s}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(js))
    return s, len(js["predictions"]), dup, drop


def write(a) -> None:
    cs = clips(a)
    missing = [s for s in cs if not (a.out / "infer" / f"{s}.pkl").exists()]
    if missing:
        raise SystemExit(f"not inferred yet: {missing}")
    with Pool(a.procs) as po:
        for s, n, dup, drop in po.imap(write_one, [(s, a.split, a.out, a.student_conf) for s in cs]):
            print(s, n, "records, duplicate ids", dup, ", no position", drop, flush=True)
    zp = a.out / f"SoccerNetGS-{a.split}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for s in cs:
            z.write(a.out / f"SoccerNetGS-{a.split}" / "tracklab" / f"{s}.json", f"tracklab/{s}.json")
    print(zp, f"{zp.stat().st_size / 1e6:.1f} MB, {len(cs)} clips")


def score(a) -> None:
    subprocess.run([sys.executable, str(a.trackeval / "scripts/run_soccernet_gs.py"), "--GT_FOLDER", str(ROOT / "data/gsr"),
                    "--TRACKERS_FOLDER", str(a.out.resolve()), "--TRACKER_SUB_FOLDER", "", "--SPLIT_TO_EVAL", a.split,
                    "--METRICS", "HOTA", "--PLOT_CURVES", "False", "--LOG_ON_ERROR", str((a.out / "error_log.txt").resolve()),
                    "--SEQ_INFO", *clips(a)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["infer", "write", "score"])
    ap.add_argument("--split", choices=list(DIGIT), default="test")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--student", type=Path)
    ap.add_argument("--crop", type=Path)
    ap.add_argument("--student_conf", type=float, default=0.40)
    ap.add_argument("--sequences", nargs="*")
    ap.add_argument("--data", type=Path, help="data root laid out like data/gsr (default data/gsr)")
    ap.add_argument("--max_frames", type=int, default=0, help="smoke test")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--trackeval", type=Path)
    a = ap.parse_args()
    {"infer": infer, "write": write, "score": score}[a.step](a)


if __name__ == "__main__":
    main()
