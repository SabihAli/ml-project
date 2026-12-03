"""
infer_match.py -- [GPU] the batch pipeline's networks on one half of a full match video: raw outputs, no tracking yet.

Per frame: 1920 student boxes (conf >= 0.1) with crop-model outputs, T2 ball candidates (top 5), camera motion and cuts; NBJW
keypoints + lines every 5th frame and on the first frame after a cut; the scoreboard strip every 5th frame. Same models and
thresholds as the 75 GS-HOTA batch pipeline (repo scorer). Chunks of --chunk frames, resumable.

    python scripts/mock_data/infer_match.py --video <1_HQ.mkv> --half 1 --start_s 444 --out data/outputs/mock_match_infer
"""

from __future__ import annotations

import os

os.environ.setdefault("TEACHER_OFFS", "-1,1")

import argparse  # noqa: E402
import pickle  # noqa: E402
import queue  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
for _d in ("", "scripts/downstream/crop_model", "scripts/pipeline_improvement_1/phase3b"):
    sys.path.insert(0, str(ROOT / _d))
FPS, W, HH = 25, 1920, 1080
BOARD = (slice(60, 112), slice(1160, 1832))


def reader(video, first, n, q, batch, tm):
    """Puts lists of (frame index, bgr, stacked 5-channel) on q. Frame first-1 and first+n are read for the stacking."""
    lead = 1 if first > 0 else 0
    cmd = ["ffmpeg", "-v", "error", "-threads", "4", "-ss", f"{max(0.0, (first - lead - 0.5) / FPS):.3f}", "-i", str(video),
           "-map", "0:v:0", "-fps_mode", "passthrough", "-frames:v", str(n + lead + 1), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * HH * 3 * 4)

    def get():
        b = p.stdout.read(W * HH * 3)
        return np.frombuffer(b, np.uint8).reshape(HH, W, 3) if len(b) == W * HH * 3 else None
    try:
        prev = get() if lead else None
        q.put(("prev", prev))
        cur, out = get(), []
        for i in range(n):
            if cur is None:
                break
            nxt = get()
            out.append((first + i, cur, tm.stack(cur, [prev, nxt])))
            prev, cur = cur, nxt
            if len(out) == batch:
                q.put(("b", out))
                out = []
        if out:
            q.put(("b", out))
    except Exception as e:                                           # noqa: BLE001  surfaced in the main thread
        q.put(("err", e))
    finally:
        q.put(("end", None))
        p.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--half", type=int, required=True)
    ap.add_argument("--start_s", type=float, required=True, help="kick-off, seconds into the video")
    ap.add_argument("--n_frames", type=int, default=0, help="0 = to the end of the file")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--student", type=Path, default=ROOT / "runs/student/d3_s1920_c5_fwd_t03/weights/best.pt")
    ap.add_argument("--t2", type=Path, default=ROOT / "runs/teacher/t2m_s1920_ft/weights/best.pt")
    ap.add_argument("--crop", type=Path, default=ROOT / "runs/crop_model/c1_osnet_256/weights/best.pt")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=3000)
    a = ap.parse_args()
    import logging
    import torch
    import yaml
    from ultralytics import YOLO
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    import train_crop_model as tcm
    import train_teacher_yolo_motion as tm
    from gsr_pipeline import nbjw_fast_decode as dec
    from gsr_pipeline.calibrate import KP_THRESHOLD, LINE_THRESHOLD, NBJWKeypointDetector
    from gsr_pipeline.camera_motion import CameraMotionEstimator
    os.chdir(ROOT)
    cv2.setNumThreads(4)
    c = yaml.safe_load((ROOT / "gsr_pipeline/configs/default.yaml").read_text())["calibration"]
    dev = torch.device("cuda:0")
    student, t2 = YOLO(str(a.student)), YOLO(str(a.t2))
    crop = tcm.CropModel(pretrained=False).to(dev).eval()
    ck = torch.load(a.crop, map_location=dev)
    crop.load_state_dict(ck["model"])
    Hs, Ws = ck.get("size", (tcm.H, tcm.W))
    mean, std = (torch.tensor(v, dtype=torch.float32, device=dev)[:, None, None] for v in (tcm.MEAN, tcm.STD))
    kd = NBJWKeypointDetector(checkpoint_kp=c["checkpoint_kp"], checkpoint_l=c["checkpoint_l"], device="cuda:0",
                              backend="torch", fast_decode=True)

    def patch(hm, ch, x_, y_):
        q = np.pad(hm[0, ch], 3)
        i, j = int(y_ // 2) + 3, int(x_ // 2) + 3
        return q[i - 3:i + 4, j - 3:j + 4].copy()

    def nbjw(im):
        with torch.inference_mode():
            hk, hl = kd.forward(kd.preprocess(im))
            kr = dec.coords_to_dict(dec.peaks_kp(hk[:, :-1]), threshold=KP_THRESHOLD)
            lr = dec.coords_to_dict(dec.peaks_lines(hl[:, :-1]), threshold=LINE_THRESHOLD)
            kr, lr = pickle.loads(pickle.dumps((kr, lr)))
            hk, hl = hk.float().cpu().numpy(), hl.float().cpu().numpy()
        r = {"kraw": kr, "lraw": lr, "kp_patch": {i: patch(hk, i - 1, v["x"], v["y"]) for i, v in kr[0].items()},
             "l_patch": {i: (patch(hl, i - 1, v["x_1"], v["y_1"]), patch(hl, i - 1, v["x_2"], v["y_2"]))
                         for i, v in lr[0].items()}}
        full = dec.complete_keypoints(pickle.loads(pickle.dumps(kr)), pickle.loads(pickle.dumps(lr)), w=960, h=540, normalize=True)
        r["kps"] = {i: dict(v) for i, v in (full[0] if full else {}).items()}
        return r

    total = int(float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                               str(a.video)])) * FPS)
    f0 = int(round(a.start_s * FPS))
    n_all = min(a.n_frames or 10 ** 9, total - f0 - 2)
    out = a.out / f"half{a.half}"
    out.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(range(0, n_all, a.chunk)):
        dst = out / f"{k:03d}.pkl"
        if dst.exists():
            continue
        n, t0, rows = min(a.chunk, n_all - s), time.time(), []
        q = queue.Queue(maxsize=4)
        threading.Thread(target=reader, args=(a.video, f0 + s, n, q, a.batch, tm), daemon=True).start()
        mo, after_cut = CameraMotionEstimator(**c["motion"]), False
        while True:
            kind, x = q.get()
            if kind == "end":
                break
            if kind == "err":
                raise x
            if kind == "prev":
                if x is not None:
                    mo.update(x)
                continue
            st = [v[2] for v in x]
            kw = dict(imgsz=1920, iou=0.6, half=True, device="cuda:0", verbose=False)
            rs = student.predict(st, conf=0.01, max_det=300, **kw)
            rb = t2.predict(st, conf=0.001, max_det=5, **kw)
            cr, where, recs = [], [], []
            for (fi, im, _), r, b in zip(x, rs, rb):
                cls, cf, xy = r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()
                keep = (cls == 0) & (cf >= 0.1)
                ltrb, conf = xy[keep].astype(np.float32), cf[keep].astype(np.float32)
                bx, bc = b.boxes.xywh.cpu().numpy(), b.boxes.conf.cpu().numpy()
                m = mo.update(im, ltrb[conf >= .4])
                row = {"pos": fi - f0, "fno": fi, "ltrb": ltrb, "conf": conf, "M": m.M, "inl": m.inlier_ratio, "cut": m.scene_cut,
                       "ball": [(float(bx[j, 0]), float(bx[j, 1]), float(bc[j])) for j in np.argsort(-bc)]}
                if row["pos"] % 5 == 0 or m.scene_cut or after_cut:
                    row.update(nbjw(im))
                after_cut = m.scene_cut
                if row["pos"] % 5 == 0:
                    row["board"] = cv2.resize(cv2.cvtColor(im[BOARD], cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5,
                                              interpolation=cv2.INTER_AREA)
                nb = len(conf)
                row.update(ok=np.zeros(nb, bool), role=np.zeros((nb, 4), np.float32), d1=np.zeros((nb, 11), np.float32),
                           d2=np.zeros((nb, 11), np.float32), emb=np.zeros((nb, 128), np.float16))
                for i, (l, t, rr, bb) in enumerate(ltrb):
                    w, h = rr - l, bb - t
                    x0, y0 = int(max(0, l - 0.05 * w)), int(max(0, t - 0.05 * h))
                    x1, y1 = int(min(W, rr + 0.05 * w)), int(min(HH, bb + 0.05 * h))
                    if x1 - x0 >= 4 and y1 - y0 >= 8:
                        cc = cv2.resize(im[y0:y1, x0:x1, ::-1].astype(np.float32) / 255.0, (Ws, Hs), interpolation=cv2.INTER_LINEAR)
                        cr.append(cc.transpose(2, 0, 1))
                        where.append((row, i))
                recs.append(row)
            for j in range(0, len(cr), 256):
                z = torch.from_numpy(np.stack(cr[j:j + 256])).to(dev)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    o = crop((z - mean) / std)
                ar = {v: o[v].float().softmax(1).cpu().numpy() for v in ("role", "d1", "d2")}
                em = o["emb"].float().cpu().numpy()
                for u, (row, i) in enumerate(where[j:j + 256]):
                    row["ok"][i] = True
                    for v in ar:
                        row[v][i] = ar[v][u]
                    row["emb"][i] = em[u]
            rows += recs
        if len(rows) < n - 5:
            raise SystemExit(f"chunk {k}: {len(rows)} of {n} frames decoded")
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(rows, protocol=4))
        tmp.replace(dst)
        dt = time.time() - t0
        print(f"half {a.half} chunk {k + 1}/{-(-n_all // a.chunk)}: {len(rows)} frames, {dt:.0f} s ({dt / len(rows) * 1e3:.0f} ms/frame), "
              f"{sum(len(r['conf']) for r in rows)} boxes, {sum(r['cut'] for r in rows)} cuts", flush=True)


if __name__ == "__main__":
    main()
