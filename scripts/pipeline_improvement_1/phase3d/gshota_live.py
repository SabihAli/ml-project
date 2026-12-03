"""
gshota_live.py -- Phase 3d (docs/plans/PIPELINE_IMPROVEMENT_PLAN_1.md): end-to-end GS-HOTA on the held-out `test`
sequences (15 GSR `valid` sequences, gsr_io.TEST_SEQS) for three live configurations, scored the same way:

  A today      live detector (runs/yolo26s_athlete_ball ONNX, config thresholds) athletes;
               ball = BallFuser (detector + plausibility gate + c5c), as process_stream does.
  B t2ball     live detector athletes; ball = T2 (runs/teacher/t2m_s1920_ft, 1920, t-1/t+1) through the live
               trajectory decode (25 past + 2 ahead, Phase 3b.2 knobs, threshold 0.002 frozen on select).
  C student    1920 student (runs/student/d3_s1920_c5_fwd_t03, athlete conf 0.40 frozen on select) athletes;
               ball as B.

The T2 ball comes from Phase 3b's cached T2 candidates (same weights, top 5 per frame at 1920), decoded with
phase3d/live_decode_ceiling.py's live windows: the outputs a live T2 would give, without re-running it.

Per variant and sequence: own ByteTrack, own LiveCalibrator (K = calibration.calib_every_k, inline so the result is
reproducible), then notebooks/path_b_eval.py's protocol unchanged: roles/teams fitted on the first 250 frames and
voted per tracklet, predictions.json, evaluate.py's GS-HOTA. Jersey OCR off (jersey ignored in IdSim), as in
every earlier Path B GS-HOTA. Roles are therefore the batch vote, not process_stream's running vote.

    python scripts/pipeline_improvement_1/phase3d/gshota_live.py
"""

from __future__ import annotations

import os

os.environ.setdefault("TEACHER_OFFS", "-1,1")      # the student's channel layout (before tm is imported)

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "phase3b"))
import decode_trajectory as dt  # noqa: E402
import live_decode_ceiling as ldc  # noqa: E402
import train_teacher_yolo_motion as tm  # noqa: E402
import trajectory_pass as tp  # noqa: E402

_spec = importlib.util.spec_from_file_location("path_b_eval", ROOT / "notebooks" / "path_b_eval.py")
pbe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pbe)

TEST = [f"SNGS-{n:03d}" for n in (21, 22, 23, 26, 30, 33, 36, 40, 44, 47, 50, 54, 80, 86, 90)]
LEAK = "SNGS-050"
OUT = ROOT / "data" / "outputs" / "pipeline_improvement_1" / "phase3d" / "gshota_live"
VARIANTS = ("A_today", "B_t2ball", "C_student_t2ball")
BALL_BOX = 14.0
SAVE_RECORDS = False
SAVE_DETS = False


def t2_live_balls(cands: str, W: int, L: int, thr: float, procs: int, split: str = "test") -> dict:
    """{seq: {frame: (x, y, score) | None}}: the live decode of T2's cached candidates."""
    c, _ = tp.load(ldc.CANDS / cands / f"{split}.json")
    arrs = {s: dt.arrays(fr, cs) for s, (fr, cs) in c.items()}
    with Pool(procs) as pool:
        wins = ldc.decode_live(arrs, W, L, pool)
    return ldc.live_preds(wins, thr)


def student_athletes(model, stacked, conf: float, imgsz: int, device: str) -> pd.DataFrame:
    r = model.predict([stacked], imgsz=imgsz, conf=0.01, iou=0.6, max_det=300, half=True, device=device,
                      verbose=False)[0]
    b = r.boxes
    cls, cf, xyxy = b.cls.cpu().numpy(), b.conf.cpu().numpy(), b.xyxy.cpu().numpy()
    keep = (cls == 0) & (cf >= conf)
    ltrb = [tuple(float(v) for v in x) for x in xyxy[keep]]
    return pd.DataFrame({"bbox_ltwh": [(l, t, r_ - l, b_ - t) for l, t, r_, b_ in ltrb], "bbox_ltrb": ltrb,
                         "bbox_conf": cf[keep].astype(float), "class_id": 0, "conf": cf[keep].astype(float),
                         "cls_id": 0})


def ball_row(x: float, y: float, conf: float) -> dict:
    h = BALL_BOX / 2
    return {"bbox_ltwh": (x - h, y - h, BALL_BOX, BALL_BOX), "bbox_ltrb": (x - h, y - h, x + h, y + h),
            "bbox_conf": conf, "class_id": 1, "conf": conf, "cls_id": 1}


class Variant:
    """One configuration's per-sequence state: tracker, calibrator, records."""

    def __init__(self, cfg, kp_detector):
        from gsr_pipeline.calibration_live import LiveCalibrator
        from gsr_pipeline.track import ByteTracker
        c = cfg["calibration"]
        self.tracker = ByteTracker(**cfg["tracker"])
        self.calib = LiveCalibrator(
            kp_detector, image_width=c.get("image_width", 1920), image_height=c.get("image_height", 1080),
            use_prev_homography=c.get("use_prev_homography", True), compute_cam_params=False,
            calib_every_k=c.get("calib_every_k", 1), mode="inline", max_h_age_frames=c.get("max_h_age_frames", 50),
            min_inlier_ratio=c.get("min_inlier_ratio", 0.5), max_zoom_change=c.get("max_zoom_change", 0.15),
            min_trigger_interval_frames=c.get("min_trigger_interval_frames", 3), motion=c.get("motion"))
        self.records, self.metadata, self.next_single = [], {}, pbe.SINGLETON_ID_START
        self.balls = 0
        self.H = {}

    def step(self, pos, iid, frame, athletes: pd.DataFrame, ball: dict | None):
        from gsr_pipeline.athlete_roles import torso_descriptor
        from gsr_pipeline.calibrate import project_detections
        tracked = self.tracker.update(athletes.reset_index(drop=True), frame.shape[:2])
        rows = [tracked] if len(tracked) else []
        if ball is not None:
            rows.append(pd.DataFrame([{**ball, "track_id": pbe.BALL_TRACK_ID}]))
            self.balls += 1
        combined = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["bbox_ltwh", "bbox_ltrb"])
        boxes = np.asarray(combined["bbox_ltrb"].tolist(), np.float64).reshape(-1, 4) if len(combined) else None
        cres = self.calib.update(pos, frame, boxes)
        self.H[pos] = None if cres.H is None else np.asarray(cres.H, np.float64)
        combined = project_detections(combined, cres.H)
        for _, row in combined.iterrows():
            is_ball = int(row["class_id"]) == 1
            if is_ball:
                tid, desc = pbe.BALL_TRACK_ID, None
            else:
                tid = row["track_id"]
                if pd.isna(tid):
                    tid, self.next_single = self.next_single, self.next_single + 1
                tid, desc = int(tid), torso_descriptor(frame, row["bbox_ltrb"])
            pitch = row["bbox_pitch"]
            self.records.append({"image_id": iid, "pos": pos, "kind": "ball" if is_ball else "athlete",
                                 "track_id": tid, "ltwh": tuple(float(v) for v in row["bbox_ltwh"]),
                                 "pitch": pitch if isinstance(pitch, dict) else None, "desc": desc,
                                 "jn": None, "jn_conf": 0.0})
        self.metadata[iid] = {"parameters": None, "keypoints": {}, "lines": {}}

    def finish(self, cfg, seq_dir: Path, out: Path) -> dict:
        self.calib.close()
        if SAVE_RECORDS:                      # descriptors, positions, tracks: roles can be re-scored offline
            import pickle
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "records.pkl", "wb") as fh:
                pickle.dump({"records": self.records, "metadata": self.metadata}, fh)
        info = pbe.assign_roles_and_teams(self.records, cfg, 250)
        out.mkdir(parents=True, exist_ok=True)
        pbe.write_predictions(self.records, self.metadata, out / "predictions.json")
        info["hota"] = pbe.score_gshota(seq_dir, out / "predictions.json", use_jersey=False)
        info["ball_frames"] = self.balls
        return info


def run_sequence(seq_dir: Path, models, cfg, t2balls: dict, a) -> dict:
    from gsr_pipeline.evaluate_detection import load_gt_boxes
    images, _ = load_gt_boxes(seq_dir / "Labels-GameState.json")
    if a.max_frames:
        images = images[:a.max_frames]
    img_dir = seq_dir / "img1"
    variants = {v: Variant(cfg, models["kp"]) for v in a.variants}
    fuser = models["new_fuser"]()
    cache = {}

    def frame_at(p):
        if not 0 <= p < len(images):
            return None
        if p not in cache:
            cache[p] = cv2.imread(str(img_dir / images[p][1]))
        return cache[p]

    t0, dets = time.time(), []
    for pos, (image_id, file_name) in enumerate(images):
        frame = frame_at(pos)
        iid, fno = pbe._image_id(image_id, file_name), int(Path(file_name).stem)
        det = models["detector"].detect(frame)
        live_ath = det[det["class_id"] == 0]
        ball_a = fuser.update(pos, frame, det[det["class_id"] == 1])
        p = t2balls.get(fno)
        ball_t2 = ball_row(*p) if p is not None else None
        stacked = tm.stack(frame, [frame_at(pos + o) for o in tm.OFFS])
        stu_all = student_athletes(models["student"], stacked, min(0.1, a.student_conf), a.student_imgsz, a.device)
        stu_ath = stu_all[stu_all["conf"] >= a.student_conf]
        if SAVE_DETS:
            dets.append({"pos": pos, "image_id": iid, "fno": fno,
                         "ltrb": np.asarray(stu_all["bbox_ltrb"].tolist(), np.float32).reshape(-1, 4),
                         "conf": stu_all["conf"].to_numpy(np.float32), "ball": ball_t2})
        for v, ath, bl in (("A_today", live_ath, ball_a), ("B_t2ball", live_ath, ball_t2),
                           ("C_student_t2ball", stu_ath, ball_t2)):
            if v in variants:
                variants[v].step(pos, iid, frame, ath, bl)
        for k in [k for k in cache if k < pos - 2]:
            del cache[k]
        if (pos + 1) % 250 == 0:
            print(f"    {seq_dir.name} {pos + 1}/{len(images)} ({time.time() - t0:.0f} s)", flush=True)
    if SAVE_DETS and "C_student_t2ball" in variants:
        import pickle
        Hs = variants["C_student_t2ball"].H
        for d in dets:
            d["H"] = Hs.get(d["pos"])
        o = a.out / "dets" / seq_dir.name
        o.mkdir(parents=True, exist_ok=True)
        (o / "dets.pkl").write_bytes(pickle.dumps({"frames": dets, "metadata": variants["C_student_t2ball"].metadata}))
    res = {v: s.finish(cfg, seq_dir, a.out / v / seq_dir.name) for v, s in variants.items()}
    if "A_today" in res:
        res["A_today"]["ball_stats"] = dict(fuser.stats)
    res["frames"] = len(images)
    return res


def load_models(cfg, a):
    import torch
    from ultralytics import YOLO
    from gsr_pipeline.ball_gate import GateParams
    from gsr_pipeline.ball_specialist import BallFuser, BallSpecialist
    from gsr_pipeline.calibrate import NBJWKeypointDetector
    from gsr_pipeline.detect_athlete import AthleteBallDetector
    d, s, c = cfg["detector"], cfg["ball_specialist"], cfg["calibration"]
    det = AthleteBallDetector(**{**d, "device": a.device})
    spec = BallSpecialist(onnx_path=s["onnx_path"], device=a.device, backend=s.get("backend"),
                          auto_build_engine=s.get("auto_build_engine", True))
    g = s.get("gate") or {}

    def new_fuser():
        return BallFuser(spec, threshold=s.get("threshold"), max_miss_frames=s.get("max_miss_frames", 15),
                         gate=GateParams(**g) if g else None)

    kp = NBJWKeypointDetector(
        checkpoint_kp=c.get("checkpoint_kp"), checkpoint_l=c.get("checkpoint_l"), device=a.device,
        backend=c.get("backend", "torch"), onnx_kp=c.get("onnx_kp"), onnx_l=c.get("onnx_l"),
        fp16=c.get("fp16", False), fast_decode=c.get("fast_decode", True),
        auto_build_engine=c.get("auto_build_engine", True))
    print(f"detector {det.backend}, specialist {spec.backend.value}, NBJW {kp.backend_name}, cuda "
          f"{torch.cuda.is_available()}", flush=True)
    return {"detector": det, "new_fuser": new_fuser, "kp": kp, "student": YOLO(str(a.student))}


def summarise(results: dict, a) -> str:
    VARIANTS = tuple(a.variants)  # noqa: N806
    seqs = [s for s in results if "error" not in results[s]]
    L = ["# GS-HOTA, live configurations (Phase 3d)", "",
         f"{len(seqs)} sequences ({a.split}, GSR valid), {sum(results[s]['frames'] for s in seqs)} frames. "
         "Mean of per-sequence scores; evaluate.py unchanged; jersey ignored in IdSim (no OCR); roles fitted on the "
         f"first 250 frames, voted per tracklet; calibration K={a.calib_k} inline.", ""]
    for scope, ss in (("test", seqs), (f"test w/o {LEAK}", [s for s in seqs if s != LEAK])):
        L += [f"## {scope}", "", "| variant | persons DetA | AssA | GS-HOTA | with ball DetA | AssA | GS-HOTA |",
              "|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            m = lambda var, k: np.mean([results[s][v]["hota"][var][k] for s in ss])  # noqa: E731
            L.append(f"| {v} | " + " | ".join(f"{m(var, k):.2%}" for var in ("persons", "with_ball")
                                                for k in ("det_a", "ass_a", "gs_hota")) + " |")
        L.append("")
    L += ["## per sequence, GS-HOTA with ball", "", "| seq | " + " | ".join(VARIANTS) + " |",
          "|---|" + "---|" * len(VARIANTS)]
    for s in seqs:
        L.append(f"| {s} | " + " | ".join(f"{results[s][v]['hota']['with_ball']['gs_hota']:.2%}"
                                          for v in VARIANTS) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_root", type=Path, default=ROOT / "data" / "gsr" / "valid")
    ap.add_argument("--config", type=Path, default=ROOT / "gsr_pipeline" / "configs" / "default.yaml")
    ap.add_argument("--student", type=Path, default=ROOT / "runs/student/d3_s1920_c5_fwd_t03/weights/best.pt")
    ap.add_argument("--student_conf", type=float, default=0.40)
    ap.add_argument("--student_imgsz", type=int, default=1920)
    ap.add_argument("--cands", default="t2m_s1920_ft")
    ap.add_argument("--W", type=int, default=25)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--thr", type=float, default=0.002)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sequences", nargs="*", default=TEST)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--split", default="test", choices=["test", "select"],
                    help="select: the 10 select sequences (T2 candidates from select.json)")
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--procs", type=int, default=15)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--save_records", action="store_true", help="also save records.pkl per sequence")
    ap.add_argument("--save_dets", action="store_true",
                    help="variant C: also save raw student detections (conf >= 0.1), T2 ball and H per frame "
                         "(dets/<seq>/dets.pkl), for tracker replays")
    a = ap.parse_args()
    global SAVE_RECORDS
    global SAVE_DETS
    SAVE_RECORDS, SAVE_DETS = a.save_records, a.save_dets
    os.chdir(ROOT)
    cfg = yaml.safe_load(a.config.read_text())
    a.calib_k = cfg["calibration"].get("calib_every_k", 1)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.split == "select":
        a.sequences = sorted(t for t in json.loads((ldc.CANDS / a.cands / "select.json").read_text())["seqs"])
    t2 = t2_live_balls(a.cands, a.W, a.L, a.thr, a.procs, a.split)
    print(f"T2 live decode: {time.time() - t0:.0f} s", flush=True)
    models = load_models(cfg, a)
    results = {}
    for k, s in enumerate(a.sequences, 1):
        rp = a.out / "per_seq" / f"{s}.json"
        if rp.exists() and not a.max_frames:
            results[s] = json.loads(rp.read_text())
            continue
        print(f"[{k}/{len(a.sequences)}] {s}", flush=True)
        results[s] = run_sequence(a.data_root / s, models, cfg, t2[s], a)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(pbe._json_safe(results[s]), indent=1, default=float))
        print("  " + "  ".join(f"{v} {results[s][v]['hota']['with_ball']['gs_hota']:.2%}" for v in a.variants),
              flush=True)
    md = summarise(results, a)
    print(md)
    (a.out / "report.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
