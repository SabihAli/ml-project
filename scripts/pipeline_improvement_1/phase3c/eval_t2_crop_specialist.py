"""
eval_t2_crop_specialist.py -- Phase 3c (docs/plans/PIPELINE_IMPROVEMENT_PLAN_1.md): the ball teacher's YOLO (T2,
runs/teacher/t2m_s1920_ft, 5 channels: BGR of t + grey of t-1 and t+1) used as the crop specialist in place of c5c.
The user allows a fixed 2-frame live delay (2026-11-21), so t+1 is available live.

A 640 crop of the full 1920x1080 frame has the pixel scale T2 was trained at, so T2 runs on the crop at imgsz 640
unchanged. Everything else is eval_ball_temporal.py's gate 3, unchanged: the runtime chain (`fused`, max_miss 15),
the live detector's cache, the window centred on the last sighting, threshold = the lowest `select` threshold at
which >= 90% of the specialist's outputs are on the labelled ball, frozen for `test` (and test without SNGS-050).

    python scripts/pipeline_improvement_1/phase3c/eval_t2_crop_specialist.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (ROOT / "scripts" / "ball_eval", ROOT / "scripts" / "ball_temporal", HERE.parent / "phase3b"):
    sys.path.insert(0, str(p))
import eval_ball_temporal as ebt  # noqa: E402
import train_teacher_yolo_motion as tm  # noqa: E402   (OFFS -1, +1: T2's layout)

CROP = ebt.CROP
OUT = ROOT / "data" / "outputs" / "pipeline_improvement_1" / "phase3c" / "eval" / "t2_crop_specialist"


class T2Spec:
    """Same interface as eval_ball_temporal.Specialist; frames = [t-1, t, t+1]."""

    def __init__(self, weights: Path, imgsz: int, device: str):
        from ultralytics import YOLO
        self.model, self.imgsz, self.device = YOLO(str(weights)), imgsz, device
        self.memo: dict = {}
        self.calls, self.ms = 0, 0.0

    def __call__(self, key, frames, x0, y0):
        if key in self.memo:
            return self.memo[key]
        prev, cur, nxt = (f[y0:y0 + CROP, x0:x0 + CROP] for f in frames)
        im = tm.stack(np.ascontiguousarray(cur), [np.ascontiguousarray(prev), np.ascontiguousarray(nxt)])
        t0 = time.perf_counter()
        r = self.model.predict(im, imgsz=self.imgsz, conf=0.01, max_det=5, half=True, device=self.device,
                               verbose=False)[0]
        self.ms += (time.perf_counter() - t0) * 1000
        self.calls += 1
        b = r.boxes
        if len(b):
            j = int(b.conf.argmax())
            x, y = b.xywh[j, :2].tolist()
            res = (x + x0, y + y0, float(b.conf[j]))
        else:
            res = (x0 + CROP / 2, y0 + CROP / 2, 0.0)
        self.memo[key] = res
        return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=ROOT / "runs" / "teacher" / "t2m_s1920_ft" / "weights" / "best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--src", default=str(ROOT / "data" / "gsr"))
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "outputs" / "pipeline_improvement_1" / "phase3c" / "main_cache")
    ap.add_argument("--main_conf", type=float, default=0.15)
    ap.add_argument("--max_miss", type=int, default=15)
    ap.add_argument("--chain", default="fused")
    ap.add_argument("--spec_precision", type=float, default=0.90)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    # t-1, t, t+1 (a missing neighbour repeats t), instead of the c5c window t-2, t-1, t
    ebt.SeqData.window_frames = lambda self, t: [self.frame(f if f in self.files else t) for f in (t - 1, t, t + 1)]
    spec = T2Spec(a.weights, a.imgsz, a.device)
    thrs = np.round(np.arange(0.05, 0.96, 0.05), 2)
    base_sel, sel = ebt.run_system("select", spec, a, thrs)
    ok = [t for t in thrs if sel[float(t)]["spec_precision"] >= a.spec_precision]
    thr = float(min(ok)) if ok else float(max(thrs, key=lambda t: sel[float(t)]["spec_precision"]))
    base_t, tst = ebt.run_system("test", spec, a, [thr])
    t = tst[thr]
    pct = ebt.pct
    L = [f"# T2 as the crop specialist (t-1, t, t+1; imgsz {a.imgsz})", "",
         f"Weights `{a.weights}`. Cache `{a.cache}`. Chain {a.chain}, max_miss {a.max_miss}. Threshold {thr:.2f}: "
         f"the lowest `select` threshold with >= {a.spec_precision:.0%} of specialist outputs on the labelled ball.", "",
         "| test | recall | precision | outputs on unlabelled frames | longest miss mean / max |", "|---|---|---|---|---|",
         f"| main detector | {pct(base_t['recall'])} | {pct(base_t['precision'])} | {base_t['outputs_unlabelled']} | "
         f"{base_t['longest_miss_mean_s']:.1f} s / {base_t['longest_miss_max_s']:.1f} s |",
         f"| main + T2 crop specialist | {pct(t['recall'])} | {pct(t['precision'])} | {t['outputs_unlabelled']} | "
         f"{t['longest_miss_mean_s']:.1f} s / {t['longest_miss_max_s']:.1f} s |", "",
         f"Specialist outputs on labelled frames {t['spec_outputs']}, {t['spec_precision']:.2%} on the ball. "
         f"{spec.calls} calls, {spec.ms / max(spec.calls, 1):.1f} ms per call (PyTorch, Ultralytics predict, batch 1).", "",
         "`select` sweep:", "", "| threshold | recall | precision | specialist outputs on the ball |", "|---|---|---|---|"]
    L += [f"| {k:.2f} | {pct(v['recall'])} | {pct(v['precision'])} | {pct(v['spec_precision'])} |" for k, v in sel.items()]
    print("\n".join(L))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (a.out / "results.json").write_text(json.dumps({"thr": thr, "select": sel, "test": t, "test_main": base_t}, indent=1,
                                                   default=float))


if __name__ == "__main__":
    main()
