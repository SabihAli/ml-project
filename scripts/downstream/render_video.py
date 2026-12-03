"""
render_video.py -- annotated video of the best batch configuration (docs/architecture/BEST_PIPELINE.md reference row:
1920 student + T2 ball, ByteTrack match 0.9, c1 crop model, larger-margin sides + track merge; official test
GS-HOTA 70.30%) on several `test` sequences joined into one clip.

Per box: team colour (left / right / goalkeeper / referee / other), "#jersey" and track id; ball as a circle; a
minimap of pitch positions; a header with the sequence and its GS-HOTA.

    python scripts/downstream/render_video.py --sequences SNGS-021 SNGS-040 SNGS-054 SNGS-090
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TR = ROOT / "data" / "outputs" / "downstream" / "tracker"
TRACKER, COL = "byte_hi_b30_m0.9", "batch_merge"
BGR = {("player", "left"): (235, 140, 30), ("player", "right"): (40, 40, 230),
       ("goalkeeper", "left"): (255, 230, 120), ("goalkeeper", "right"): (160, 120, 255),
       "referee": (0, 215, 255), "other": (160, 160, 160), "ball": (255, 255, 255)}
MW, MH, S = 420, 272, 4.0          # minimap px, px per metre


def colour(d):
    r = d.get("role")
    if r in ("player", "goalkeeper"):
        return BGR.get((r, d.get("team")), (200, 200, 200))
    return BGR.get(r, (200, 200, 200))


def minimap(dets):
    m = np.full((MH, MW, 3), (40, 110, 40), np.uint8)
    cx, cy = MW // 2, MH // 2
    cv2.rectangle(m, (int(cx - 52.5 * S), int(cy - 34 * S)), (int(cx + 52.5 * S), int(cy + 34 * S)), (255, 255, 255), 1)
    cv2.line(m, (cx, int(cy - 34 * S)), (cx, int(cy + 34 * S)), (255, 255, 255), 1)
    cv2.circle(m, (cx, cy), int(9.15 * S), (255, 255, 255), 1)
    for x0 in (-1, 1):
        cv2.rectangle(m, (int(cx + x0 * 52.5 * S), int(cy - 20.16 * S)), (int(cx + x0 * 36 * S), int(cy + 20.16 * S)),
                      (255, 255, 255), 1)
    for d in dets:
        p = d.get("bbox_pitch")
        if not isinstance(p, dict):
            continue
        x, y = p.get("x_bottom_middle"), p.get("y_bottom_middle")
        if x is None or not np.isfinite([x, y]).all() or abs(x) > 60 or abs(y) > 40:
            continue
        pt = (int(cx + x * S), int(cy + y * S))
        if d.get("role") == "ball":
            cv2.circle(m, pt, 4, (255, 255, 255), -1)
            cv2.circle(m, pt, 4, (0, 0, 0), 1)
        else:
            cv2.circle(m, pt, 6, colour(d), -1)
            if d.get("jersey_number"):
                cv2.putText(m, str(d["jersey_number"]), (pt[0] - 6, pt[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (255, 255, 255), 1, cv2.LINE_AA)
    return m


def draw(img, dets, header):
    for d in dets:
        l, t, w, h = d["bbox_ltwh"]
        c = colour(d)
        if d.get("role") == "ball":
            cv2.circle(img, (int(l + w / 2), int(t + h / 2)), 12, (0, 0, 0), 4)
            cv2.circle(img, (int(l + w / 2), int(t + h / 2)), 12, (255, 255, 255), 2)
            continue
        cv2.rectangle(img, (int(l), int(t)), (int(l + w), int(t + h)), c, 2)
        lab = (f"#{d['jersey_number']} " if d.get("jersey_number") else "") + f"id{d['track_id']}"
        if d.get("role") in ("referee", "goalkeeper", "other"):
            lab = {"referee": "REF", "goalkeeper": "GK", "other": "?"}[d["role"]] + " " + lab
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (int(l), int(t) - th - 6), (int(l) + tw + 4, int(t)), c, -1)
        cv2.putText(img, lab, (int(l) + 2, int(t) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    m = minimap(dets)
    H, W = img.shape[:2]
    roi = img[H - MH - 20:H - 20, W - MW - 20:W - 20]
    img[H - MH - 20:H - 20, W - MW - 20:W - 20] = cv2.addWeighted(roi, 0.45, m, 0.55, 0)
    cv2.rectangle(img, (0, 0), (W, 44), (0, 0, 0), -1)
    cv2.putText(img, header, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    lx = W - 760
    cv2.putText(img, "best pipeline (batch, 70.3% on test)", (520, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    for k, (txt, c) in enumerate((("left", BGR[("player", "left")]), ("right", BGR[("player", "right")]),
                                  ("GK L", BGR[("goalkeeper", "left")]), ("GK R", BGR[("goalkeeper", "right")]),
                                  ("referee", BGR["referee"]))):
        cv2.rectangle(img, (lx + k * 150, 12), (lx + k * 150 + 20, 32), c, -1)
        cv2.putText(img, txt, (lx + k * 150 + 28, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "outputs" / "downstream" / "video" / "best_pipeline_test.mp4")
    a = ap.parse_args()
    res = json.loads((TR / "results.json").read_text())["test"]
    tname = [n for n in res if n.startswith(TRACKER)][0]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    raw = a.out.with_suffix(".raw.mp4")
    vw = None
    for seq in a.sequences:
        preds = json.loads((TR / "preds" / "test" / TRACKER / COL / seq / "predictions.json").read_text())["predictions"]
        by = {int(p["image_id"]): p["detections"] for p in preds}
        lab = json.loads((ROOT / "data" / "gsr" / "valid" / seq / "Labels-GameState.json").read_text())
        g = res[tname][seq][COL]["gs_hota"]
        header = f"{seq} (held out)   GS-HOTA {g:.1%}"
        for im in sorted(lab["images"], key=lambda i: i["file_name"]):
            img = cv2.imread(str(ROOT / "data" / "gsr" / "valid" / seq / "img1" / im["file_name"]))
            img = draw(img, by.get(int(im["image_id"]), []), header)
            if vw is None:
                vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), 25, (img.shape[1], img.shape[0]))
            vw.write(img)
        print(f"{seq}: {len(lab['images'])} frames, GS-HOTA {g:.2%}", flush=True)
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-crf", "22",
                    "-preset", "medium", "-pix_fmt", "yuv420p", str(a.out)], check=True)
    raw.unlink()
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
