"""
build.py -- [CPU] tasks for a hand-checked test set on a full match (docs: scripts/mock_data/testset/README.md).

Picks --clips 30 s clips of the compiled match at random (seeded, half and half, any clip with live play, so clips the
pipeline dropped are included), extracts one frame every --every frames from the match video, and pre-fills each frame
with the pipeline's prediction: boxes, role, club guess, raw jersey, and its homography (fitted exactly from the boxes'
raw pitch corners). Frames the pipeline left unlabelled have no pre-labels.

    python scripts/mock_data/testset/build.py --dataset data/mock_dataset --videos "<match dir>" --out data/mock_testset
"""
import argparse
import json
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np


def frame(video, vf, dst):
    b = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{vf / 25:.3f}", "-i", str(video), "-frames:v", "1", "-q:v", "2",
                        "-y", str(dst)], capture_output=True)
    return b.returncode == 0 and dst.exists()


def fit_h(objs):
    """image -> pitch homography from the boxes' unsmoothed pitch corners (they were projected through it exactly)."""
    im, pi = [], []
    for o in objs:
        b, r = o["bbox_image"], o.get("bbox_pitch_raw")
        if not r or o["attributes"]["role"] == "ball":
            continue
        y = b["y"] + b["h"]
        for x, k in ((b["x"], "bottom_left"), (b["x"] + b["w"], "bottom_right"), (b["x"] + b["w"] / 2, "bottom_middle")):
            im.append((x, y))
            pi.append((r["x_" + k], r["y_" + k]))
    if len(im) < 6:
        return None
    H, _ = cv2.findHomography(np.array(im, float), np.array(pi, float), 0)
    return None if H is None else (H / H[2, 2]).tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=Path("data/mock_dataset"))
    ap.add_argument("--videos", type=Path, required=True, help="folder with 1_HQ.mkv and 2_HQ.mkv")
    ap.add_argument("--out", type=Path, default=Path("data/mock_testset"))
    ap.add_argument("--clips", type=int, default=10)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    m = json.loads((a.dataset / "match.json").read_text())
    rng = random.Random(a.seed)
    pick = []
    for h in (1, 2):
        cs = [c["name"] for c in m["clips"] if c["half"] == h]
        live = []
        for c in cs:
            d = json.loads((a.dataset / "valid" / c / "Labels-GameState.json").read_text())
            if sum(i["live"] for i in d["images"]) >= 500:
                live.append(c)
        pick += sorted(rng.sample(live, a.clips // 2 + (h == 1) * (a.clips % 2)))
    tasks = []
    for c in pick:
        d = json.loads((a.dataset / "valid" / c / "Labels-GameState.json").read_text())
        half = int(d["info"]["game_time_start"][0])
        by = {}
        for o in d["annotations"]:
            by.setdefault(o["image_id"], []).append(o)
        out = a.out / c
        out.mkdir(parents=True, exist_ok=True)
        frames = []
        for im in d["images"][a.every // 2::a.every]:
            f = out / f"{im['video_frame']:06d}.jpg"
            if not f.exists() and not frame(a.videos / f"{half}_HQ.mkv", im["video_frame"], f):
                continue
            objs = by.get(im["image_id"], [])
            pre = []
            for o in objs:
                b, t = o["bbox_image"], o["attributes"]
                pre.append({"box": [b["x"], b["y"], b["w"], b["h"]], "role": t["role"], "team": t["team"],
                            "jersey": o.get("pipeline_jersey"), "pipeline_track": o["track_id"], "score": o.get("score")})
            frames.append({"image_id": im["image_id"], "file": f.name, "video_frame": im["video_frame"],
                           "pipeline_labelled": im["is_labeled"], "H": fit_h(objs), "pre": pre})
        tasks.append({"clip": c, "half": half, "frames": frames})
        print(c, "half", half, len(frames), "frames,", sum(f["pipeline_labelled"] for f in frames), "pre-labelled", flush=True)
    (a.out / "tasks.json").write_text(json.dumps({"match": m["match"], "kit_side_by_half": m["kit_side_by_half"], "every": a.every,
                                                  "seed": a.seed, "tasks": tasks}, indent=1))


if __name__ == "__main__":
    main()
