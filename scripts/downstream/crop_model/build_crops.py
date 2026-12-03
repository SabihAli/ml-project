"""
build_crops.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 4.2: person crops with role / team / jersey labels for the
crop model (OSNet x1.0; decided 2026-11-22: OSNet, no pixels lost, train on `pool` too).

Every GT person box (player, goalkeeper, referee, other) of every Nth frame, cut at NATIVE resolution (GSR boxes are
<= ~235 px tall at 1080p, so the model's 256x128 input loses nothing; resizing happens at train time) with a small
context margin. Splits from gsr_io (scripts/ball_temporal): train + pool (incl. the GSR test split) -> training,
select -> model selection, test -> held out. One labels CSV per split.

    python scripts/downstream/crop_model/build_crops.py --every 5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "ball_temporal"))
from gsr_io import discover  # noqa: E402

OUT = ROOT / "data" / "outputs" / "downstream" / "crop_model" / "crops"
ROLES = ("player", "goalkeeper", "referee", "other")
FIELDS = ["split", "seq", "frame", "track_id", "role", "team", "jersey", "x", "y", "w", "h", "path"]


def one(job):
    name, container, split, every, margin = job
    seq = Path(container)
    d = json.loads((seq / "Labels-GameState.json").read_text())
    files = {im["image_id"]: im["file_name"] for im in d["images"]}
    order = {iid: i for i, iid in enumerate(sorted(files, key=lambda k: files[k]))}
    by_img = {}
    for a in d["annotations"]:
        at, bb = a.get("attributes") or {}, a.get("bbox_image")
        if a.get("supercategory") != "object" or at.get("role") not in ROLES or not isinstance(bb, dict):
            continue
        if a["image_id"] not in order or order[a["image_id"]] % every:
            continue
        by_img.setdefault(a["image_id"], []).append((a, at, bb))
    rows, out_dir = [], OUT / split / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for iid, anns in sorted(by_img.items(), key=lambda kv: order[kv[0]]):
        img = cv2.imread(str(seq / d.get("info", {}).get("im_dir", "img1") / files[iid]))
        if img is None:
            continue
        H, W = img.shape[:2]
        for a, at, bb in anns:
            x, y, w, h = bb["x"], bb["y"], bb["w"], bb["h"]
            mx, my = margin * w, margin * h
            x0, y0 = int(max(0, x - mx)), int(max(0, y - my))
            x1, y1 = int(min(W, x + w + mx)), int(min(H, y + h + my))
            if x1 - x0 < 4 or y1 - y0 < 8:
                continue
            fn = f"{order[iid]:04d}_{a['id']}.jpg"
            cv2.imwrite(str(out_dir / fn), img[y0:y1, x0:x1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append({"split": split, "seq": name, "frame": order[iid], "track_id": a.get("track_id"),
                         "role": at["role"], "team": at.get("team") or "", "jersey": at.get("jersey") or "",
                         "x": x, "y": y, "w": w, "h": h, "path": f"{split}/{name}/{fn}"})
    return split, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N sequences")
    a = ap.parse_args()
    refs = [r for r in discover(ROOT / "data" / "gsr") if r.split in ("train", "pool", "select", "test")]
    if a.limit:
        refs = refs[:a.limit]
    split_of = {"train": "train", "pool": "train", "select": "select", "test": "test"}
    jobs = [(r.name, r.container, split_of[r.split], a.every, a.margin) for r in refs if r.kind == "dir"]
    print(f"{len(jobs)} sequences ({len(refs) - len(jobs)} zip-only skipped)", flush=True)
    rows = {"train": [], "select": [], "test": []}
    with Pool(a.procs) as p:
        for k, (split, rs) in enumerate(p.imap_unordered(one, jobs), 1):
            rows[split] += rs
            if k % 10 == 0:
                print(f"  {k}/{len(jobs)} sequences", flush=True)
    for split, rs in rows.items():
        with open(OUT / f"{split}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(sorted(rs, key=lambda r: (r["seq"], r["frame"])))
        n_j = sum(1 for r in rs if r["jersey"])
        print(f"{split}: {len(rs)} crops, {len({r['seq'] for r in rs})} sequences, roles "
              f"{ {k: sum(r['role'] == k for r in rs) for k in ROLES} }, with jersey {n_j}", flush=True)


if __name__ == "__main__":
    main()
