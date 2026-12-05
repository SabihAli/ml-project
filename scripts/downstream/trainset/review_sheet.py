"""
review_sheet.py -- frames for checking the step-5 labels by eye: role / team boxes (label_windows.py) and jersey numbers
(jersey_windows.py), one window per match, spread over train and val.
Box colours: green / blue = player of team 0 / 1, white = player without a team, yellow = goalkeeper, black = referee,
magenta = other (other_vlm.py), grey = unlabelled. A number above a box is its jersey label in that frame.

    python scripts/downstream/trainset/review_sheet.py [--n 24] [--frames 2]
    python scripts/downstream/trainset/review_sheet.py --same_as review --relabel --out review_jersey2
"""
import argparse, json, pickle, random
from collections import defaultdict
from pathlib import Path
import sys
import cv2

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "data/outputs/downstream/trainset"
IMG = ROOT / "data/pseudo_gsr/test"
COL = {"player0": (0, 200, 0), "player1": (255, 120, 0), "playerNone": (255, 255, 255), "goalkeeper": (0, 255, 255),
       "referee": (0, 0, 0), "other": (255, 0, 255), None: (128, 128, 128)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--same_as", help="render the frames of an earlier review folder (e.g. review)")
    ap.add_argument("--relabel", action="store_true", help="jersey labels recomputed from the raw reads with jersey_windows.label")
    ap.add_argument("--out", default="review")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    sp = json.loads((ROOT / "data/pseudo_gsr/split.json").read_text())
    idx = json.loads((ROOT / "data/pseudo_gsr/index.json").read_text())
    match = {seq: src.split("/")[0] for src, seq in idx.items()}
    other = {}
    for f in (OUT / "other").glob("*.pkl"):
        other.update({k: v for k, v in pickle.loads(f.read_bytes()).items() if v[0]})
    by_match = defaultdict(list)
    for split in ("val", "train"):
        for s in sp[split]["windows"]:
            if (OUT / "jersey" / f"{s}.pkl").exists():
                by_match[match[s]].append((split, s))
    ms = rng.sample(sorted(by_match), min(a.n, len(by_match)))
    dst = OUT / a.out
    dst.mkdir(exist_ok=True)
    same = defaultdict(list)
    if a.same_as:
        for f in sorted((OUT / a.same_as).glob("*.jpg")):
            sp_, s_, f_ = f.stem.split("_")
            same[sp_, s_].append(int(f_))
    jobs = list(same) if a.same_as else [rng.choice(by_match[m]) for m in ms]
    import jersey_windows as jw
    for split, s in jobs:
        m = match[s]
        tr = pickle.loads((OUT / "tracks_v2" / f"{s}.pkl").read_bytes())["tracks"]
        lab = pickle.loads((OUT / "labels" / f"{s}.pkl").read_bytes())
        J = (jw.label(pickle.loads((OUT / "jersey" / "raw" / f"{s}.pkl").read_bytes())) if a.relabel
             else pickle.loads((OUT / "jersey" / f"{s}.pkl").read_bytes()))
        num = {(f, t): n for f, t, _, n in J}
        boxes = defaultdict(list)
        for t, v in tr.items():
            for f, b in zip(v["fno"], v["ltwh"]):
                boxes[f].append((t, b))
        # prefer frames that carry jersey labels, so numbers can be checked
        jf = sorted({f for f, _ in num})
        fr = same[split, s] or (rng.sample(jf, min(a.frames, len(jf))) if jf else rng.sample(sorted(boxes), a.frames))
        for f in fr:
            im = cv2.imread(str(IMG / s / "img1" / f"{f:06d}.jpg"))
            for t, (x, y, w, h) in boxes[f]:
                ro = lab.get(t)
                key = "other" if (s, t) in other else None if ro is None else (f"player{ro[1]}" if ro[0] == "player" else ro[0])
                p1, p2 = (int(x), int(y)), (int(x + w), int(y + h))
                cv2.rectangle(im, p1, p2, COL[key], 3)
                if (f, t) in num:
                    cv2.putText(im, num[f, t], (p1[0], p1[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5)
                    cv2.putText(im, num[f, t], (p1[0], p1[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
            cv2.putText(im, f"{split} {s} {m[:60]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imwrite(str(dst / f"{split}_{s}_{f:06d}.jpg"), im)
    print(f"{len(jobs)} windows -> {dst}")


if __name__ == "__main__":
    main()
