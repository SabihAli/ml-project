"""
jersey_vlm_windows.py -- Qwen check on the jersey labels (FULL_MATCH_PLAN step 5).

jersey_windows.py's labels (looser thresholds + copy along the track) number nearly every track that shows a legible crop, so
Qwen adds no recall (2 val windows: 184 -> 185 numbered tracks). It is used as a check instead: for every numbered track, Qwen3-VL-8B
reads the K most legible crops that carry the label; when >= 2 of its answers give the same other number
the whole track loses its labels (single-answer vetoes were mostly blurred crops, wrong as often as right: 2 val windows by eye). On GSR the same veto took the crop model's pooled reading from
87.3% to 95.3% precision (crop_model/jersey_vlm.py). Writes jersey_v2/<window>.pkl [(fno, track, ltwh, number)] and the
Qwen answers per track (jersey_v2/qwen/<window>.json).

    python scripts/downstream/trainset/jersey_vlm_windows.py [--split all] [--limit 2]
"""
import argparse, json, pickle, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in ("scripts/downstream/trainset", "scripts/downstream/vlm"):
    sys.path.insert(0, str(ROOT / p))
OUT = ROOT / "data/outputs/downstream/trainset"
IMG = ROOT / "data/pseudo_gsr/test"
K = 3
Q = ("This player was cut out of a football (soccer) broadcast. What number is printed on the player's shirt? "
     "Answer with the number only, or none if no number can be read.")


def window(s, q):
    import qwen_pilot as qp
    dst = OUT / "jersey_v2" / f"{s}.pkl"
    if dst.exists():
        return None
    v1 = pickle.loads((OUT / "jersey" / f"{s}.pkl").read_bytes())
    leg = {(r["fno"], r["track"]): r["leg"] for r in pickle.loads((OUT / "jersey" / "raw" / f"{s}.pkl").read_bytes())}
    T = defaultdict(list)
    for x in v1:
        T[x[1]].append(x)
    asks = [(t, x) for t, xs in T.items() for x in sorted(xs, key=lambda x: -leg.get((x[0], t), 0))[:K]]
    ans = defaultdict(list)
    for i in range(0, len(asks), 32):
        ims, ts = [], []
        for t, (f, _, (x, y, w, h), _) in asks[i:i + 32]:
            c = qp.crop(cv2.imread(str(IMG / s / "img1" / f"{f:06d}.jpg")), (x, y, x + w, y + h))
            if c is not None:
                ims.append(c)
                ts.append(t)
        for t, a in zip(ts, q.ask(ims, Q, 5) if ims else []):
            ans[t].append(a)
    veto = set()
    for t, al in ans.items():
        ns = [m.group(0) for a in al for m in [re.search(r"\d{1,2}", a)] if m]
        if ns:
            n, c = Counter(ns).most_common(1)[0]
            if c >= 2 and n != T[t][0][3]:
                veto.add(t)
    lab = [x for x in v1 if x[1] not in veto]
    (OUT / "jersey_v2" / "qwen").mkdir(parents=True, exist_ok=True)
    dst.write_bytes(pickle.dumps(lab))
    (OUT / "jersey_v2" / "qwen" / f"{s}.json").write_text(json.dumps({str(t): [T[t][0][3], al] for t, al in ans.items()}))
    return len(v1), len(lab), len(T), len(T) - len(veto)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="all", choices=["val", "train", "all"])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import qwen_pilot as qp
    sp = json.loads((ROOT / "data/pseudo_gsr/split.json").read_text())
    ws = sp["val"]["windows"] + sp["train"]["windows"] if a.split == "all" else sp[a.split]["windows"]
    ws = [s for s in ws if (OUT / "jersey" / f"{s}.pkl").exists()]
    ws = ws[:a.limit] if a.limit else ws
    q = qp.Qwen()
    tot = np.zeros(4)
    for s in ws:
        t0 = time.time()
        r = window(s, q)
        if r:
            tot += r
            print(f"{s}: crops {r[0]} -> {r[1]}, numbered tracks {r[2]} -> {r[3]}, {time.time() - t0:.0f} s", flush=True)
    if tot[0]:
        print(f"total: crops {int(tot[0])} -> {int(tot[1])}, numbered tracks {int(tot[2])} -> {int(tot[3])} "
              f"({1 - tot[3] / tot[2]:.1%} vetoed)")


if __name__ == "__main__":
    main()
