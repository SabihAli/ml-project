"""
other_vlm.py -- "other" labels (stewards, ball boys, staff, substitutes) on the SoccerNet windows (FULL_MATCH_PLAN.md step 5).

Candidates: tracks standing > 3 m outside the lines in > 80% of their positions (other_rule.py) whose kit is unlike both teams and
the window's officials (cosine < KIT to every centroid of label_windows.py's labels). Position alone caught mostly throw-ins,
corners and linesmen (about 30% right by eye on val); with the kit check about 75%.
Check: Qwen3-VL-8B (vlm/qwen_pilot.py) on N crops per track, asked what the person WEARS (kit / referee / bib / clothes); the
track is "other" when >= NEED answers are bib or clothes. Asked for the role instead, Qwen called ball boys and stewards
"player" (kept 2 of 32 val tracks). Val, checked by eye: 19 tracks kept, all right (ball boys, stewards, staff); 5 ball boys
missed; every player at the line and linesman rejected.
Writes other/<split>.pkl {(window, track): verdict} and a sheet of the kept and rejected tracks for checking by eye.

    python scripts/downstream/trainset/other_vlm.py --split val
"""
import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in ("scripts/downstream/trainset", "scripts/downstream/vlm"):
    sys.path.insert(0, str(ROOT / p))
OUT = ROOT / "data/outputs/downstream/trainset"
IMG = ROOT / "data/pseudo_gsr/test"
KIT, N, NEED = 0.6, 5, 4
Q = ("This person was cut out of a football (soccer) broadcast. What is the person wearing? Answer with exactly one word: "
     "kit (a team's football shirt and shorts, as worn by the players in the match), referee (a referee's uniform), "
     "bib (a training bib or high-visibility vest over clothes), or clothes (ordinary clothes, tracksuit or jacket).")
WORDS = ("kit", "referee", "bib", "clothes")


def _unit(v):
    v = np.mean(v, 0)
    return v / (np.linalg.norm(v) + 1e-9)


def candidates(windows):
    import other_rule as orr
    out = []
    for s in windows:
        T = pickle.loads((OUT / "tracks_v2" / f"{s}.pkl").read_bytes())["tracks"]
        L = pickle.loads((OUT / "labels" / f"{s}.pkl").read_bytes())
        C = [_unit([T[t]["hist"] for t, (r, c) in L.items() if r == "player" and c == k])
             for k in (0, 1) if any(r == "player" and c == k for r, c in L.values())]
        off = [T[t]["hist"] for t, (r, _) in L.items() if r in ("referee", "goalkeeper")]
        C += [_unit(off)] if off else []
        for t, v in T.items():
            if C and orr.is_other(v, 0.8, 3.0) and max(float(c @ v["hist"]) for c in C) < KIT:
                out.append((s, t, v))
    return out


def crops(s, v):
    import qwen_pilot as qp
    ii = np.linspace(0, len(v["fno"]) - 1, N).round().astype(int)
    res = []
    for i in ii:
        f, (x, y, w, h) = v["fno"][i], v["ltwh"][i]
        im = cv2.imread(str(IMG / s / "img1" / f"{f:06d}.jpg"))
        c = qp.crop(im, (x, y, x + w, y + h))
        if c is not None:
            res.append(c)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "train"])
    a = ap.parse_args()
    import qwen_pilot as qp
    ws = json.loads((ROOT / "data/pseudo_gsr/split.json").read_text())[a.split]["windows"]
    ws = [s for s in ws if (OUT / "labels" / f"{s}.pkl").exists()]
    cand = candidates(ws)
    print(f"{a.split}: {len(cand)} candidate tracks in {len(ws)} windows", flush=True)
    q = qp.Qwen()
    verdict, tiles = {}, {"other": [], "not": []}
    for s, t, v in cand:
        cs = crops(s, v)
        ans = q.ask(cs, Q, 4) if cs else []
        votes = Counter(next((w for w in WORDS if w in x), "?") for x in ans)
        keep = votes["bib"] + votes["clothes"] >= NEED
        verdict[s, t] = ("other" if keep else None, dict(votes))
        if cs:
            tiles["other" if keep else "not"].append(cv2.resize(cs[len(cs) // 2][:, :, ::-1], (80, 160)))
    (OUT / "other").mkdir(parents=True, exist_ok=True)
    (OUT / "other" / f"{a.split}.pkl").write_bytes(pickle.dumps(verdict))
    for k, ts in tiles.items():
        if ts:
            while len(ts) % 12:
                ts.append(np.zeros((160, 80, 3), np.uint8))
            cv2.imwrite(str(OUT / "other" / f"{a.split}_{k}.jpg"), np.vstack([np.hstack(ts[i:i + 12]) for i in range(0, len(ts), 12)]))
    kept = sum(1 for v in verdict.values() if v[0])
    print(f"kept as other: {kept} of {len(verdict)} tracks; votes of the rest: "
          f"{Counter(max(v[1], key=v[1].get) if v[1] else '?' for v in verdict.values() if not v[0])}")


if __name__ == "__main__":
    main()
