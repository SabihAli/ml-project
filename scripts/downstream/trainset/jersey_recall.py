"""
jersey_recall.py -- more jersey labels without losing precision (FULL_MATCH_PLAN step 5), checked on GSR select / test with the
cached reads of jersey_ocr/jnr_eval.py (Grad) and eval_gsr.py (Koshkina, pose torso crop), every 5th frame.

  base     "both agree" as adopted (Grad uncertainty <= 0.8, legibility >= 0.3, same number; track majority 0.5, 2 votes)
  copy     the track's agreed number also labels the track's other crops where a reader says a number is visible
           (legibility >= L or Grad uncertainty <= U), whatever those crops read
  loosen   "both agree" with looser thresholds (grid on select, most crops at >= 99% select precision, frozen for test)
GSR gives one number per track, also on crops where it is not visible, so precision here checks the number, not whether it shows:
copy's visibility is checked by eye on a sheet of copied crops (jersey_recall_copy.jpg).

    python scripts/downstream/trainset/jersey_recall.py
"""
import itertools, json, pickle, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
JO = ROOT / "data/outputs/downstream/jersey_ocr"
OUT = ROOT / "data/outputs/downstream/trainset"


def rows():
    jr = pickle.loads((JO / "jnr_reads.pkl").read_bytes())
    kos = {(r["seq"], r["iid"], r["track"]): r for r in pickle.loads((JO / "reads.pkl").read_bytes())}
    for r in jr:
        k = kos.get((r["seq"], r["iid"], r["track"]))
        r["leg"] = k["leg"] if k else 0.0
        kr = (k or {}).get("read", {}).get("pose|t15-50")
        r["kos"] = kr[0] if kr and kr[0] else None
    return jr


def agree(rs, unc, leg, share, votes):
    """{crop id: number} from both-agree + track majority, and {track: number}."""
    T = defaultdict(list)
    for r in rs:
        if r["unc"] <= unc and r["leg"] >= leg and r["num"] == r["kos"]:
            T[r["seq"], r["track"]].append(r)
    lab, tn = {}, {}
    for t, v in T.items():
        n, k = Counter(r["num"] for r in v).most_common(1)[0]
        if k >= votes and k / len(v) >= share:
            tn[t] = n
            lab.update({id(r): n for r in v if r["num"] == n})
    return lab, tn


def copy(rs, lab, tn, L, U):
    lab = dict(lab)
    for r in rs:
        t = (r["seq"], r["track"])
        if t in tn and id(r) not in lab and (r["leg"] >= L or r["unc"] <= U):
            lab[id(r)] = tn[t]
    return lab


def score(rs, lab):
    by = {id(r): r for r in rs}
    kn = [(by[i], n) for i, n in lab.items() if by[i]["gt"]]
    numbered = sum(1 for r in rs if r["gt"])
    return (sum(n == str(r["gt"]) for r, n in kn) / max(1, len(kn)), len(lab), len(lab) / max(1, numbered),
            len({(by[i]["seq"], by[i]["track"]) for i in lab}))


def main():
    jr = rows()
    sp = {s: [r for r in jr if r["split"] == s] for s in ("select", "test")}
    L = ["# More jersey labels: copy along the track, or looser thresholds (GSR, every 5th frame)", "",
         "| method | split | precision | crops labelled | share of numbered crops | tracks |", "|---|---|---|---|---|---|"]
    row = lambda name, s, m: L.append(f"| {name} | {s} | {m[0]:.1%} | {m[1]} | {m[2]:.1%} | {m[3]} |")  # noqa: E731
    base = {s: agree(sp[s], 0.8, 0.3, 0.5, 2) for s in sp}
    for s in sp:
        row("base (both agree)", s, score(sp[s], base[s][0]))
    for Lg, U in ((0.3, -1), (0.5, -1), (0.7, -1), (-1, 0.8), (-1, 1.2), (0.5, 0.8), (0.0, 99)):
        name = f"copy: legibility >= {Lg} or uncertainty <= {U}" if Lg >= 0 and U >= 0 else (
            f"copy: legibility >= {Lg}" if Lg >= 0 else f"copy: uncertainty <= {U}")
        name = "copy: every crop of the track" if U == 99 else name
        for s in sp:
            row(name, s, score(sp[s], copy(sp[s], *base[s], Lg if Lg >= 0 else 9, U)))
    best = None
    for u, lg, sh, v in itertools.product((0.8, 1.0, 1.2, 1.5, 2.0), (0.0, 0.1, 0.2, 0.3), (0.5, 0.6), (1, 2)):
        p, n, _, _ = score(sp["select"], agree(sp["select"], u, lg, sh, v)[0])
        if p >= 0.99 and (best is None or n > best[1]):
            best = ((u, lg, sh, v), n)
    u, lg, sh, v = best[0]
    for s in sp:
        row(f"loosen: uncertainty <= {u}, legibility >= {lg}, majority {sh}, votes {v}", s, score(sp[s], agree(sp[s], u, lg, sh, v)[0]))
    md = "\n".join(L)
    print(md)
    (OUT / "jersey_recall.md").write_text(md + "\n", encoding="utf-8")
    # sheet: copied crops (legibility >= 0.5) on test, for a visibility check by eye
    lab, tn = base["test"]
    cp = copy(sp["test"], lab, tn, 0.5, -1)
    by = {id(r): r for r in sp["test"]}
    add = [by[i] for i in cp if i not in lab]
    rng = random.Random(0)
    tiles = []
    for r in rng.sample(add, min(48, len(add))):
        Lb = json.loads((ROOT / "data/gsr/valid" / r["seq"] / "Labels-GameState.json").read_text())
        an = next(a for a in Lb["annotations"] if a["image_id"] == r["iid"] and a["track_id"] == r["track"])
        f = next(i["file_name"] for i in Lb["images"] if i["image_id"] == r["iid"])
        im = cv2.imread(str(ROOT / "data/gsr/valid" / r["seq"] / "img1" / f))
        b = an["bbox_image"]
        c = im[max(0, int(b["y"])):int(b["y"] + b["h"]), max(0, int(b["x"])):int(b["x"] + b["w"])]
        c = cv2.resize(c, (100, 200))
        cv2.putText(c, cp[id(r)], (3, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        tiles.append(c)
    while len(tiles) % 12:
        tiles.append(np.zeros((200, 100, 3), np.uint8))
    cv2.imwrite(str(OUT / "jersey_recall_copy.jpg"), np.vstack([np.hstack(tiles[i:i + 12]) for i in range(0, len(tiles), 12)]))


if __name__ == "__main__":
    main()
