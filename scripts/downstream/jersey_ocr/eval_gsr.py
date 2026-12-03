"""
eval_gsr.py -- how trustworthy are the jersey readers (reader.py) as a labeller? Checked on GSR valid's select / test clips.

Every --every th frame, every player / goalkeeper box (GSR's own boxes): legibility of the whole crop, and the number read
from torso crops of a few shapes. GSR labels the number per track, not per frame, so a read is checked against the track's
number: it measures precision (a number read must be the right one) and yield, not visibility. Thresholds (legibility,
read confidence) and the torso shape are chosen on select for precision >= --target with the most crops, frozen for test.

    python scripts/downstream/jersey_ocr/eval_gsr.py
"""
import argparse
import itertools
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/downstream/calibration"))
sys.path.insert(0, str(Path(__file__).parent))
import reader as R  # noqa: E402

OUT = ROOT / "data/outputs/downstream/jersey_ocr"
SHAPES = {"t12-55": (0.12, 0.55, 0.12), "t05-60": (0.05, 0.60, 0.05), "t15-50": (0.15, 0.50, 0.18), "t10-70": (0.10, 0.70, 0.08)}


def collect(a):
    import calib_replay as cr
    dst = OUT / "reads.pkl"
    if dst.exists():
        return pickle.loads(dst.read_bytes())
    leg, nr, pose = R.Legibility(), R.NumberReader(), R.Pose()
    rows = []
    for split, seqs in (("select", cr.SELECT), ("test", cr.TEST)):
        for s in seqs:
            L = json.loads((ROOT / "data/gsr/valid" / s / "Labels-GameState.json").read_text())
            files = {i["image_id"]: i["file_name"] for i in L["images"]}
            by = defaultdict(list)
            for an in L["annotations"]:
                at = an.get("attributes") or {}
                if at.get("role") in ("player", "goalkeeper"):
                    by[an["image_id"]].append(an)
            for iid in sorted(by)[::a.every]:
                im = cv2.imread(str(ROOT / "data/gsr/valid" / s / "img1" / files[iid]))
                bx = [(an["bbox_image"]["x"], an["bbox_image"]["y"], an["bbox_image"]["x"] + an["bbox_image"]["w"],
                       an["bbox_image"]["y"] + an["bbox_image"]["h"]) for an in by[iid]]
                pt = pose.torso(im, bx)
                for an, pc in zip(by[iid], pt):
                    b = an["bbox_image"]
                    ltrb = (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])
                    f = R.full(im, ltrb)
                    if f is None:
                        continue
                    tc = {k: R.torso(im, ltrb, *v) for k, v in SHAPES.items()}
                    tc["pose"], tc["pose|t15-50"] = pc, pc if pc is not None else tc["t15-50"]
                    rows.append(dict(split=split, seq=s, iid=iid, track=an["track_id"], gt=an["attributes"]["jersey"],
                                     h=b["h"], full=f, torso=tc))
            print(split, s, len(rows), flush=True)
    for i in range(0, len(rows), 256):
        ch = rows[i:i + 256]
        for r, p in zip(ch, leg([r["full"] for r in ch])):
            r["leg"] = float(p)
    for k in list(SHAPES) + ["pose", "pose|t15-50"]:
        idx = [i for i, r in enumerate(rows) if r["leg"] >= 0.05 and r["torso"][k] is not None]
        for j in range(0, len(idx), 256):
            ch = [rows[i] for i in idx[j:j + 256]]
            for r, (t, c) in zip(ch, nr.read([r["torso"][k] for r in ch])):
                r.setdefault("read", {})[k] = (t, c)
    for r in rows:
        r.pop("full")
        r.pop("torso")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(pickle.dumps(rows))
    return rows


def stats(rows, k, lt, ct):
    lab = [r for r in rows if r["leg"] >= lt and k in r.get("read", {}) and r["read"][k][1] >= ct and r["read"][k][0]]
    known = [r for r in lab if r["gt"]]
    ok = sum(r["read"][k][0] == str(r["gt"]) for r in known)
    return dict(n=len(lab), checked=len(known), prec=ok / max(1, len(known)), share=len(lab) / max(1, len(rows)),
                partial=sum(r["read"][k][0] != str(r["gt"]) and r["read"][k][0] in str(r["gt"]) for r in known) / max(1, len(known)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--target", type=float, default=0.97)
    a = ap.parse_args()
    rows = collect(a)
    sp = {s: [r for r in rows if r["split"] == s] for s in ("select", "test")}
    L = [f"# Jersey readers on GSR ({len(rows)} player / goalkeeper crops, every {a.every}th frame)", "",
         f"Crops with a GSR number: select {sum(bool(r['gt']) for r in sp['select'])} / {len(sp['select'])}, "
         f"test {sum(bool(r['gt']) for r in sp['test'])} / {len(sp['test'])}. Legibility >= 0.5: "
         f"{np.mean([r['leg'] >= .5 for r in rows]):.1%} of crops.", "",
         "| torso shape | legibility >= | read conf >= | select precision | select labelled | test precision | test labelled | test partial reads |",
         "|---|---|---|---|---|---|---|---|"]
    best = None
    for k, lt, ct in itertools.product(list(SHAPES) + ["pose", "pose|t15-50"], (0.3, 0.5, 0.7, 0.9), (0.0, 0.5, 0.8, 0.9, 0.95)):
        s = stats(sp["select"], k, lt, ct)
        if s["prec"] >= a.target and (best is None or s["n"] > best[1]["n"]):
            best = ((k, lt, ct), s)
    rows_out = [(k, .5, .0) for k in list(SHAPES) + ["pose", "pose|t15-50"]] + ([best[0]] if best else [])
    for k, lt, ct in rows_out:
        s, t = stats(sp["select"], k, lt, ct), stats(sp["test"], k, lt, ct)
        L.append(f"| {k} | {lt} | {ct} | {s['prec']:.1%} | {s['n']} ({s['share']:.1%}) | **{t['prec']:.1%}** | {t['n']} ({t['share']:.1%}) | {t['partial']:.1%} |")
    L += ["", f"Chosen on select (precision >= {a.target:.0%}, most crops): {best[0] if best else None}, last row."]
    t = [r for r in sp["test"] if r["gt"]]
    for lo, hi in ((0, 80), (80, 120), (120, 1e9)):
        g = [r for r in t if lo <= r["h"] < hi]
        k, lt, ct = best[0] if best else ("t12-55", .5, 0)
        s = stats(g, k, lt, ct)
        L.append(f"- test boxes {lo}-{hi if hi < 1e9 else 'up'} px tall: {len(g)} crops, labelled {s['share']:.1%}, precision {s['prec']:.1%}")
    md = "\n".join(L)
    print(md)
    (OUT / "report.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
