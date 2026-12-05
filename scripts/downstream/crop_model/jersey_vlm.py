"""
jersey_vlm.py -- Qwen3-VL-8B as a third jersey reader beside the crop model's pooled reading (jersey_context.py), GSR select / test.

Per GSR track: the K most legible crops (Koshkina legibility >= FLOOR), each asked for the shirt number ("none" when not
visible); the track's Qwen number is the majority of its numeric answers (>= 2 of them, or 1 when the track has 1 crop).
Combinations with the pooled crop-model reading (legibility-weighted, floor 0.3: test F1 90.7%):
  qwen          Qwen alone
  agree         a number only when pooled and Qwen agree
  pooled|qwen   pooled, Qwen fills tracks pooled leaves blank
  qwen|pooled   Qwen, pooled fills the rest
  veto          pooled, blanked when Qwen reads a different number
Answers cached in data/outputs/downstream/crop_model/jersey_context/qwen_<split>.json.

    python scripts/downstream/crop_model/jersey_vlm.py
"""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in ("scripts/downstream/crop_model", "scripts/downstream/vlm"):
    sys.path.insert(0, str(ROOT / p))
import jersey_context as jc

K, FLOOR = 3, 0.3
Q = ("This player was cut out of a football (soccer) broadcast. What number is printed on the player's shirt? "
     "Answer with the number only, or none if no number can be read.")


def ask_all(rs, T, split):
    f = jc.OUT / f"qwen_{split}.json"
    cache = json.loads(f.read_text()) if f.exists() else {}
    todo = []
    for t, ks in T.items():
        good = sorted((k for k in ks if rs[k]["leg"] >= FLOOR), key=lambda k: -rs[k]["leg"])[:K]
        todo += [k for k in good if str(k) not in cache]
    if todo:
        import qwen_pilot as qp
        q = qp.Qwen()
        boxes = {}
        for s in {rs[k]["seq"] for k in todo}:
            L = json.loads((ROOT / "data/gsr/valid" / s / "Labels-GameState.json").read_text())
            files = {i["image_id"]: i["file_name"] for i in L["images"]}
            for a in L["annotations"]:
                if "track_id" in a:
                    b = a["bbox_image"]
                    boxes[s, a["image_id"], a["track_id"]] = (files[a["image_id"]], (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]))
        for i in range(0, len(todo), 32):
            ks, ims = [], []
            for k in todo[i:i + 32]:
                r = rs[k]
                fn, b = boxes[r["seq"], r["iid"], r["track"]]
                c = qp.crop(cv2.imread(str(ROOT / "data/gsr/valid" / r["seq"] / "img1" / fn)), b)
                if c is not None:
                    ks.append(k)
                    ims.append(c)
            for k, ans in zip(ks, q.ask(ims, Q, 5)):
                cache[str(k)] = ans
            print(split, i + 32, "of", len(todo), flush=True)
        f.write_text(json.dumps(cache))
    out = {}
    for t, ks in T.items():
        nums = [m.group(0) for k in ks if str(k) in cache for m in [re.search(r"\d{1,2}", cache[str(k)])] if m]
        asked = sum(1 for k in ks if str(k) in cache)
        if nums:
            n, c = Counter(nums).most_common(1)[0]
            out[t] = n if c >= min(2, asked) else None
        else:
            out[t] = None
    return out


def main():
    jr = jc.rows()
    L = [f"# Qwen3-VL-8B as a jersey reader with the crop model's pooled reading (GSR tracks, {K} most legible crops per track)", "",
         "| method | split | F1 | precision | recall |", "|---|---|---|---|---|"]
    for sp in ("select", "test"):
        rs = [r for r in jr if r["split"] == sp]
        z = jc.embed(rs, None, sp)
        z["rows"] = rs
        T = defaultdict(list)
        for k, r in enumerate(rs):
            T[r["seq"], r["track"]].append(k)
        gt = {t: (str(rs[ks[0]]["gt"]) if rs[ks[0]]["gt"] not in (None, "", "None") else None) for t, ks in T.items()}
        pooled = jc.decide(T, z, "pooled", "legibility", 0.3, 99.0)
        qw = ask_all(rs, T, sp)
        combos = {
            "pooled (crop model)": pooled,
            "qwen": qw,
            "agree": {t: pooled[t] if pooled[t] == qw[t] else None for t in T},
            "pooled|qwen": {t: pooled[t] or qw[t] for t in T},
            "qwen|pooled": {t: qw[t] or pooled[t] for t in T},
            "veto": {t: pooled[t] if not qw[t] or qw[t] == pooled[t] else None for t in T},
        }
        for name, pr in combos.items():
            L.append(f"| {name} | {sp} | {jc.f1(T, gt, pr)[0]:.1%} | {jc.f1(T, gt, pr)[1]:.1%} | {jc.f1(T, gt, pr)[2]:.1%} |")
    md = "\n".join(L)
    print(md)
    (jc.OUT / "report_vlm.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
