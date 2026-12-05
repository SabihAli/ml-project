"""
jersey_context.py -- does more of the track help the crop model's jersey heads? (FULL_MATCH_PLAN step 6), GSR select / test.

Crops: GSR's own player / goalkeeper boxes and tracks (perfect tracks, so this isolates the jersey decision), every 5th frame,
the same crops as jersey_ocr/jnr_eval.py, so Koshkina's legibility and Grad's uncertainty are known per crop.
Per track (GSR number or none), the number is decided by
  vote      today's rule (e2e_crop_model.apply_jersey): crops with confidence >= thr vote their number, summed confidence
  weighted  1: as vote, each crop's vote times a readability weight (box height, Koshkina legibility, the model's own
            "a number is shown" probability 1 - P(d2 = none))
  pooled    2: sum over crops of w * log P(digit) per head, then argmax: for linear heads on one feature this is the same
            decision as averaging the crops' features (weighted) and reading once; crops with w below a floor left out
Thresholds (and an abstain margin) chosen on select for track F1, frozen for test. A track with no GSR number counts as a
wrong answer when given one. Cached outputs: data/outputs/downstream/crop_model/jersey_context/<split>.npz (probs + 512-d
features, for a learned pooling head later).

    python scripts/downstream/crop_model/jersey_context.py --weights runs/crop_model/c1_osnet_256/weights/best.pt
"""
import argparse, itertools, json, pickle, sys
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/downstream/crop_model"))
OUT = ROOT / "data/outputs/downstream/crop_model/jersey_context"
JO = ROOT / "data/outputs/downstream/jersey_ocr"


def rows():
    jr = pickle.loads((JO / "jnr_reads.pkl").read_bytes())
    kos = {(r["seq"], r["iid"], r["track"]): r for r in pickle.loads((JO / "reads.pkl").read_bytes())}
    for r in jr:
        k = kos.get((r["seq"], r["iid"], r["track"]))
        r["leg"] = k["leg"] if k else 0.0
    return jr


def embed(rs, weights, split):
    dst = OUT / f"{split}.npz"
    if dst.exists():
        return dict(np.load(dst))
    import torch
    import train_crop_model as tcm
    dev = torch.device("cuda")
    m = tcm.CropModel(pretrained=False).to(dev).eval()
    ck = torch.load(weights, map_location=dev)
    m.load_state_dict(ck["model"])
    Hs, Ws = ck.get("size", (tcm.H, tcm.W))
    feat = []
    m.d1.register_forward_hook(lambda mod, i, o: feat.append(i[0].float().cpu().numpy()))
    d1, d2, xs = [], [], []

    def flush():
        if xs:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                o = m(torch.from_numpy(np.stack(xs)).to(dev))
            d1.append(o["d1"].float().softmax(1).cpu().numpy())
            d2.append(o["d2"].float().softmax(1).cpu().numpy())
            xs.clear()
    by = defaultdict(list)
    for k, r in enumerate(rs):
        by[r["seq"]].append(k)
    for s, ks in by.items():
        L = json.loads((ROOT / "data/gsr/valid" / s / "Labels-GameState.json").read_text())
        files = {i["image_id"]: i["file_name"] for i in L["images"]}
        box = {(a["image_id"], a["track_id"]): a["bbox_image"] for a in L["annotations"] if "track_id" in a}
        cur, img = None, None
        for k in ks:
            r = rs[k]
            if r["iid"] != cur:
                cur, img = r["iid"], cv2.imread(str(ROOT / "data/gsr/valid" / s / "img1" / files[r["iid"]]))
            b = box[r["iid"], r["track"]]
            x, y, w, h = b["x"], b["y"], b["w"], b["h"]
            Hh, Ww = img.shape[:2]
            x0, y0 = int(max(0, x - .05 * w)), int(max(0, y - .05 * h))
            x1, y1 = int(min(Ww, x + 1.05 * w)), int(min(Hh, y + 1.05 * h))
            c = img[y0:max(y1, y0 + 8), x0:max(x1, x0 + 4), ::-1].astype(np.float32) / 255.0
            c = cv2.resize(c, (Ws, Hs), interpolation=cv2.INTER_LINEAR)
            xs.append(((c - tcm.MEAN) / tcm.STD).transpose(2, 0, 1).astype(np.float32))
            if len(xs) >= 256:
                flush()
        flush()
        print(split, s, flush=True)
    z = dict(d1=np.concatenate(d1), d2=np.concatenate(d2), f=np.concatenate(feat).astype(np.float16))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **z)
    return z


def num_of(a1, a2):
    if a2 == 10:
        return None
    return str(a2) if a1 == 10 else (f"{a1}{a2}" if a1 != 0 else None)


def weight(r, p2none, kind):
    if kind == "none":
        return 1.0
    if kind == "height":
        return min(1.0, r["h"] / 200.0)
    if kind == "legibility":
        return r["leg"]
    if kind == "shown":
        return 1.0 - p2none
    if kind == "legibility*shown":
        return r["leg"] * (1.0 - p2none)


def decide(T, z, method, kind, thr, margin):
    """T {track: [crop idx]} -> {track: number or None}."""
    out = {}
    lp1, lp2 = np.log(z["d1"] + 1e-6), np.log(z["d2"] + 1e-6)
    for t, ks in T.items():
        w = np.array([weight(z["rows"][k], z["d2"][k, 10], kind) for k in ks])
        if method == "pooled":
            keep = w >= thr
            if not keep.any():
                out[t] = None
                continue
            kk = np.array(ks)[keep]
            s1 = (w[keep, None] * lp1[kk]).sum(0) / w[keep].sum()
            s2 = (w[keep, None] * lp2[kk]).sum(0) / w[keep].sum()
            a1, a2 = int(s1.argmax()), int(s2.argmax())
            # abstain when the pooled reading is unsure: mean log-prob of the chosen digits below -margin
            out[t] = num_of(a1, a2) if s1[a1] + s2[a2] >= -margin else None
        else:
            tally = defaultdict(float)
            for k, wi in zip(ks, w):
                c = z["d1"][k].max() * z["d2"][k].max()
                n = num_of(int(z["d1"][k].argmax()), int(z["d2"][k].argmax()))
                if n and c >= thr:
                    tally[n] += c * wi
            if tally:
                n, s = max(tally.items(), key=lambda kv: kv[1])
                tot = sum(tally.values())
                out[t] = n if s / tot >= margin else None
            else:
                out[t] = None
    return out


def f1(T, gt, pred):
    tp = sum(1 for t in T if pred[t] and pred[t] == gt[t])
    npred = sum(1 for t in T if pred[t])
    nnum = sum(1 for t in T if gt[t])
    P, R = tp / max(1, npred), tp / max(1, nnum)
    return 2 * P * R / max(1e-9, P + R), P, R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(ROOT / "runs/crop_model/c1_osnet_256/weights/best.pt"))
    a = ap.parse_args()
    jr = rows()
    data = {}
    for sp in ("select", "test"):
        rs = [r for r in jr if r["split"] == sp]
        z = embed(rs, a.weights, sp)
        z["rows"] = rs
        T = defaultdict(list)
        for k, r in enumerate(rs):
            T[r["seq"], r["track"]].append(k)
        gt = {t: (str(rs[ks[0]]["gt"]) if rs[ks[0]]["gt"] not in (None, "", "None") else None) for t, ks in T.items()}
        data[sp] = (T, z, gt)
    grids = {
        "vote": [(k, th, mg) for k in ("none",) for th in (0.0, 0.3, 0.5, 0.7, 0.9) for mg in (0.0, 0.3, 0.5, 0.7)],
        "weighted": [(k, th, mg) for k in ("height", "legibility", "shown", "legibility*shown")
                     for th in (0.0, 0.3, 0.5, 0.7, 0.9) for mg in (0.0, 0.3, 0.5, 0.7)],
        "pooled": [(k, th, mg) for k in ("none", "height", "legibility", "shown", "legibility*shown")
                   for th in (0.0, 0.1, 0.3, 0.5, 0.7) for mg in (0.5, 1.0, 2.0, 4.0, 99.0)],
    }
    T, z, gt = data["test"]
    L = ["# Jersey from more of the track: crop model c1_osnet_256 on GSR boxes and tracks, every 5th frame", "",
         f"Test: {len(T)} tracks, {sum(1 for v in gt.values() if v)} with a number. Settings chosen on select for track F1.", "",
         "| method | readability weight | crop floor | abstain | select F1 | test F1 | test precision | test recall |",
         "|---|---|---|---|---|---|---|---|"]
    L.append("| today (vote, thr 0.5, no abstain) | - | 0.5 | - | {:.1%} | {:.1%} | {:.1%} | {:.1%} |".format(
        f1(data["select"][0], data["select"][2], decide(*data["select"][:2], "vote", "none", 0.5, 0.0))[0],
        *f1(T, gt, decide(T, z, "vote", "none", 0.5, 0.0))))
    for meth, grid in grids.items():
        kinds = sorted({g[0] for g in grid}, key=[g[0] for g in grid].index)
        for kind in kinds:
            S = data["select"]
            best = max((g for g in grid if g[0] == kind), key=lambda g: f1(S[0], S[2], decide(S[0], S[1], meth, *g))[0])
            fs = f1(S[0], S[2], decide(S[0], S[1], meth, *best))[0]
            ft = f1(T, gt, decide(T, z, meth, *best))
            L.append(f"| {meth} | {kind} | {best[1]} | {best[2]} | {fs:.1%} | **{ft[0]:.1%}** | {ft[1]:.1%} | {ft[2]:.1%} |")
            print(L[-1], flush=True)
    md = "\n".join(L)
    print(md)
    (OUT / "report.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
