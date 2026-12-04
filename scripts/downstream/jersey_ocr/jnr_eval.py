"""
jnr_eval.py -- Grad (CVPRW 2025) single-stage uncertainty-aware jersey model (ViT-B/8, SoccerNet checkpoint; code
github.com/lukaszgrad/uncertainty-jnr, LICENSE file CC BY-NC-SA 4.0; in G:/Sabih/ext/uncertainty-jnr) on the same GSR crops as
eval_gsr.py, compared with the Koshkina readers there (reads.pkl), alone and combined.

Per crop: the whole GSR box (the model drops the top 1/6 and bottom 1/3 itself), 224 x 224 cubic, (x / 127.5) - 1. Output: 100 number
probabilities (Dirichlet) and an uncertainty 100 / S (high = no readable number). Then the same track-majority filter as eval_gsr.py,
settings searched on select for each target precision and frozen for test.

    python scripts/downstream/jersey_ocr/jnr_eval.py
"""
import importlib.util
import itertools
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, "G:/Sabih/ext/pylib")                       # timm 0.9.5
REPO = Path("G:/Sabih/ext/uncertainty-jnr")
CKPT = REPO / "models/base8_best_checkpoint.pt"
OUT = ROOT / "data/outputs/downstream/jersey_ocr"
EVERY = 5


def load_model(device="cuda"):
    spec = importlib.util.spec_from_file_location("jnr_model", REPO / "src/uncertainty_jnr/model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.TimmOCRModel("vit_base_patch8_224.augreg2_in21k_ft_in1k", pretrained=False, classifier_type="tied_digit_aware",
                         embedding_type="multiplicative", per_digit_bias=False, uncertainty_head="dirichlet")
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)["model_state_dict"]
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not [k for k in missing if not k.startswith(("size_embed",))], missing
    return m.to(device).eval()


def prep(frame_bgr, box):
    x, y, w, h = box
    l, t, r, b = int(max(0, x)), int(max(0, y)), int(min(frame_bgr.shape[1], x + w)), int(min(frame_bgr.shape[0], y + h))
    if r - l < 4 or b - t < 8:
        return None
    c = cv2.cvtColor(frame_bgr[t:b, l:r], cv2.COLOR_BGR2RGB)
    hh = c.shape[0]
    c = c[hh // 6: hh - hh // 3]
    c = cv2.resize(c, (224, 224), interpolation=cv2.INTER_CUBIC)
    return torch.from_numpy(c.transpose(2, 0, 1).copy()).float() / 127.5 - 1.0


def collect():
    dst = OUT / "jnr_reads.pkl"
    if dst.exists():
        return pickle.loads(dst.read_bytes())
    import calib_replay as cr
    m = load_model()
    rows = []
    for split, seqs in (("select", cr.SELECT), ("test", cr.TEST)):
        for s in seqs:
            L = json.loads((ROOT / "data/gsr/valid" / s / "Labels-GameState.json").read_text())
            files = {i["image_id"]: i["file_name"] for i in L["images"]}
            by = defaultdict(list)
            for an in L["annotations"]:
                if (an.get("attributes") or {}).get("role") in ("player", "goalkeeper"):
                    by[an["image_id"]].append(an)
            batch, meta = [], []
            for iid in sorted(by)[::EVERY]:
                im = cv2.imread(str(ROOT / "data/gsr/valid" / s / "img1" / files[iid]))
                for an in by[iid]:
                    b = an["bbox_image"]
                    x = prep(im, (b["x"], b["y"], b["w"], b["h"]))
                    if x is not None:
                        batch.append(x)
                        meta.append(dict(split=split, seq=s, iid=iid, track=an["track_id"], gt=an["attributes"]["jersey"], h=b["h"]))
            for i in range(0, len(batch), 128):
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    o = m(torch.stack(batch[i:i + 128]).cuda())
                p, n = o.number_probs.float().max(1)
                for r, pi, ni, u in zip(meta[i:i + 128], p.tolist(), n.tolist(), o.uncertainty.float().reshape(-1).tolist()):
                    r.update(num=str(ni), p=pi, unc=u)
            rows += meta
            print(split, s, len(rows), flush=True)
    dst.write_bytes(pickle.dumps(rows))
    return rows


def track_filter(rows, ok, read, share, votes):
    """Keep crops whose read agrees with their track's majority among `ok` crops; precision vs GSR, crops, tracks."""
    T = defaultdict(list)
    for r in rows:
        if ok(r) and read(r):
            T[r["seq"], r["track"]].append(r)
    lab = []
    for v in T.values():
        c = Counter(read(r) for r in v)
        n, k = c.most_common(1)[0]
        if k >= votes and k / len(v) >= share:
            lab += [(r, n) for r in v if read(r) == n]
    kn = [(r, n) for r, n in lab if r["gt"]]
    return sum(n == str(r["gt"]) for r, n in kn) / max(1, len(kn)), len(lab), len({(r["seq"], r["track"]) for r, _ in lab})


def main():
    jr = collect()
    kos = {(r["seq"], r["iid"], r["track"]): r for r in pickle.loads((OUT / "reads.pkl").read_bytes())}
    for r in jr:
        k = kos.get((r["seq"], r["iid"], r["track"]))
        r["leg"] = k["leg"] if k else 0.0
        kr = (k or {}).get("read", {}).get("pose|t15-50")
        r["kos"] = kr[0] if kr and kr[0] else None
        r["kos_c"] = kr[1] if kr else 0.0
    sp = {s: [r for r in jr if r["split"] == s] for s in ("select", "test")}
    L = [f"# Jersey readers on GSR: Grad single-stage (ViT-B/8) vs Koshkina, {len(jr)} crops (every {EVERY}th frame)", ""]
    t = [r for r in sp["test"] if r["gt"]]
    for th in (0.3, 0.5, 0.8):
        g = [r for r in t if r["unc"] <= th]
        L.append(f"- per crop, test, uncertainty <= {th}: {len(g)} crops ({len(g) / len(t):.1%} of numbered), "
                 f"{np.mean([r['num'] == str(r['gt']) for r in g]):.1%} right")
    g = [r for r in t if r["leg"] >= 0.5 and r["kos"]]
    L.append(f"- per crop, test, Koshkina (legibility >= 0.5, pose crop): {len(g)} crops, {np.mean([r['kos'] == str(r['gt']) for r in g]):.1%} right")
    L += ["", "Track-majority filter, settings searched on select (most crops at the select target), frozen for test:", "",
          "| reader | select target | setting | test precision | test crops | tracks (of 248) |", "|---|---|---|---|---|---|"]
    readers = {
        "Grad": (lambda r, u: r["unc"] <= u, lambda r: r["num"], (0.2, 0.3, 0.5, 0.8)),
        "Koshkina (pose)": (lambda r, u: r["leg"] >= u, lambda r: r["kos"], (0.5, 0.7, 0.9)),
        "both agree": (lambda r, u: r["unc"] <= u and r["leg"] >= 0.3, lambda r: r["num"] if r["num"] == r["kos"] else None,
                       (0.3, 0.5, 0.8)),
    }
    for name, (ok, read, ths) in readers.items():
        for tgt in (0.98, 0.995):
            best = None
            for u, sh, v in itertools.product(ths, (0.5, 0.6, 0.7, 0.8), (2, 3, 5)):
                p, n, _ = track_filter(sp["select"], lambda r: ok(r, u), read, sh, v)
                if p >= tgt and (best is None or n > best[1]):
                    best = ((u, sh, v), n)
            if best is None:
                L.append(f"| {name} | {tgt:.1%} | none reaches it | | | |")
                continue
            u, sh, v = best[0]
            p, n, k = track_filter(sp["test"], lambda r: ok(r, u), read, sh, v)
            L.append(f"| {name} | {tgt:.1%} | thr {u}, majority {sh}, votes {v} | **{p:.1%}** | {n} ({n / len(sp['test']):.1%}) | {k} |")
    md = "\n".join(L)
    print(md)
    (OUT / "jnr_report.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "scripts/downstream/calibration"))
    main()
