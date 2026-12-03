"""
jersey_baseline.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 4.1 (= step 3's measurement): today's jersey OCR
(gsr_pipeline/jersey.py EasyOCRJerseyDetector, unchanged) under the official GS-HOTA, jersey scored.

On variant C's saved records (gshota_live.py --save_records; 1920 student + T2 ball): OCR on every athlete box of
every Nth frame (path_b_eval.py's --jersey_every, default 5), read from the frames on disk. Roles / teams from
rescore_roles.py (today and the step-2 config), jersey per track = the highest summed OCR confidence (path_b_eval's
vote), only on player / goalkeeper tracks. Scores GS-HOTA with the jersey ignored and scored, plus jersey accuracy
of matched tracks. OCR results are cached per sequence (ocr/<seq>.json), so the role configs reuse them.

    python scripts/downstream/jersey_baseline.py --gpu
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import rescore_roles as rr  # noqa: E402

OUT = ROOT / "data" / "outputs" / "downstream" / "jersey_baseline"
ROLE_CFGS = ("today", "count R2 + L0 + track")


def ocr_sequence(seq: str, split: str, recs: list, jersey, every: int) -> dict:
    """{record index: (number, conf)} for athlete records on every `every`th frame."""
    cache = OUT / "ocr" / f"{seq}.json"
    if cache.exists():
        return {int(k): tuple(v) for k, v in json.loads(cache.read_text()).items()}
    labels = json.loads((ROOT / "data" / "gsr" / "valid" / seq / "Labels-GameState.json").read_text())
    files = {int(im["image_id"]): im["file_name"] for im in labels["images"]}
    by_frame = defaultdict(list)
    for i, r in enumerate(recs):
        if r["kind"] == "athlete" and r["pos"] % every == 0:
            by_frame[r["image_id"]].append(i)
    out = {}
    for iid, idx in sorted(by_frame.items()):
        img = cv2.imread(str(ROOT / "data" / "gsr" / "valid" / seq / "img1" / files[int(iid)]))
        df = pd.DataFrame({"bbox_ltwh": [recs[i]["ltwh"] for i in idx], "role_detection": "player"})
        df = jersey.process_frame(img, df)
        for i, (_, row) in zip(idx, df.iterrows()):
            if row["jersey_number_detection"]:
                out[i] = (str(row["jersey_number_detection"]), float(row["jersey_number_confidence"]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def vote_jersey(recs: list, ocr: dict) -> None:
    votes = defaultdict(lambda: defaultdict(float))
    for i, (n, c) in ocr.items():
        votes[recs[i]["track_id"]][n] += c
    for r in recs:
        if r["kind"] == "athlete" and r["role"] in ("player", "goalkeeper") and votes.get(r["track_id"]):
            r["jersey_number"] = max(votes[r["track_id"]].items(), key=lambda kv: kv[1])[0]
        elif r["kind"] == "athlete":
            r["jersey_number"] = None


def jersey_accuracy(seq: str, pred_path: Path) -> dict:
    """Over GT player / goalkeeper boxes with a jersey matched (<= 5 m) to a prediction: share with the right
    number, share with any number predicted."""
    sys.path.insert(0, str(ROOT / "scripts" / "pipeline_improvement_1" / "phase3d"))
    import diagnose_identity_loss as dil
    from gsr_pipeline.evaluate import load_gt, load_preds
    gt, pr = load_gt(ROOT / "data" / "gsr" / "valid" / seq / "Labels-GameState.json"), load_preds(pred_path)
    gt["nid"], pr["nid"] = gt["image_id"].map(dil.nid), pr["image_id"].map(dil.nid)
    m = dil.match(gt, pr)
    g, p = gt.loc[list(m.values())].reset_index(drop=True), pr.loc[list(m)].reset_index(drop=True)
    k = g["jersey"].notna() & g["role"].isin(["player", "goalkeeper"])
    gj, pj = g.loc[k, "jersey"].astype(str), p.loc[k, "jersey"]
    return {"boxes": int(k.sum()), "right": float((gj.values == pj.astype(str).values).mean()) if k.any() else 0.0,
            "predicted": float(pj.notna().mean()) if k.any() else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--split", default="test", choices=["test", "select"])
    a = ap.parse_args()
    from gsr_pipeline.jersey import EasyOCRJerseyDetector
    cfg = yaml.safe_load((ROOT / "gsr_pipeline" / "configs" / "default.yaml").read_text())
    jersey = EasyOCRJerseyDetector(**{**cfg.get("jersey", {}), "gpu": a.gpu})
    seqs = sorted(p.name for p in rr.REC[a.split].iterdir() if (p / "records.pkl").exists())
    res, t0 = {}, time.time()
    for k, seq in enumerate(seqs, 1):
        d = pickle.loads((rr.REC[a.split] / seq / "records.pkl").read_bytes())
        ocr = ocr_sequence(seq, a.split, d["records"], jersey, a.every)
        res[seq] = {"ocr_reads": len(ocr)}
        for name in ROLE_CFGS:
            recs = [dict(r) for r in d["records"]]
            rr.roles(recs, cfg["athlete_roles"], rr.CONFIGS[name])
            vote_jersey(recs, ocr)
            p = OUT / a.split / name.replace(" ", "_").replace("+", "") / seq / "predictions.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            rr.gl.pbe.write_predictions(recs, d["metadata"], p)
            with contextlib.redirect_stdout(io.StringIO()):
                ign = rr.gl.pbe.score_gshota(ROOT / "data" / "gsr" / "valid" / seq, p, use_jersey=False)["with_ball"]
                sco = rr.gl.pbe.score_gshota(ROOT / "data" / "gsr" / "valid" / seq, p, use_jersey=True)["with_ball"]
            res[seq][name] = {"ignored": ign, "scored": sco, "jersey": jersey_accuracy(seq, p)}
        print(f"[{k}/{len(seqs)}] {seq}: {len(ocr)} reads; " + "; ".join(
            f"{n}: {res[seq][n]['ignored']['gs_hota']:.2%} / scored {res[seq][n]['scored']['gs_hota']:.2%}, "
            f"jersey right {res[seq][n]['jersey']['right']:.1%}" for n in ROLE_CFGS) + f" ({time.time() - t0:.0f} s)",
              flush=True)
    m = lambda n, k, f="gs_hota", ss=None: float(np.mean([res[s][n][k][f] for s in (ss or seqs)]))  # noqa: E731
    nl = [s for s in seqs if s != "SNGS-050"]
    L = [f"# Jersey baseline: EasyOCR under official GS-HOTA ({a.split}, {len(seqs)} seqs)", "",
         f"Variant C detections and tracks; OCR every {a.every}th frame, per-track confidence vote. Jersey accuracy: "
         "GT player / goalkeeper boxes with a jersey, matched within 5 m.", "",
         "| roles | GS-HOTA, jersey ignored | GS-HOTA, jersey scored (official) | DetA scored | AssA scored | "
         "scored w/o SNGS-050 | jersey right | jersey predicted |", "|---|---|---|---|---|---|---|---|"]
    for n in ROLE_CFGS:
        jr = np.mean([res[s][n]["jersey"]["right"] for s in seqs])
        jp = np.mean([res[s][n]["jersey"]["predicted"] for s in seqs])
        L.append(f"| {n} | {m(n, 'ignored'):.2%} | **{m(n, 'scored'):.2%}** | {m(n, 'scored', 'det_a'):.2%} | "
                 f"{m(n, 'scored', 'ass_a'):.2%} | {m(n, 'scored', ss=nl):.2%} | {jr:.1%} | {jp:.1%} |")
    L += ["", "Reference (no OCR, jersey scored): today 25.03%; perfect jersey per track 65.41% "
          "(diagnose_identity_loss.py).", "", "| seq | reads | " + " | ".join(f"{n} scored" for n in ROLE_CFGS) +
          " | jersey right |", "|---|---|" + "---|" * len(ROLE_CFGS) + "---|"]
    for s in seqs:
        L.append(f"| {s} | {res[s]['ocr_reads']} | " + " | ".join(f"{res[s][n]['scored']['gs_hota']:.2%}"
                                                                     for n in ROLE_CFGS) +
                 f" | {res[s][ROLE_CFGS[-1]]['jersey']['right']:.1%} |")
    md = "\n".join(L) + "\n"
    print(md)
    (OUT / f"report_{a.split}.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
