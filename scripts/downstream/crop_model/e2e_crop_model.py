"""
e2e_crop_model.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 4.5: the crop model end to end, on variant C's real
detections and tracks (gshota_live.py --save_records; 1920 student + T2 ball), GS-HOTA with the jersey scored
(official) and ignored.

  embed   run the model on every athlete box (every --every th frame) of each select / test sequence, cut from the
          frames on disk as build_crops.py cuts (5% margin, 256x128). Caches role / digit probabilities and the
          team embedding per record: <out>/<weights tag>/<split>/<seq>.npz.
  score   per track: role = argmax of the mean role probabilities; team = per clip KMeans(2) on the player
          embeddings of the first 250 frames (what live has), each track to the nearer centroid by its mean
          embedding, sides named by mean pitch x in that window (today's rule); goalkeepers take the side of the
          half they stand in; jersey = confidence vote of per-crop numbers (p = p_tens * p_units) above `thr`,
          kept when the summed confidence >= `min_votes`. Settings chosen on select by jersey-scored GS-HOTA,
          frozen for test. Also crop-model roles / teams with EasyOCR jerseys and colour roles with crop jerseys,
          to see where the gain comes from.

    python scripts/downstream/crop_model/e2e_crop_model.py embed --weights runs/crop_model/c1_osnet_256/weights/best.pt
    python scripts/downstream/crop_model/e2e_crop_model.py score --weights runs/crop_model/c1_osnet_256/weights/best.pt
"""

from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import pickle
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
OUT = ROOT / "data" / "outputs" / "downstream" / "crop_model" / "e2e"
P3D = ROOT / "data" / "outputs" / "pipeline_improvement_1" / "phase3d"
REC = {"select": P3D / "records_select" / "C_student_t2ball", "test": P3D / "records_test" / "C_student_t2ball"}
ROLES = ("player", "goalkeeper", "referee", "other")
FIT = 250
THRS = (0.3, 0.5, 0.7)
MIN_VOTES = (0.0, 1.0)


def tag_of(weights: Path) -> str:
    return weights.parent.parent.name + "_" + weights.stem


def embed(a) -> None:
    import torch
    import train_crop_model as tcm
    device = torch.device("cuda")
    model = tcm.CropModel(pretrained=False).to(device).eval()
    ck = torch.load(a.weights, map_location=device)
    model.load_state_dict(ck["model"])
    Hs, Ws = ck.get("size", (tcm.H, tcm.W))
    for split in ("select", "test"):
        for seqdir in sorted(REC[split].iterdir()):
            dst = OUT / tag_of(a.weights) / split / f"{seqdir.name}.npz"
            if dst.exists() or not (seqdir / "records.pkl").exists():
                continue
            recs = pickle.loads((seqdir / "records.pkl").read_bytes())["records"]
            labels = json.loads((ROOT / "data" / "gsr" / "valid" / seqdir.name / "Labels-GameState.json").read_text())
            files = {int(im["image_id"]): im["file_name"] for im in labels["images"]}
            idx = [i for i, r in enumerate(recs) if r["kind"] == "athlete" and r["pos"] % a.every == 0]
            by_img = defaultdict(list)
            for i in idx:
                by_img[int(recs[i]["image_id"])].append(i)
            xs, order = [], []
            role, d1, d2, emb = [], [], [], []

            def flush():
                if not xs:
                    return
                x = torch.from_numpy(np.stack(xs)).to(device)
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    o = model(x)
                role.append(o["role"].float().softmax(1).cpu().numpy())
                d1.append(o["d1"].float().softmax(1).cpu().numpy())
                d2.append(o["d2"].float().softmax(1).cpu().numpy())
                emb.append(o["emb"].float().cpu().numpy())
                xs.clear()

            for iid, ii in sorted(by_img.items()):
                img = cv2.imread(str(ROOT / "data" / "gsr" / "valid" / seqdir.name / "img1" / files[iid]))
                Hh, Ww = img.shape[:2]
                for i in ii:
                    x, y, w, h = recs[i]["ltwh"]
                    x0, y0 = int(max(0, x - 0.05 * w)), int(max(0, y - 0.05 * h))
                    x1, y1 = int(min(Ww, x + 1.05 * w)), int(min(Hh, y + 1.05 * h))
                    if x1 - x0 < 4 or y1 - y0 < 8:
                        continue
                    c = img[y0:y1, x0:x1, ::-1].astype(np.float32) / 255.0
                    c = cv2.resize(c, (Ws, Hs), interpolation=cv2.INTER_LINEAR)
                    xs.append(((c - tcm.MEAN) / tcm.STD).transpose(2, 0, 1).astype(np.float32))
                    order.append(i)
                    if len(xs) >= 256:
                        flush()
            flush()
            dst.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dst, idx=np.array(order), role=np.concatenate(role), d1=np.concatenate(d1),
                                d2=np.concatenate(d2), emb=np.concatenate(emb).astype(np.float16))
            print(f"  {split} {seqdir.name}: {len(order)} crops", flush=True)


# ----------------------------------------------------------------------------------------------------------------

def crop_roles_teams(recs, z, side_mode="fit"):
    """Per track role / team from the crop model. Mutates recs (role, team). side_mode: name sides by mean x of
    the fit window (\"fit\", what live has at frame 250) or of the whole clip (\"whole\", batch)."""
    from sklearn.cluster import KMeans
    pos_of = {int(i): k for k, i in enumerate(z["idx"])}
    tracks = defaultdict(list)
    for i, r in enumerate(recs):
        if r["kind"] == "athlete":
            tracks[r["track_id"]].append(i)
    role_of, emb_of = {}, {}
    for t, ii in tracks.items():
        ks = [pos_of[i] for i in ii if i in pos_of]
        if ks:
            role_of[t] = ROLES[int(np.argmax(z["role"][ks].mean(0)))]
            e = z["emb"][ks].astype(np.float32).mean(0)
            emb_of[t] = e / (np.linalg.norm(e) + 1e-9)
        else:
            role_of[t] = "player"
    fit_k = [pos_of[i] for i, r in enumerate(recs) if i in pos_of and r["pos"] < FIT
             and role_of.get(r["track_id"]) == "player"]
    side = {}
    if len(fit_k) >= 4:
        E = z["emb"][fit_k].astype(np.float32)
        km = KMeans(2, n_init=10, random_state=0).fit(E)
        C = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
        inv = {k: i for i, k in pos_of.items()}
        xs = defaultdict(list)
        for k, lab in zip(fit_k, km.labels_):
            p = recs[inv[k]]["pitch"]
            if p:
                xs[lab].append(p["x_bottom_middle"])
        if side_mode in ("whole", "max_margin"):  # every player track, all frames, by its nearest centroid
            wx = defaultdict(list)
            for t, ii in tracks.items():
                if role_of.get(t) == "player" and t in emb_of:
                    c = int(np.argmax(C @ emb_of[t]))
                    wx[c] += [recs[i]["pitch"]["x_bottom_middle"] for i in ii if recs[i]["pitch"]]
            if side_mode == "whole":
                xs = wx
            else:                                 # the window whose two team means are further apart decides
                gap = lambda d: abs(np.mean(d[1]) - np.mean(d[0])) if d[0] and d[1] else 0.0  # noqa: E731
                xs = wx if gap(wx) > gap(xs) else xs
        mx = {c: np.mean(xs[c]) if xs[c] else 0.0 for c in (0, 1)}
        side = {0: "left", 1: "right"} if mx[0] <= mx[1] else {0: "right", 1: "left"}
    for t, ii in tracks.items():
        role, team = role_of[t], None
        if role == "player" and side and t in emb_of:
            team = side[int(np.argmax(C @ emb_of[t]))]
        elif role == "goalkeeper":
            xs_ = [recs[i]["pitch"]["x_bottom_middle"] for i in ii if recs[i]["pitch"]]
            team = ("left" if np.mean(xs_) < 0 else "right") if xs_ else None
        for i in ii:
            recs[i]["role"], recs[i]["team"] = role, team
    for r in recs:
        if r["kind"] == "ball":
            r["role"], r["team"], r["jersey_number"] = "ball", None, None


def crop_jersey_votes(recs, z):
    """{track: [(number str, conf)]} from the digit heads, one entry per crop."""
    out = defaultdict(list)
    p1, p2 = z["d1"], z["d2"]
    a1, a2 = p1.argmax(1), p2.argmax(1)
    conf = p1.max(1) * p2.max(1)
    for k, i in enumerate(z["idx"]):
        if a2[k] == 10:
            continue
        num = str(a2[k]) if a1[k] == 10 else (f"{a1[k]}{a2[k]}" if a1[k] != 0 else None)
        if num is None:
            continue
        out[recs[int(i)]["track_id"]].append((num, float(conf[k])))
    return out


def apply_jersey(recs, votes, thr, min_votes):
    best = {}
    for t, vs in votes.items():
        tally = defaultdict(float)
        for n, c in vs:
            if c >= thr:
                tally[n] += c
        if tally:
            n, s = max(tally.items(), key=lambda kv: kv[1])
            if s >= min_votes:
                best[t] = n
    for r in recs:
        if r["kind"] == "athlete":
            r["jersey_number"] = best.get(r["track_id"]) if r["role"] in ("player", "goalkeeper") else None


def merge_tracks(recs, max_gap=250, vmax=10.0, slack=5.0, need_jersey=True):
    """Join a track that ends to one that starts later when both have the same role (player / goalkeeper), team
    and jersey (both known), they never overlap, and the pitch distance from the end of one to the start of the
    other is reachable: <= vmax m/s * gap / 25 fps + slack. Greedy, shortest gap first. Mutates track_id."""
    info = {}
    for r in recs:
        if r["kind"] != "athlete" or r["role"] not in ("player", "goalkeeper"):
            continue
        t = r["track_id"]
        i = info.setdefault(t, {"first": r["pos"], "last": r["pos"], "p0": None, "p1": None, "role": r["role"],
                                "team": r["team"], "jersey": r.get("jersey_number")})
        if r["pos"] <= i["first"]:
            i["first"] = r["pos"]
            i["p0"] = r["pitch"] or i["p0"]
        if r["pos"] >= i["last"]:
            i["last"] = r["pos"]
            i["p1"] = r["pitch"] or i["p1"]
    cands = []
    ts = list(info)
    for a in ts:
        A = info[a]
        if need_jersey and not A["jersey"]:
            continue
        for b in ts:
            B = info[b]
            gap = B["first"] - A["last"]
            if a == b or gap <= 0 or gap > max_gap or (A["role"], A["team"], A["jersey"]) != (B["role"], B["team"], B["jersey"]):
                continue
            if A["p1"] and B["p0"]:
                d = np.hypot(A["p1"]["x_bottom_middle"] - B["p0"]["x_bottom_middle"],
                             A["p1"]["y_bottom_middle"] - B["p0"]["y_bottom_middle"])
                if d > vmax * gap / 25.0 + slack:
                    continue
            cands.append((gap, a, b))
    parent = {}

    def root(t):
        while t in parent:
            t = parent[t]
        return t

    used_head, used_tail = set(), set()
    for gap, a, b in sorted(cands, key=lambda c: c[0]):
        if a in used_tail or b in used_head:
            continue
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        # the merged chain must not overlap in time with b
        parent[rb] = ra
        used_tail.add(a)
        used_head.add(b)
    for r in recs:
        if r["kind"] == "athlete" and r["track_id"] in parent:
            r["track_id"] = root(r["track_id"])
    return len(parent)


def filter_records(recs, min_len=20, margin_x=10.0, margin_y=5.0):
    """The winner's post-filter (write_json_file_team.py): drop role `other`, player / referee tracks with fewer
    than min_len boxes, and boxes whose pitch position is beyond the pitch by more than the margins."""
    n = defaultdict(int)
    for r in recs:
        if r["kind"] == "athlete":
            n[r["track_id"]] += 1
    out = []
    for r in recs:
        if r["kind"] == "athlete":
            if r["role"] == "other" or (r["role"] in ("player", "referee") and n[r["track_id"]] < min_len):
                continue
            p = r["pitch"]
            if p and (abs(p["x_bottom_middle"]) > 52.5 + margin_x or abs(p["y_bottom_middle"]) > 34 + margin_y):
                continue
        out.append(r)
    return out


def easyocr_votes(seq, recs):
    p = ROOT / "data" / "outputs" / "downstream" / "jersey_baseline" / "ocr" / f"{seq}.json"
    out = defaultdict(list)
    if p.exists():
        for i, (n, c) in json.loads(p.read_text()).items():
            out[recs[int(i)]["track_id"]].append((n, float(c)))
    return out


def score_job(job):
    import rescore_roles as rr
    split, seq, tag = job
    d = pickle.loads((REC[split] / seq / "records.pkl").read_bytes())
    z = dict(np.load(OUT / tag / split / f"{seq}.npz"))
    cfg_roles = rr.yaml.safe_load((ROOT / "gsr_pipeline" / "configs" / "default.yaml").read_text())["athlete_roles"]
    gt_dir = ROOT / "data" / "gsr" / "valid" / seq
    res = {}

    def run(name, base, votes, thr, mv, ignored=None, merge=None, filt=None):
        recs = [dict(r) for r in base]
        apply_jersey(recs, votes, thr, mv)
        if merge is not None:
            res.setdefault("_merged", {})[name] = merge_tracks(recs, **merge)
            ignored = None
        if filt is not None:
            recs = filter_records(recs, **filt)
            ignored = None
        p = OUT / tag / "preds" / split / name / seq / "predictions.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        rr.gl.pbe.write_predictions(recs, d["metadata"], p)
        with contextlib.redirect_stdout(io.StringIO()):
            sc = rr.gl.pbe.score_gshota(gt_dir, p, use_jersey=True)["with_ball"]
            ig = ignored or rr.gl.pbe.score_gshota(gt_dir, p, use_jersey=False)["with_ball"]
        res[name] = {"scored": sc, "ignored": ig}
        return ig

    crop = [dict(r) for r in d["records"]]
    crop_roles_teams(crop, z)
    whole = [dict(r) for r in d["records"]]
    crop_roles_teams(whole, z, "whole")
    mm = [dict(r) for r in d["records"]]
    crop_roles_teams(mm, z, "max_margin")
    colour = [dict(r) for r in d["records"]]
    rr.roles(colour, cfg_roles, rr.CONFIGS["count R2 + L0 + track"])
    cv, ov = crop_jersey_votes(crop, z), easyocr_votes(seq, d["records"])
    ig_crop = run("crop_roles_easyocr", crop, ov, 0.0, 0.0)
    ig_col = run("colour_easyocr", colour, ov, 0.0, 0.0)
    ig_whole = run("cropwhole_easyocr", whole, ov, 0.0, 0.0)
    ig_mm = run("cropmm_easyocr", mm, ov, 0.0, 0.0)
    for thr, mv in itertools.product(THRS, MIN_VOTES):           # jersey-ignored score does not depend on the vote
        run(f"crop_all_thr{thr}_mv{mv}", crop, cv, thr, mv, ig_crop)
        run(f"colour_cropjersey_thr{thr}_mv{mv}", colour, cv, thr, mv, ig_col)
        run(f"cropwhole_all_thr{thr}_mv{mv}", whole, cv, thr, mv, ig_whole)
        run(f"cropmm_all_thr{thr}_mv{mv}", mm, cv, thr, mv, ig_mm)
    for thr, mv in ((0.5, 0.0), (0.5, 1.0)):
        for g in (100, 250, 750):
            run(f"cropmerge_g{g}_thr{thr}_mv{mv}", crop, cv, thr, mv, merge=dict(max_gap=g))
            run(f"cropmmmerge_g{g}_thr{thr}_mv{mv}", mm, cv, thr, mv, merge=dict(max_gap=g))
    for L in (5, 10, 20, 40):
        for g in (None, 250):
            run(f"cropmmfilt_L{L}_g{g}", mm, cv, 0.5, 0.0, merge=dict(max_gap=g) if g else None,
                filt=dict(min_len=L))
    return split, seq, res


def score(a) -> None:
    tag = tag_of(a.weights)
    jobs = [(sp, p.stem, tag) for sp in ("select", "test") for p in sorted((OUT / tag / sp).glob("*.npz"))]
    with Pool(a.procs) as pool:
        out = pool.map(score_job, jobs)
    by = defaultdict(dict)
    for sp, s, r in out:
        by[sp][s] = r
    m = lambda sp, n, k="scored", f="gs_hota", ss=None: float(np.mean([by[sp][s][n][k][f] for s in (ss or by[sp])]))  # noqa: E731
    names = list(next(iter(by["select"].values())))
    fams = {"crop model: roles + teams + jersey": "crop_all_",
            "crop model, sides from the whole clip (batch)": "cropwhole_all_",
            "crop model + track merge on team / jersey (batch)": "cropmerge_",
            "crop model, sides by the larger-margin window (batch)": "cropmm_all_",
            "crop model, larger-margin sides + track merge (batch)": "cropmmmerge_",
            "crop model, larger-margin sides, (merge), short-track / off-pitch filter (batch)": "cropmmfilt_", "colour roles (step 2) + crop jersey": "colour_cropjersey_"}
    chosen = {f: max([n for n in names if n.startswith(p)], key=lambda n: m("select", n)) for f, p in fams.items()}
    rows = list(chosen.items()) + [("crop roles + EasyOCR jersey", "crop_roles_easyocr"),
                                   ("colour roles (step 2) + EasyOCR jersey", "colour_easyocr")]
    nl = [s for s in by["test"] if s != "SNGS-050"]
    L = [f"# Crop model end to end: `{a.weights}`", "",
         f"Variant C detections and tracks; {len(by['select'])} select / {len(by['test'])} test sequences; GS-HOTA with "
         "ball. Jersey vote settings chosen on select (jersey scored), frozen for test.", "",
         "| system | setting | select scored | test scored (official) | test DetA | test AssA | test w/o SNGS-050 | "
         "test jersey ignored |", "|---|---|---|---|---|---|---|---|"]
    for lab, n in rows:
        L.append(f"| {lab} | `{n}` | {m('select', n):.2%} | **{m('test', n):.2%}** | {m('test', n, f='det_a'):.2%} | "
                 f"{m('test', n, f='ass_a'):.2%} | {m('test', n, ss=nl):.2%} | {m('test', n, 'ignored'):.2%} |")
    L += ["", "Baselines (test, official): today 31.58%; step-2 colour roles + EasyOCR 32.15%; no jersey 25.03%; "
          "perfect role + team + jersey per track 65.41%.", "", "| test seq | " + " | ".join(lab for lab, _ in rows) + " |",
          "|---|" + "---|" * len(rows)]
    for s in sorted(by["test"]):
        L.append(f"| {s} | " + " | ".join(f"{by['test'][s][n]['scored']['gs_hota']:.2%}" for _, n in rows) + " |")
    md = "\n".join(L) + "\n"
    print(md)
    (OUT / tag / "report.md").write_text(md, encoding="utf-8")
    (OUT / tag / "results.json").write_text(json.dumps({"chosen": chosen, "by": by}, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["embed", "score"])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    embed(a) if a.step == "embed" else score(a)


if __name__ == "__main__":
    main()
