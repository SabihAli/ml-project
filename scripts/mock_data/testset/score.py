"""
score.py -- [CPU] hand-checked labels (annotate.py) -> GSR ground truth, and a compiled match dataset scored against it.

Frames used: marked done. "wide" frames count for boxes, roles, clubs, jerseys and coverage; of those, frames whose pitch lines
were marked good (pipeline or manual calibration) also count for GS-HOTA. Sides: per half, the club whose labelled players
stand at the lower mean pitch x is `left`. Persons without a number or player id get their own track (reported).

    python scripts/mock_data/testset/score.py --root data/mock_testset --pred data/mock_dataset
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/downstream/calibration"))
PG = ("player", "goalkeeper")


def ap(H, x, y):
    q = np.array(H) @ np.array([x, y, 1.0])
    return q[:2] / q[2]


def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return w * h / (a[2] * a[3] + b[2] * b[3] - w * h) if w > 0 and h > 0 else 0.0


def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--root", type=Path, default=Path("data/mock_testset"))
    ap_.add_argument("--pred", type=Path, nargs="+", default=[Path("data/mock_dataset")])
    a = ap_.parse_args()
    import calib_replay as cr
    T = json.loads((a.root / "tasks.json").read_text())
    gt, wide, pos_frames, xs, no_id = {}, set(), set(), defaultdict(list), Counter()
    for ci, t in enumerate(T["tasks"]):
        f = a.root / "labels" / f"{t['clip']}.json"
        if not f.exists():
            continue
        L = json.loads(f.read_text())["frames"]
        pids = {}
        for fr in t["frames"]:
            fl = L.get(fr["image_id"])
            if not fl or not fl.get("done") or fl.get("view") != "wide":
                continue
            wide.add(fr["image_id"])
            H = fl.get("H_manual") or fr["H"]
            good = fl.get("calib") == "good" and H is not None
            if good:
                pos_frames.add(fr["image_id"])
            objs = []
            for o in fl["objects"]:
                x, y, w, h = o["box"]
                pid = (f'{o.get("club") or o["role"]}-{o["pid"]}' if o.get("pid") else          # ids are per club / role
                       (o["club"] + o["jersey"] if o.get("club") and o.get("jersey") else None))
                if o["role"] == "ball":
                    pid = "ball"
                if pid is None:
                    no_id[t["clip"]] += 1
                    pid = f"anon{len(pids)}"
                tid = 100_000 * (ci + 1) + pids.setdefault(pid, len(pids) + 1)          # unique across clips
                p = ap(H, x + w / 2, y + (h / 2 if o["role"] == "ball" else h)) if good else (np.nan, np.nan)
                objs.append(dict(t=tid, r=o["role"], club=o.get("club"), j=o.get("jersey") or None, p=tuple(p), b=(x, y, w, h)))
                if good and o["role"] == "player" and o.get("club"):
                    xs[t["half"], o["club"]].append(p[0])
            gt[fr["image_id"]] = objs
    side = {}
    for h in (1, 2):
        m = {c: np.mean(xs[h, c]) for c in ("BAR", "MCI") if xs[h, c]}
        if len(m) == 2:
            lo = min(m, key=m.get)
            side[h] = {lo: "left", ("MCI" if lo == "BAR" else "BAR"): "right"}
    for iid, objs in gt.items():
        h = next(t["half"] for t in T["tasks"] for f in t["frames"] if f["image_id"] == iid)
        for o in objs:
            o["m"] = side.get(h, {}).get(o["club"]) if o["r"] in PG else None
    print(f"labelled: {len(wide)} wide frames done, {len(pos_frames)} with good pitch lines, {sum(len(v) for v in gt.values())} objects; "
          f"sides {side}; persons without id: {dict(no_id)}")
    for pred in a.pred:
        P = {}
        for t in T["tasks"]:
            d = json.loads((pred / "valid" / t["clip"] / "Labels-GameState.json").read_text())
            ids = {f["image_id"] for f in t["frames"]}
            lab = {im["image_id"]: im["is_labeled"] for im in d["images"]}
            for iid in ids:
                P[iid] = [] if lab.get(iid) else None
            for o in d["annotations"]:
                if o["image_id"] in ids and P.get(o["image_id"]) is not None:
                    b, at, bp = o["bbox_image"], o["attributes"], o["bbox_pitch"]
                    P[o["image_id"]].append(dict(t=o["track_id"], r=at["role"], m=at["team"], j=at["jersey"], pj=o.get("pipeline_jersey"),
                                                 p=(bp["x_bottom_middle"], bp["y_bottom_middle"]), b=(b["x"], b["y"], b["w"], b["h"])))
        c = Counter()
        for iid in wide:
            G, Q = gt[iid], P.get(iid)
            c["frames"] += 1
            c["gt_persons"] += sum(o["r"] != "ball" for o in G)
            c["gt_ball"] += any(o["r"] == "ball" for o in G)
            if Q is None:
                c["frames_unlabelled_by_pipeline"] += 1
                continue
            for kind in ("person", "ball"):
                g = [o for o in G if (o["r"] == "ball") == (kind == "ball")]
                q = [o for o in Q if (o["r"] == "ball") == (kind == "ball")]
                c[f"pred_{kind}"] += len(q)
                if not g or not q:
                    continue
                if kind == "ball":
                    d = np.array([[np.hypot(x["b"][0] + x["b"][2] / 2 - y["b"][0] - y["b"][2] / 2,
                                            x["b"][1] + x["b"][3] / 2 - y["b"][1] - y["b"][3] / 2) for y in q] for x in g])
                    i, j = linear_sum_assignment(d)
                    c["ball_tp"] += int(sum(d[i, j] <= 15))
                    continue
                S = np.array([[iou(x["b"], y["b"]) for y in q] for x in g])
                for i, j in zip(*linear_sum_assignment(-S)):
                    if S[i, j] < .5:
                        continue
                    x, y = g[i], q[j]
                    c["person_tp"] += 1
                    c["role_ok"] += x["r"] == y["r"]
                    if x["r"] in PG and x["m"]:
                        c["team_n"] += 1
                        c["team_ok"] += x["m"] == y["m"]
                    if x["j"]:
                        c["jersey_n"] += 1
                        c["jersey_ok"] += str(x["j"]) == str(y["j"])
                        c["raw_jersey_ok"] += str(x["j"]) == str(y["pj"])
        lab_frames = c["frames"] - c["frames_unlabelled_by_pipeline"]
        r = lambda n, d: f"{c[n] / max(1, c[d]):.1%}"  # noqa: E731
        print(f"\n## {pred}\n"
              f"wide frames the pipeline left unlabelled: {c['frames_unlabelled_by_pipeline']} of {c['frames']}\n"
              f"persons (in frames it labelled): recall {c['person_tp'] / max(1, sum(len([o for o in gt[i] if o['r'] != 'ball']) for i in wide if P.get(i) is not None)):.1%}, "
              f"precision {r('person_tp', 'pred_person')}; ball recall {c['ball_tp'] / max(1, sum(any(o['r'] == 'ball' for o in gt[i]) for i in wide if P.get(i) is not None)):.1%}, "
              f"precision {r('ball_tp', 'pred_ball')}  ({lab_frames} frames)\n"
              f"matched persons: role {r('role_ok', 'person_tp')}, team {r('team_ok', 'team_n')}, jersey {r('jersey_ok', 'jersey_n')} "
              f"(raw crop-model number {r('raw_jersey_ok', 'jersey_n')}, {c['jersey_n']} with a readable number)")
        if pos_frames:
            k = lambda iid: int(iid[-6:]) + 10 ** 6 * int(iid[1:4])  # noqa: E731
            g = {k(i): gt[i] for i in pos_frames}
            q = {k(i): [dict(o, j=o["j"]) for o in (P.get(i) or [])] for i in pos_frames}
            for nm, keep in (("persons", lambda o: o["r"] != "ball"), ("with ball", lambda o: True)):
                v = cr.score({i: [o for o in L if keep(o)] for i, L in g.items()}, {i: [o for o in L if keep(o)] for i, L in q.items()}) * 100
                print(f"GS-HOTA {nm} on {len(pos_frames)} frames (repo scorer rules): {v[0]:.2f} (DetA {v[1]:.2f}, AssA {v[2]:.2f})")


if __name__ == "__main__":
    main()
