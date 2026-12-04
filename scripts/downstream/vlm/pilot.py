"""
pilot.py -- docs/plans/FULL_MATCH_PLAN.md: can Ultralytics VLM (hosted, POST https://api.ultralytics.com/v1/predict) label roles and
jersey numbers? Checked against GSR's labels on frames of the 25 select / test clips. Key: env ULTRALYTICS_API_KEY (user scope).

  roles    one request per frame, prompts ROLE_PROMPTS; VLM boxes matched to GSR boxes (IoU >= 0.5, Hungarian per frame);
           per-class precision / recall and the role confusion on matched boxes
  numbers  one request per frame with one prompt per number 1-99 ("player wearing jersey number N"); a box counts as right
           when it matches a GSR box (IoU >= 0.5) of a player with that number

Responses are cached per frame and prompt set (data/outputs/downstream/vlm/), so reruns cost no requests.

    python scripts/downstream/vlm/pilot.py roles --frames 200
    python scripts/downstream/vlm/pilot.py numbers --frames 40
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import requests
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/downstream/calibration"))
OUT = ROOT / "data/outputs/downstream/vlm"
URL = "https://api.ultralytics.com/v1/predict"
ROLE_PROMPTS = {"football player": "player", "goalkeeper": "goalkeeper", "referee": "referee", "football": "ball"}
MIN_GAP = 0.65                                      # s between requests: < 100 / min


def key():
    k = os.environ.get("ULTRALYTICS_API_KEY")
    if not k and os.name == "nt":                   # set at user scope after this shell started
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
            k = winreg.QueryValueEx(h, "ULTRALYTICS_API_KEY")[0]
    if not k:
        raise SystemExit("ULTRALYTICS_API_KEY is not set")
    return k


_last = [0.0]


def predict(img, classes, model):
    tag = hashlib.sha1(json.dumps([str(img), classes, model]).encode()).hexdigest()[:16]
    dst = OUT / "cache" / f"{tag}.json"
    if dst.exists():
        return json.loads(dst.read_text())
    for attempt in range(6):
        time.sleep(max(0.0, _last[0] + MIN_GAP - time.time()))
        _last[0] = time.time()
        with open(img, "rb") as f:
            r = requests.post(URL, headers={"Authorization": f"Bearer {key()}"},
                              files={"file": (Path(img).name, f, "image/jpeg")},
                              data=[("model", model)] + [("classes", c) for c in classes], timeout=180)
        if r.status_code == 200:
            out = r.json()
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(out))
            return out
        if r.status_code in (429, 503):
            wait = float(r.headers.get("Retry-After", 20 * (attempt + 1)))
            print(f"  {r.status_code}, waiting {wait:.0f} s", flush=True)
            time.sleep(wait)
            continue
        raise SystemExit(f"{r.status_code}: {r.text[:500]}")
    raise SystemExit("gave up after retries")


def boxes(resp):
    out = []
    for im in resp.get("images", []):
        for d in im.get("results", []):
            b = d.get("box", {})
            if {"x1", "y1", "x2", "y2"} <= set(b):
                out.append((d.get("name"), (b["x1"], b["y1"], b["x2"], b["y2"])))
    return out


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def frames(n, seed=0):
    """n frames spread over the 25 select / test clips, with GSR boxes (role, jersey) per frame."""
    import calib_replay as cr
    rng = random.Random(seed)
    seqs = cr.SELECT + cr.TEST
    out = []
    for i in range(n):
        s = seqs[i % len(seqs)]
        L = json.loads((ROOT / "data/gsr/valid" / s / "Labels-GameState.json").read_text())
        im = rng.choice([x for x in L["images"] if x.get("is_labeled", True)])
        gt = []
        for a in L["annotations"]:
            if a["image_id"] == im["image_id"] and a.get("supercategory") == "object":
                b, at = a["bbox_image"], a["attributes"]
                gt.append((at["role"], at.get("jersey"), (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])))
        out.append((s, ROOT / "data/gsr/valid" / s / "img1" / im["file_name"], gt))
    return out


def match(pred, gt, thr=0.5):
    if not pred or not gt:
        return []
    S = np.array([[iou(p[1], g[2]) for g in gt] for p in pred])
    return [(i, j) for i, j in zip(*linear_sum_assignment(-S)) if S[i, j] >= thr]


def roles(a):
    c, conf, t0 = Counter(), Counter(), time.time()
    for k, (s, img, gt) in enumerate(frames(a.frames)):
        pred = [(ROLE_PROMPTS.get(n, n), b) for n, b in boxes(predict(img, list(ROLE_PROMPTS), a.model))]
        for r in set(ROLE_PROMPTS.values()):
            P = [p for p in pred if p[0] == r]
            G = [g for g in gt if g[0] == r]
            c["pred", r] += len(P)
            c["gt", r] += len(G)
            c["tp", r] += len(match(P, G, 0.5 if r != "ball" else 0.1))
        people = [p for p in pred if p[0] != "ball"]
        G = [g for g in gt if g[0] != "ball"]
        for i, j in match(people, G):
            conf[G[j][0], people[i][0]] += 1
        c["people_gt"] += len(G)
        c["people_pred"] += len(people)
        c["people_tp"] += len(match(people, G))
        if (k + 1) % 25 == 0:
            print(f"  {k + 1}/{a.frames} frames, {time.time() - t0:.0f} s", flush=True)
    L = [f"# Ultralytics VLM ({a.model}) on {a.frames} GSR frames: roles", "",
         f"Prompts: {ROLE_PROMPTS}. Boxes matched at IoU >= 0.5 (ball 0.1).", "",
         "| class | precision | recall | GSR boxes |", "|---|---|---|---|"]
    for r in ("player", "goalkeeper", "referee", "ball"):
        L.append(f"| {r} | {c['tp', r] / max(1, c['pred', r]):.1%} | {c['tp', r] / max(1, c['gt', r]):.1%} | {c['gt', r]} |")
    L += ["", f"Any person box, role ignored: precision {c['people_tp'] / max(1, c['people_pred']):.1%}, recall "
          f"{c['people_tp'] / max(1, c['people_gt']):.1%}.", "", "Role confusion on matched person boxes (GSR -> VLM):", ""]
    L += [f"- {g} -> {p}: {n}" for (g, p), n in sorted(conf.items())]
    return L


def numbers(a):
    prompts = [f"player wearing jersey number {n}" for n in range(1, 100)]
    c = Counter()
    for s, img, gt in frames(a.frames, seed=1):
        pred = [(int(n.rsplit(" ", 1)[1]), b) for n, b in boxes(predict(img, prompts, a.model)) if n and n[-1].isdigit()]
        G = [g for g in gt if g[0] in ("player", "goalkeeper")]
        c["pred"] += len(pred)
        c["gt_numbered"] += sum(bool(g[1]) for g in G)
        for i, j in match([("p", p[1]) for p in pred], G):
            c["matched"] += 1
            c["right"] += str(pred[i][0]) == str(G[j][1])
    return [f"# Ultralytics VLM ({a.model}) on {a.frames} GSR frames: jersey numbers", "",
            "One request per frame, 99 prompts 'player wearing jersey number N'. GSR numbers are per track, so a box on a",
            "player whose number is hidden counts as wrong: a lower bound.", "",
            f"- boxes returned: {c['pred']}; on a GSR person: {c['matched']}; right number: {c['right']} "
            f"({c['right'] / max(1, c['matched']):.1%} of those)",
            f"- GSR player / goalkeeper boxes with a number in these frames: {c['gt_numbered']}"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["roles", "numbers"])
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--model", default="vlm-4b")
    a = ap.parse_args()
    md = "\n".join(roles(a) if a.task == "roles" else numbers(a))
    print(md)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"pilot_{a.task}_{a.model}.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
