"""
gkref.py -- docs/plans/FULL_MATCH_PLAN.md step 4: goalkeeper or referee, without a role model and without people.

Starts from autolabel.py's labels (round-2 setting: players and teams are kept as they are). The tracks it calls goalkeeper or
referee ("odd" tracks: kit unlike both teams) are re-decided per *kit group* over a whole match:
  - numbers: the jersey labeller (jersey_ocr/reader.py, adopted setting) on each odd track; goalkeepers wear numbers, officials not
  - at once: how many boxes of the group are in one frame (officials are three in one kit, each goalkeeper kit is one person)
  - crowd: a group with >= `crowd` boxes in one frame is part of a team (players), not officials or a keeper
  - where: share of boxes on a touchline (|y| > 30 m: linesmen) and in a goal area (|x| > 36 m)
GSR has no full matches: each game's select clips form one mini-match and its test clips another (3 games x 2). Rules are chosen
on the select mini-matches, frozen for the test ones. Box-level precision / recall against GSR's labels.

    python scripts/downstream/role_autolabel/gkref.py            # GPU once for the jersey reads (cached), then CPU
"""
import argparse
import itertools
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts/downstream/jersey_ocr"))
import autolabel as al  # noqa: E402

OUT = ROOT / "data/outputs/downstream/role_autolabel"
BASE = dict(feat="hist", kit_thr=0.6, gk_x=40.0, min_len=10, k=3)      # docs/results/ROLE_AUTOLABEL.md round 2
READ = dict(leg=0.9, share=0.8, votes=2)                                # docs/results/JERSEY_OCR_LABELLER.md, adopted
GRID = dict(link=(0.05, 0.1, 0.15, 0.25), num=(0.0, 0.2, 0.5, 1.01), conc=(2, 3), goal=(0.3, 0.5, 0.7),
            touch=(0.2, 0.4, 1.01), crowd=(4, 5, 99))


def game_of(s):
    h = (ROOT / "data/gsr/valid" / s / "Labels-GameState.json").read_text(encoding="utf8")[:1500]
    return re.search(r'"game_id":\s*"(\d+)"', h).group(1)


def numbers(data, every=2, cap=80):
    """{(seq, track): number or None} for every odd track: legibility, pose torso crop, PARSeq; track majority."""
    dst = OUT / "gkref_numbers.pkl"
    if dst.exists():
        return pickle.loads(dst.read_bytes())
    import reader as R
    leg, nr, pose = R.Legibility(), R.NumberReader(), R.Pose()
    out = {}
    for split, s, tracks in data:
        lab = al.label(tracks, **BASE)
        odd = [t for t, (ro, _) in lab.items() if ro != "player"]
        want = defaultdict(list)                                   # frame -> [(track, ltwh)]
        for t in odd:
            v = tracks[t]
            for p, b in list(zip(v["pos"], v["ltwh"]))[::every][:cap]:
                want[p].append((t, b))
        files = sorted((ROOT / "data/gsr/valid" / s / "img1").glob("*.jpg"))
        reads = defaultdict(list)
        for p, items in sorted(want.items()):
            im = cv2.imread(str(files[p]))
            ltrb = [(x, y, x + w, y + h) for _, (x, y, w, h) in items]
            full = [R.full(im, b) for b in ltrb]
            ok = [i for i, f in enumerate(full) if f is not None]
            if not ok:
                continue
            pl = leg([full[i] for i in ok])
            keep = [i for i, q in zip(ok, pl) if q >= READ["leg"]]
            if not keep:
                continue
            tc = pose.torso(im, [ltrb[i] for i in keep])
            tc = [c if c is not None else R.torso(im, ltrb[i], 0.15, 0.50, 0.18) for c, i in zip(tc, keep)]
            good = [(i, c) for i, c in zip(keep, tc) if c is not None]
            for (i, _), (txt, _) in zip(good, nr.read([c for _, c in good]) if good else []):
                if txt:
                    reads[items[i][0]].append(txt)
        for t in odd:
            c = Counter(reads.get(t, []))
            n, m = c.most_common(1)[0] if c else (None, 0)
            out[s, t] = n if m >= READ["votes"] and m / max(1, sum(c.values())) >= READ["share"] else None
        print(s, len(odd), "odd tracks,", sum(out[s, t] is not None for t in odd), "with a number", flush=True)
    dst.write_bytes(pickle.dumps(out))
    return out


def decide(mini, nums, link, num, conc, goal, touch, crowd=99):
    """mini: [(seq, tracks, base labels)] of one mini-match -> {(seq, track): role} for its odd tracks."""
    from scipy.cluster.hierarchy import fcluster, linkage
    odd = [(s, t) for s, tr, lab in mini for t, (ro, _) in lab.items() if ro != "player"]
    if not odd:
        return {}
    tr_of = {s: tr for s, tr, _ in mini}
    X = np.stack([tr_of[s][t]["hist"] for s, t in odd])
    g = fcluster(linkage(X, "average", metric="cosine"), link, "distance") if len(odd) > 1 else np.array([1])
    out = {}
    for c in set(g):
        mem = [odd[i] for i in np.flatnonzero(g == c)]
        w = np.array([tr_of[s][t]["n"] for s, t in mem], float)
        frames = Counter((s, p) for s, t in mem for p in tr_of[s][t]["pos"])
        xy = np.array([q for s, t in mem for q in tr_of[s][t]["xyb"] if q is not None]).reshape(-1, 2)
        nf = sum(wi for wi, (s, t) in zip(w, mem) if nums.get((s, t))) / w.sum()
        at_once = max(frames.values())
        ts = float(np.mean(np.abs(xy[:, 1]) > 30)) if len(xy) else 0.0
        gs = float(np.mean(np.abs(xy[:, 0]) > 36)) if len(xy) else 0.0
        if at_once >= crowd:                     # more people at once than officials (3) or keepers: part of a team
            role = "player"
        elif (nf >= num if num <= 1 else False) or (at_once < conc and gs >= goal and ts < touch):
            role = "goalkeeper"
        else:
            role = "referee"
        for k in mem:
            out[k] = role
    return out


def score(minis, fn):
    """Box level over odd tracks and over all labelled boxes (players from the base labeller)."""
    c = Counter()
    for mini in minis:
        new = fn(mini)
        for s, tr, lab in mini:
            for t, (ro, _) in lab.items():
                pr = new.get((s, t), ro)
                for b in tr[t]["boxes"]:
                    if b is None:
                        continue
                    gr = b[0] if b[0] in al.ROLES[:3] else "other"
                    c["gt", gr] += 1
                    c["pred", pr] += 1
                    c["tp", pr] += pr == gr
    P = {r: c["tp", r] / max(1, c["pred", r]) for r in ("goalkeeper", "referee", "player")}
    R = {r: c["tp", r] / max(1, c["gt", r]) for r in ("goalkeeper", "referee", "player")}
    F = {r: 2 * P[r] * R[r] / max(1e-9, P[r] + R[r]) for r in P}
    return dict(P=P, R=R, F=F, key=(F["goalkeeper"] + F["referee"]) / 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    import calib_replay as cr
    data = [al.prepare(("select", s)) for s in cr.SELECT] + [al.prepare(("test", s)) for s in cr.TEST]
    nums = numbers(data)
    minis = defaultdict(list)
    for split, s, tr in data:
        minis[split, game_of(s)].append((s, tr, al.label(tr, **BASE)))
    sp = {k: [v for (spl, _), v in minis.items() if spl == k] for k in ("select", "test")}
    base = lambda mini: {}  # noqa: E731
    best = None
    for vals in itertools.product(*GRID.values()):
        kw = dict(zip(GRID, vals))
        m = score(sp["select"], lambda mini: decide(mini, nums, **kw))
        if best is None or m["key"] > best[1]["key"]:
            best = (kw, m)
    only_num = dict(best[0], conc=99, goal=2.0)          # numbers alone
    no_num = dict(best[0], num=1.01)                      # without the jersey reader
    no_crowd = dict(best[0], crowd=99)                   # without the crowd rule
    L = ["# Goalkeeper or referee per kit group (GSR mini-matches: one per game and split)", "",
         f"Odd tracks with a number (jersey labeller): {sum(v is not None for v in nums.values())} of {len(nums)}.", "",
         "| method | split | goalkeeper P / R | referee P / R | player P / R |", "|---|---|---|---|---|"]
    for name, fn in (("base: autolabel round 2 (position rule per track)", base),
                     (f"kit groups, chosen on select {best[0]}", lambda mini: decide(mini, nums, **best[0])),
                     ("  same, numbers only", lambda mini: decide(mini, nums, **only_num)),
                     ("  same, without numbers", lambda mini: decide(mini, nums, **no_num)),
                     ("  same, without the crowd rule", lambda mini: decide(mini, nums, **no_crowd))):
        for k in ("select", "test"):
            m = score(sp[k], fn)
            L.append(f"| {name} | {k} | " + " | ".join(f"{m['P'][r]:.1%} / {m['R'][r]:.1%}" for r in ("goalkeeper", "referee", "player")) + " |")
    md = "\n".join(L)
    print(md)
    (OUT / "gkref_report.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
