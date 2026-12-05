"""
ref_count.py -- one referee in open play at a time (docs/plans/FULL_MATCH_PLAN.md step 5), checked on GSR.

After the kit labeller (autolabel round 2 + gkref kit groups), a player whose kit is a little off his team's can be called
referee. Only one official works in open play (the others are linesmen on the touchlines), so when two or more "referee" tracks
off the touchlines (touchline share < 0.5) share >= MIN_OVERLAP frames, the one whose kit is least like either team stays referee
and the others are
  team    relabelled player of the nearer team (kit cosine to the team centroids), or
  drop    left unlabelled.
Scored per box against GSR (players, goalkeepers, referees; team split as autolabel.score).

    python scripts/downstream/trainset/ref_count.py
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for p in ("scripts/downstream/trainset", "scripts/downstream/calibration", "scripts/downstream/tracker",
          "scripts/downstream/role_autolabel", "scripts/downstream/jersey_ocr"):
    sys.path.insert(0, str(ROOT / p))
MIN_OVERLAP = 10
GK = dict(link=0.25, num=1.01, conc=2, goal=0.3, touch=0.2, crowd=4)


def one_referee(tr, lab, mode, feat="hist"):
    """lab {track: (role, team)} of one clip -> new labels."""
    lab = dict(lab)
    C = {}
    for cl in (0, 1):
        m = [tr[t][feat] for t, (ro, c) in lab.items() if ro == "player" and c == cl]
        if m:
            v = np.mean(m, 0)
            C[cl] = v / (np.linalg.norm(v) + 1e-9)
    if len(C) < 2:
        return lab
    refs = []
    for t, (ro, _) in lab.items():
        if ro != "referee":
            continue
        xy = [q for q in tr[t]["xyb"] if q is not None]
        if xy and np.mean([abs(q[1]) >= 30 for q in xy]) < 0.5:
            refs.append(t)
    frames = {t: set(tr[t]["pos"]) for t in refs}
    sim = {t: max(float(C[c] @ tr[t][feat]) for c in C) for t in refs}
    # groups of referee tracks that overlap in time (connected components)
    seen = set()
    for t in refs:
        if t in seen:
            continue
        comp, stack = [], [t]
        seen.add(t)
        while stack:
            u = stack.pop()
            comp.append(u)
            for w in refs:
                if w not in seen and len(frames[u] & frames[w]) >= MIN_OVERLAP:
                    seen.add(w)
                    stack.append(w)
        if len(comp) < 2:
            continue
        keep = min(comp, key=lambda u: sim[u])
        for u in comp:
            if u == keep:
                continue
            if mode == "team":
                lab[u] = ("player", max(C, key=lambda c: float(C[c] @ tr[u][feat])))
            else:
                del lab[u]
    return lab


def main():
    import autolabel as al
    import calib_replay as cr
    import gkref
    import kit
    js = [("select", s) for s in cr.SELECT] + [("test", s) for s in cr.TEST]
    data = [kit.gsr_tracks(j) for j in js]                     # shade-normalised kit, as label_windows.py
    minis = defaultdict(list)
    for split, s, tr in data:
        minis[split, gkref.game_of(s)].append((s, tr, al.label(tr, **gkref.BASE)))
    labs = {}
    for (split, _), mini in minis.items():
        new = gkref.decide(mini, {}, **GK)
        for s, tr, lab in mini:
            labs[s] = {t: ((new[s, t], None) if (s, t) in new else v) for t, v in lab.items()}
    print("| method | split | player P / R | goalkeeper P / R | referee P / R | team split | changed tracks (GSR role) |")
    print("|---|---|---|---|---|---|---|")
    for mode in ("none", "team", "drop"):
        for sp in ("select", "test"):
            sub = [d for d in data if d[0] == sp]
            changed = Counter()
            out = {}
            for _, s, tr in sub:
                new = labs[s] if mode == "none" else one_referee(tr, labs[s], mode)
                for t, v in labs[s].items():
                    if new.get(t) != v:
                        g = Counter(b[0] for b in tr[t]["boxes"] if b is not None)
                        changed[g.most_common(1)[0][0] if g else "none"] += 1
                out[s] = new
            m = al.score(sub, lambda tr, _o=out, _sub=sub: _o[next(s for _, s, x in _sub if x is tr)])
            print(f"| {mode} | {sp} | " + " | ".join(f"{m['P'][r]:.1%} / {m['R'][r]:.1%}" for r in ("player", "goalkeeper", "referee"))
                  + f" | {m['team']:.1%} | {dict(changed)} |")


if __name__ == "__main__":
    main()
