"""
tune_live_decode.py -- Phase 3d step 1b (docs/plans/PIPELINE_IMPROVEMENT_PLAN_1.md): re-tune the trajectory decode
for the LIVE window (W past + L look-ahead frames), on `select` only, then score once on `test` (also without
SNGS-050). The knobs were tuned for the whole-clip decode (Phase 3b.2); live_decode_ceiling.py reuses them as is.

Coordinate descent over the 10 decode knobs from the Phase 3b.2 values: each round tries every listed value of one
knob with the others held, keeps the best select recall at precision >= 90%; stops when a full round changes
nothing. Candidates of any source (`--cands`, a folder under phase3b/teacher_yolo/candidates with select.json and
test.json), so the same search ranks the teacher and the live students as candidate sources.

    python scripts/pipeline_improvement_1/phase3d/tune_live_decode.py --cands fuse_t2m_s1920_ft+t1_r34_a0.7
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "phase3b"))
import decode_trajectory as dt  # noqa: E402
import live_decode_ceiling as ldc  # noqa: E402
import train_teacher_yolo as base  # noqa: E402
import trajectory_pass as tp  # noqa: E402

NAMES = ("b", "lam", "sigma0", "v", "vmax", "M", "gamma", "rho", "S", "G")
GRID = {"b": [0.0, 0.02, 0.05, 0.08, 0.12, 0.2], "lam": [0.02, 0.05, 0.1, 0.2], "sigma0": [4.0, 8.0, 12.0, 16.0],
        "v": [15.0, 25.0, 40.0], "vmax": [40.0, 60.0, 90.0], "M": [5, 10, 15], "gamma": [0.0, 0.01, 0.03],
        "rho": [0.05, 0.1, 0.2, 0.4], "S": [0, 1, 2], "G": [5, 10, 15]}
OUT = ldc.OUT.parent / "tune_live_decode"


def one(job):
    """Decode windows of one sequence under one cfg."""
    key, fr, xy, cf, W, L, cfg = job
    return key, ldc.windows((fr, xy, cf, W, L, cfg))


def evaluate(cfgs, arrs, gt, W, L, pool, min_precision):
    """{cfg: select pick} for many cfgs at once (jobs = cfg x sequence)."""
    jobs = [((c, s), *arrs[s], W, L, c) for c in cfgs for s in arrs]
    wins = {}
    for (c, s), w in pool.imap_unordered(one, jobs, chunksize=1):
        wins.setdefault(c, {})[s] = w
    return {c: tp.pick([base.score(ldc.live_preds(wins[c], float(t), c), gt, float(t)) for t in tp.THRS],
                       min_precision) for c in cfgs}


def better(a, b, min_precision):
    ok = lambda s: s["precision"] >= min_precision  # noqa: E731
    if ok(a) != ok(b):
        return ok(a)
    return a["recall"] > b["recall"] if ok(a) else a["f1"] > b["f1"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cands", required=True)
    ap.add_argument("--W", type=int, default=25)
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--min_precision", type=float, default=0.90)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    out = a.out / f"{a.cands}_W{a.W}_L{a.L}"
    out.mkdir(parents=True, exist_ok=True)
    sel_c, sel_g = tp.load(ldc.CANDS / a.cands / "select.json")
    sel = {s: dt.arrays(fr, cs) for s, (fr, cs) in sel_c.items()}
    t0, log = time.time(), []
    with Pool(a.procs) as pool:
        cur = tuple(ldc.CFG)
        best = evaluate([cur], sel, sel_g, a.W, a.L, pool, a.min_precision)[cur]
        start = best
        print(f"start {dict(zip(NAMES, cur))}: select {best['recall']:.2%} / {best['precision']:.2%}", flush=True)
        for rnd in range(1, a.rounds + 1):
            changed = False
            for i, n in enumerate(NAMES):
                cfgs = [tuple(cur[:i]) + (v,) + tuple(cur[i + 1:]) for v in GRID[n] if v != cur[i]]
                cfgs = [c for c in cfgs if c[5] <= a.W]
                res = evaluate(cfgs, sel, sel_g, a.W, a.L, pool, a.min_precision)
                for c, s in res.items():
                    log.append({"round": rnd, "knob": n, "value": c[i], "recall": s["recall"],
                                "precision": s["precision"], "thr": s["thr"]})
                    if better(s, best, a.min_precision):
                        cur, best, changed = c, s, True
                print(f"r{rnd} {n}: {cur[i]} -> select {best['recall']:.2%} / {best['precision']:.2%} "
                      f"({time.time() - t0:.0f} s)", flush=True)
            if not changed:
                break
        tst_c, tst_g = tp.load(ldc.CANDS / a.cands / "test.json")
        tst = {s: dt.arrays(fr, cs) for s, (fr, cs) in tst_c.items()}
        no_leak = set(tst_g) - {base.LEAK_SEQ}
        rows = {}
        for tag, c, s in (("phase 3b knobs", tuple(ldc.CFG), start), ("tuned knobs", cur, best)):
            wins = ldc.decode_live(tst, a.W, a.L, pool, c)
            p = ldc.live_preds(wins, s["thr"], c)
            rows[tag] = (c, s, base.score(p, tst_g, s["thr"]), base.score(p, tst_g, s["thr"], seqs=no_leak))
    f = lambda s: f"{s['recall']:.2%} | {s['precision']:.2%}"  # noqa: E731
    L = [f"# Live decode tuning: `{a.cands}`, W {a.W}, L {a.L}", "",
         f"Coordinate descent on select (recall at precision >= {a.min_precision:.0%}), frozen for test. "
         f"{time.time() - t0:.0f} s.", "",
         "| knobs | thr | select R / P | test R / P | test w/o SNGS-050 R / P |", "|---|---|---|---|---|"]
    L += [f"| {tag} | {s['thr']:.3f} | {f(s)} | {f(t)} | {f(nl)} |" for tag, (c, s, t, nl) in rows.items()]
    L += ["", "Tuned: " + ", ".join(f"{n}={v}" for n, v in zip(NAMES, cur))]
    print("\n".join(L))
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps(
        {"cands": a.cands, "W": a.W, "L": a.L, "cfg": dict(zip(NAMES, cur)), "log": log,
         "rows": {k: {"cfg": dict(zip(NAMES, c)), "select": s, "test": t, "test_without_leak": nl}
                  for k, (c, s, t, nl) in rows.items()}}, indent=1, default=float))


if __name__ == "__main__":
    main()
