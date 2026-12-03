"""
live_decode_ceiling.py -- live ball plan, step 1 (2026-11-21): the recall a LIVE system gets from the offline ball
pass's candidates when its trajectory decode may only see the past and a fixed look-ahead of L frames (the user's
budget: 2 frames), instead of the whole clip. CPU only; reads Phase 3b's cached candidates.

For each frame t, phase3b/decode_trajectory.py's decode runs on frames [t-W, t+L] only, and frame t takes that
window's output (path node or gap fill, score = path support within +-S, frames past t+L unseen). The decode knobs
are the frozen global-decode CFG; W, L and the threshold are chosen on select (highest recall at precision >= 90%),
frozen for test (also without SNGS-050). The global decode is re-scored with the same code as the reference row.

    python scripts/pipeline_improvement_1/phase3d/live_decode_ceiling.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "phase3b"))
import decode_trajectory as dt  # noqa: E402
import train_teacher_yolo as base  # noqa: E402
import trajectory_pass as tp  # noqa: E402

CANDS = ROOT / "data" / "outputs" / "pipeline_improvement_1" / "phase3b" / "teacher_yolo" / "candidates"
CFG = (0.08, 0.05, 8.0, 25.0, 60.0, 10, 0.0, 0.2, 1, 10)     # frozen global-decode knobs (Phase 3b.2)
OUT = ROOT / "data" / "outputs" / "pipeline_improvement_1" / "phase3d" / "live_decode_ceiling"


def windows(job):
    """[(frame, fr, xy, cf, path)] per frame of one sequence: the decode of [t-W, t+L]."""
    fr, xy, cf, W, L, *cfg = job
    b, lam, sigma0, v, vmax, M, gamma, rho, S, G = cfg[0] if cfg else CFG
    res = []
    for t in range(len(fr)):
        lo, hi = np.searchsorted(fr, fr[t] - W), np.searchsorted(fr, fr[t] + L, side="right")
        f, x, c = fr[lo:hi], xy[lo:hi], cf[lo:hi]
        res.append((int(fr[t]), f, x, c, dt.decode(f, x, c, b, lam, sigma0, v, vmax, M, gamma, rho)))
    return res


def live_preds(wins: dict, thr: float, cfg=CFG) -> dict:
    S, G = cfg[8], cfg[9]
    return {s: {t: dt.outputs(f, x, c, p, S, G, thr)[t] for t, f, x, c, p in ws} for s, ws in wins.items()}


def decode_live(arrs: dict, W: int, L: int, pool, cfg=CFG) -> dict:
    keys = list(arrs)
    out = pool.map(windows, [(*arrs[s], W, L, cfg) for s in keys])
    return dict(zip(keys, out))


def sweep(preds_at, gt, min_precision):
    return tp.pick([base.score(preds_at(float(t)), gt, float(t)) for t in tp.THRS], min_precision)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cands", nargs="+", default=["fuse_t2m_s1920_ft+t1_r34_a0.7", "t2m_s1920_ft"])
    ap.add_argument("--W", type=int, nargs="+", default=[25, 50, 100])
    ap.add_argument("--L", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--min_precision", type=float, default=0.90)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    f = lambda s: f"{s['recall']:.2%} | {s['precision']:.2%} | {s['recall_5px']:.2%}"  # noqa: E731
    L_md, res = ["# Live decode ceiling (live ball plan, step 1)", "",
                 f"Decode knobs frozen from the global decode: {CFG}. Window = W past frames + L look-ahead frames. "
                 f"W, L and threshold chosen on select (recall at precision >= {a.min_precision:.0%}), frozen for test.",
                 ""], {}
    with Pool(a.procs) as pool:
        for name in a.cands:
            t0 = time.time()
            sel_c, sel_g = tp.load(CANDS / name / "select.json")
            tst_c, tst_g = tp.load(CANDS / name / "test.json")
            sel = {s: dt.arrays(fr, cs) for s, (fr, cs) in sel_c.items()}
            tst = {s: dt.arrays(fr, cs) for s, (fr, cs) in tst_c.items()}
            no_leak = set(tst_g) - {base.LEAK_SEQ}
            rows, best = [], {}
            g_sel = sweep(lambda t: dt.run(sel, CFG, t), sel_g, a.min_precision)
            g_pred = dt.run(tst, CFG, g_sel["thr"])
            g_t, g_nl = base.score(g_pred, tst_g, g_sel["thr"]), base.score(g_pred, tst_g, g_sel["thr"], seqs=no_leak)
            for L in a.L:
                for W in a.W:
                    wins = decode_live(sel, W, L, pool)
                    s = sweep(lambda t: live_preds(wins, t), sel_g, a.min_precision)
                    rows.append((W, L, s))
                    print(f"{name} W {W} L {L}: select {s['recall']:.2%} / {s['precision']:.2%} thr {s['thr']}",
                          flush=True)
                    if s["precision"] >= a.min_precision and (L not in best or s["recall"] > best[L][2]["recall"]):
                        best[L] = (W, L, s)
            L_md += [f"## `{name}`", "", "| decode | W | L | thr (select) | split | recall | precision | recall @5 px |",
                     "|---|---|---|---|---|---|---|---|",
                     f"| global (whole clip) | all | all | {g_sel['thr']:.3f} | select | {f(g_sel)} |",
                     f"| global (whole clip) | all | all | {g_sel['thr']:.3f} | test | {f(g_t)} |",
                     f"| global (whole clip) | all | all | {g_sel['thr']:.3f} | test w/o {base.LEAK_SEQ} | {f(g_nl)} |"]
            res[name] = {"global": {"select": g_sel, "test": g_t, "test_without_leak": g_nl}, "live": {}}
            for L, (W, _, s) in sorted(best.items()):
                wins = decode_live(tst, W, L, pool)
                p = live_preds(wins, s["thr"])
                t_all, t_nl = base.score(p, tst_g, s["thr"]), base.score(p, tst_g, s["thr"], seqs=no_leak)
                L_md += [f"| live | {W} | {L} | {s['thr']:.3f} | select | {f(s)} |",
                         f"| live | {W} | {L} | {s['thr']:.3f} | test | {f(t_all)} |",
                         f"| live | {W} | {L} | {s['thr']:.3f} | test w/o {base.LEAK_SEQ} | {f(t_nl)} |"]
                res[name]["live"][L] = {"W": W, "select": s, "test": t_all, "test_without_leak": t_nl}
            L_md += ["", "select grid:", "", "| W | L | recall | precision | thr |", "|---|---|---|---|---|"]
            L_md += [f"| {W} | {L} | {s['recall']:.2%} | {s['precision']:.2%} | {s['thr']:.3f} |" for W, L, s in rows]
            L_md.append("")
            print(f"{name}: {time.time() - t0:.0f} s", flush=True)
            (a.out / "report.md").write_text("\n".join(L_md) + "\n", encoding="utf-8")
            (a.out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n".join(L_md))


if __name__ == "__main__":
    main()
