"""
rescore_roles.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 2: end-to-end GS-HOTA of role / team configurations on our
real detections and tracks. Reads gshota_live.py --save_records outputs (variant C: 1920 student + T2 ball; per box
torso descriptor, pitch position, track id), re-runs roles with kit_roles.KitRoles (fit on the first 250 frames,
then a per-tracklet vote exactly as notebooks/path_b_eval.py's assign_roles_and_teams), writes predictions.json and
scores evaluate.py's GS-HOTA (jersey ignored). Configs chosen on select by mean GS-HOTA, frozen for test.

    python scripts/downstream/rescore_roles.py
"""

from __future__ import annotations

import contextlib
import re
import io
import pickle
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts" / "pipeline_improvement_1" / "phase3d"))
import gshota_live as gl  # noqa: E402
from kit_roles import KitRoles, KitRolesFallback  # noqa: E402

P3D = ROOT / "data" / "outputs" / "pipeline_improvement_1" / "phase3d"
REC = {"select": P3D / "records_select" / "C_student_t2ball", "test": P3D / "records_test" / "C_student_t2ball"}
OUT = ROOT / "data" / "outputs" / "downstream" / "rescore_roles"
CONFIGS = {
    "today": dict(),
    "count R2 + L0 + track": dict(R=2.0, l_weight=0.0, per_track=True),
    "count R1.5 + L0 + track + split 0.75": dict(R=1.5, l_weight=0.0, per_track=True, split_ref=0.75),
}
for _t in (9.0, 10.0, 11.0, 12.0):                # L0, but L kept when a team cluster is too big (two kits merged)
    for _fb in (0.25, 0.5):
        CONFIGS[f"count R2 + L0 + track, fallback team > {_t}/frame -> L{_fb}"] = dict(
            fallback=True, team_max=_t, fallback_l_weight=_fb, R=2.0, per_track=True)
FIT = 250
SIDE = {"a": "left", "b": "right"}


def roles(records, cfg, kw):
    ath = [r for r in records if r["kind"] == "athlete"]
    usable = [r for r in ath if r["pitch"] and r["desc"] is not None]
    xy = lambda rows: np.array([(r["pitch"]["x_bottom_middle"], r["pitch"]["y_bottom_middle"]) for r in rows])  # noqa: E731
    fit = [r for r in usable if r["pos"] < FIT]
    try:
        kw = dict(kw)
        kr = (KitRolesFallback(cfg, **{k: v for k, v in kw.items() if k != "fallback"}) if kw.pop("fallback", False)
              else KitRoles(cfg, **kw)).fit(np.array([r["desc"] for r in fit]), xy(fit), np.array([r["pos"] for r in fit]))
        for r, lab in zip(usable, kr.predict(np.array([r["desc"] for r in usable]), xy(usable),
                                             [r["track_id"] for r in usable])):
            r["lab"] = lab
    except (ValueError, RuntimeError):
        pass
    by = defaultdict(list)
    for r in ath:
        by[r["track_id"]].append(r)
    for rows in by.values():
        labs = [r["lab"] for r in rows if "lab" in r]
        role, team = "player", None
        if labs:
            role = Counter(l[0] for l in labs).most_common(1)[0][0]
            t = Counter(l[1] for l in labs if l[1] and l[0] == role)
            if t and role in ("player", "goalkeeper"):
                team = SIDE[t.most_common(1)[0][0]]
        for r in rows:
            r["role"], r["team"], r["jersey_number"] = role, team, None
            r.pop("lab", None)
    for r in records:
        if r["kind"] == "ball":
            r["role"], r["team"], r["jersey_number"] = "ball", None, None


def one(job):
    split, seq = job
    cfg = yaml.safe_load((ROOT / "gsr_pipeline" / "configs" / "default.yaml").read_text())["athlete_roles"]
    d = pickle.loads((REC[split] / seq / "records.pkl").read_bytes())
    out = {}
    for name, kw in CONFIGS.items():
        recs = [dict(r) for r in d["records"]]
        roles(recs, cfg, kw)
        p = OUT / split / re.sub(r"[^A-Za-z0-9.]+", "_", name) / seq / "predictions.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        gl.pbe.write_predictions(recs, d["metadata"], p)
        with contextlib.redirect_stdout(io.StringIO()):
            out[name] = gl.pbe.score_gshota(ROOT / "data" / "gsr" / "valid" / seq, p, use_jersey=False)["with_ball"]
    return split, seq, out


def main() -> None:
    jobs = [(sp, p.name) for sp, d in REC.items() for p in sorted(d.iterdir()) if (p / "records.pkl").exists()]
    with Pool(12) as pool:
        res = pool.map(one, jobs)
    by = defaultdict(dict)
    for sp, s, o in res:
        by[sp][s] = o
    m = lambda sp, n, k="gs_hota", ss=None: float(np.mean([by[sp][s][n][k] for s in (ss or by[sp])]))  # noqa: E731
    best = max(CONFIGS, key=lambda n: m("select", n))
    nl = [s for s in by["test"] if s != gl.LEAK]
    L = ["# Roles re-scored end to end (step 2)", "",
         f"Variant C detections and tracks; {len(by['select'])} select / {len(by['test'])} test sequences. GS-HOTA "
         "with ball, jersey ignored. Chosen on select, frozen for test.", "",
         "| config | select GS-HOTA | test DetA | test AssA | test GS-HOTA | test w/o SNGS-050 |", "|---|---|---|---|---|---|"]
    for n in CONFIGS:
        L.append(f"| {n}{' **(chosen)**' if n == best else ''} | {m('select', n):.2%} | {m('test', n, 'det_a'):.2%} | "
                 f"{m('test', n, 'ass_a'):.2%} | {m('test', n):.2%} | {m('test', n, ss=nl):.2%} |")
    L += ["", f"| test seq | today | {best} |", "|---|---|---|"]
    L += [f"| {s} | {by['test'][s]['today']['gs_hota']:.2%} | {by['test'][s][best]['gs_hota']:.2%} |"
          for s in sorted(by["test"])]
    md = "\n".join(L) + "\n"
    print(md)
    (OUT / "report.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
