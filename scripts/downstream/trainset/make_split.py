"""
make_split.py -- docs/plans/FULL_MATCH_PLAN.md step 5: match-level split of the SoccerNet windows (data/pseudo_gsr).

All windows of one match go to one split, so no player, kit or stadium is shared across them. Every Barcelona or
Manchester City match (2016-17) is held out, so the Barcelona 4-0 Man City full match stays an honest test.
Of the rest, 1 in 8 matches (seeded) is a label-check split; the others are for training.

    python scripts/downstream/trainset/make_split.py      # -> data/pseudo_gsr/split.json
"""
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HOLD = ("Barcelona", "Manchester_City")


def main():
    idx = json.loads((ROOT / "data/pseudo_gsr/index.json").read_text())
    by = defaultdict(list)
    for src, seq in idx.items():
        by[src.split("/")[0]].append(seq)
    held = sorted(g for g in by if any(h in g for h in HOLD))
    rest = sorted(set(by) - set(held))
    random.Random(0).shuffle(rest)
    k = len(rest) // 8
    split = {"heldout_barca_city": held, "val": sorted(rest[:k]), "train": sorted(rest[k:])}
    out = {name: {"matches": gs, "windows": sorted(s for g in gs for s in by[g])} for name, gs in split.items()}
    (ROOT / "data/pseudo_gsr/split.json").write_text(json.dumps(out, indent=1))
    for name, v in out.items():
        print(f"{name}: {len(v['matches'])} matches, {len(v['windows'])} windows")


if __name__ == "__main__":
    main()
