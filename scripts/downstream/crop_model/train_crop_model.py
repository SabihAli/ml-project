"""
train_crop_model.py -- DOWNSTREAM_IMPROVEMENT_PLAN.md step 4.3: the crop model. OSNet x1.0 (ImageNet init,
data/pretrained_models/osnet/osnet_x1_0_imagenet.pth), 256x128 input, three heads on the 512-d pooled feature:

  role     player / goalkeeper / referee / other, cross-entropy (class weights 1/sqrt(frequency))
  jersey   two digit heads (tens, units; 10 = no digit: "7" -> (10, 7)), cross-entropy on crops with a GT jersey
  team     128-d L2-normalised embedding, supervised contrastive WITHIN a clip: positives = same clip and same
           team (players) or both referees of that clip; goalkeepers left out (their kit is not the team's).
           Per match the embeddings are split in two at inference, replacing the torso colour.

Batches hold P clips x K crops so every batch has in-clip pairs. No horizontal flip (it mirrors digits) and no hue
jitter (kit colour is the signal); brightness / contrast jitter, small scale / shift. Each epoch is scored on
`select`: role accuracy, jersey accuracy (per crop, on crops with a jersey), team split accuracy (per clip: KMeans 2
on player embeddings, accuracy up to the swap). best.pt = the best sum of the three.

    python scripts/downstream/crop_model/train_crop_model.py --epochs 1 --max_steps 50 --name smoke   # smoke test
    python scripts/downstream/crop_model/train_crop_model.py --epochs 12 --name c1_osnet_256           # full run
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT = Path(__file__).resolve().parents[3]
CROPS = ROOT / "data" / "outputs" / "downstream" / "crop_model" / "crops"
RUNS = ROOT / "runs" / "crop_model"
WEIGHTS = ROOT / "data" / "pretrained_models" / "osnet" / "osnet_x1_0_imagenet.pth"
ROLES = ("player", "goalkeeper", "referee", "other")
H, W = 256, 128
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def osnet_module():
    """torchreid's osnet.py, loaded by path (importing the torchreid package pulls in dataset / tensorboard code)."""
    import site
    import sys
    for sp in site.getsitepackages() + [str(Path(sys.prefix) / "Lib" / "site-packages")]:
        p = Path(sp) / "torchreid" / "reid" / "models" / "osnet.py"
        if p.exists():
            spec = importlib.util.spec_from_file_location("osnet", p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return m
    raise ImportError("torchreid's osnet.py not found")


def digits(j: str):
    """'7' -> (10, 7); '23' -> (2, 3); '' -> None."""
    if not j or not str(j).isdigit() or len(str(j)) > 2:
        return None
    s = str(int(j))
    return (10, int(s)) if len(s) == 1 else (int(s[0]), int(s[1]))


def load_table(split: str) -> pd.DataFrame:
    df = pd.read_csv(CROPS / f"{split}.csv", dtype={"jersey": str, "team": str}).fillna({"jersey": "", "team": ""})
    df["role_i"] = df["role"].map({r: i for i, r in enumerate(ROLES)})
    d = df["jersey"].map(digits)
    df["d1"] = [x[0] if x else -1 for x in d]
    df["d2"] = [x[1] if x else -1 for x in d]
    grp = np.where(df["role"] == "player", df["seq"] + "/" + df["team"],
                   np.where(df["role"] == "referee", df["seq"] + "/ref", ""))
    grp = np.where((df["role"] == "player") & (df["team"] == ""), "", grp)
    codes = {g: i for i, g in enumerate(sorted(set(grp) - {""}))}
    df["grp"] = [codes.get(g, -1) for g in grp]
    return df


class Crops(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool, size=(H, W)):
        self.df, self.train, self.size = df.reset_index(drop=True), train, size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.imread(str(CROPS / r["path"]))[:, :, ::-1].astype(np.float32) / 255.0
        if self.train:
            h, w = img.shape[:2]
            s = random.uniform(0.9, 1.0)
            ch, cw = max(8, int(h * s)), max(4, int(w * random.uniform(0.9, 1.0)))
            y0, x0 = random.randint(0, h - ch), random.randint(0, w - cw)
            img = img[y0:y0 + ch, x0:x0 + cw]
            img = np.clip((img - 0.5) * random.uniform(0.8, 1.2) + 0.5 + random.uniform(-0.1, 0.1), 0, 1)
        img = cv2.resize(img, (self.size[1], self.size[0]), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1).astype(np.float32))
        return x, int(r["role_i"]), int(r["d1"]), int(r["d2"]), int(r["grp"]), int(i)


class ClipBatchSampler(Sampler):
    """P clips x K crops per batch."""

    def __init__(self, df: pd.DataFrame, P: int, K: int, steps: int, seed: int = 0):
        self.by = [np.flatnonzero(df["seq"].values == s) for s in sorted(df["seq"].unique())]
        self.P, self.K, self.steps, self.rng = P, K, steps, np.random.default_rng(seed)

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            clips = self.rng.choice(len(self.by), self.P, replace=False)
            yield np.concatenate([self.rng.choice(self.by[c], self.K, replace=len(self.by[c]) < self.K)
                                  for c in clips]).tolist()


class CropModel(nn.Module):
    def __init__(self, pretrained: bool = True, emb: int = 128):
        super().__init__()
        m = osnet_module()
        self.backbone = m.osnet_x1_0(num_classes=1000, pretrained=False)
        if pretrained:
            sd = torch.load(WEIGHTS, map_location="cpu")
            self.backbone.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=False)
        self.backbone.classifier = nn.Identity()
        self.role = nn.Linear(512, len(ROLES))
        self.d1, self.d2 = nn.Linear(512, 11), nn.Linear(512, 11)
        self.emb = nn.Linear(512, emb)

    def forward(self, x):
        f = self.backbone.featuremaps(x)
        f = F.adaptive_avg_pool2d(f, 1).flatten(1)
        f = self.backbone.fc(f) if self.backbone.fc is not None else f
        return {"role": self.role(f), "d1": self.d1(f), "d2": self.d2(f), "emb": F.normalize(self.emb(f), dim=1)}


def supcon(emb, grp, seq_of, tau=0.1):
    """Supervised contrastive loss over anchors with a group, comparisons only within the same clip."""
    keep = grp >= 0
    if keep.sum() < 2:
        return emb.sum() * 0
    e, g, s = emb[keep], grp[keep], seq_of[keep]
    sim = e @ e.t() / tau
    same_clip = s[:, None] == s[None]
    eye = torch.eye(len(e), dtype=torch.bool, device=e.device)
    pos = (g[:, None] == g[None]) & ~eye
    valid = same_clip & ~eye
    sim = sim.masked_fill(~valid, -1e9)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    ok = n_pos > 0
    if not ok.any():
        return emb.sum() * 0
    return -((logp * pos).sum(1)[ok] / n_pos[ok]).mean()


@torch.no_grad()
def evaluate(model, df, device, bs=256, workers=8, size=(H, W)) -> dict:
    from sklearn.cluster import KMeans
    model.eval()
    dl = DataLoader(Crops(df, False, size), batch_size=bs, num_workers=workers)
    role, d1, d2, emb = [], [], [], []
    for x, *_ in dl:
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            o = model(x.to(device, non_blocking=True))
        role.append(o["role"].argmax(1).cpu())
        d1.append(o["d1"].float().softmax(1).cpu())
        d2.append(o["d2"].float().softmax(1).cpu())
        emb.append(o["emb"].float().cpu())
    role, d1, d2, emb = torch.cat(role).numpy(), torch.cat(d1).numpy(), torch.cat(d2).numpy(), torch.cat(emb).numpy()
    model.train()
    out = {"role_acc": float((role == df["role_i"].values).mean())}
    per_role = {r: float((role[df["role_i"].values == i] == i).mean()) for i, r in enumerate(ROLES)
                if (df["role_i"].values == i).any()}
    out["role_recall"] = per_role
    j = df["d1"].values >= 0
    p1, p2 = d1.argmax(1), d2.argmax(1)
    out["jersey_acc"] = float(((p1 == df["d1"].values) & (p2 == df["d2"].values))[j].mean())
    accs = []
    for s, g in df[(df["role"] == "player") & (df["team"] != "")].groupby("seq"):
        idx = g.index.values
        if len(idx) < 4 or g["team"].nunique() < 2:
            continue
        lab = KMeans(2, n_init=5, random_state=0).fit_predict(emb[idx])
        a = np.mean(lab == (g["team"].values == "left"))
        accs.append(max(a, 1 - a))
    out["team_split_acc"] = float(np.mean(accs)) if accs else 0.0
    out["score"] = out["role_acc"] + out["jersey_acc"] + out["team_split_acc"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="c1_osnet_256")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--steps_per_epoch", type=int, default=0, help="0 = crops / batch")
    ap.add_argument("--max_steps", type=int, default=0, help="smoke test: stop after N steps")
    ap.add_argument("--P", type=int, default=8)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--w_team", type=float, default=1.0)
    ap.add_argument("--w_jersey", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval_limit", type=int, default=0, help="smoke test: score the first N select crops")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--exclude_gsrtest", action="store_true", help="leave out the 49 GSR test clips (official benchmark)")
    ap.add_argument("--height", type=int, default=H)
    ap.add_argument("--width", type=int, default=W)
    a = ap.parse_args()
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = RUNS / a.name
    (out / "weights").mkdir(parents=True, exist_ok=True)
    tr, sel = load_table("train"), load_table("select")
    if a.exclude_gsrtest:
        held = {p.name for p in (ROOT / "data" / "gsr" / "test").glob("SNGS-*")}
        assert len(held) == 49, f"expected 49 GSR test clips, found {len(held)}"
        tr = tr[~tr["seq"].isin(held)].reset_index(drop=True)
    if a.eval_limit:
        sel = sel.iloc[:a.eval_limit].reset_index(drop=True)
    seq_codes = {s: i for i, s in enumerate(sorted(tr["seq"].unique()))}
    seq_of_row = torch.tensor(tr["seq"].map(seq_codes).values)
    steps = a.steps_per_epoch or len(tr) // (a.P * a.K)
    model = CropModel().to(device)
    freq = np.bincount(tr["role_i"], minlength=len(ROLES)) + 1
    role_w = torch.tensor((1 / np.sqrt(freq)) / (1 / np.sqrt(freq)).mean(), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=5e-4)
    total = steps * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    start, best, hist = 0, -1.0, []
    if a.resume and (out / "weights" / "last.pt").exists():
        ck = torch.load(out / "weights" / "last.pt", map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best, hist = ck["epoch"] + 1, ck["best"], ck["hist"]
    (out / "args.json").write_text(json.dumps({**vars(a), "train_crops": len(tr), "steps_per_epoch": steps}, indent=1))
    print(f"{len(tr)} train crops, {tr['seq'].nunique()} clips; {steps} steps/epoch; device {device}", flush=True)
    step_all = 0
    for ep in range(start, a.epochs):
        size = (a.height, a.width)
        dl = DataLoader(Crops(tr, True, size), batch_sampler=ClipBatchSampler(tr, a.P, a.K, steps, seed=ep),
                        num_workers=a.workers, pin_memory=True, persistent_workers=False)
        t0, run = time.time(), defaultdict(float)
        for k, (x, role, d1, d2, grp, idx) in enumerate(dl):
            x, role, d1, d2, grp = (v.to(device, non_blocking=True) for v in (x, role, d1, d2, grp))
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                o = model(x)
            l_role = F.cross_entropy(o["role"].float(), role, weight=role_w)
            m = d1 >= 0
            l_j = (F.cross_entropy(o["d1"].float()[m], d1[m]) + F.cross_entropy(o["d2"].float()[m], d2[m])) \
                if m.any() else x.sum() * 0
            l_t = supcon(o["emb"].float(), grp, seq_of_row[idx].to(device))
            loss = l_role + a.w_jersey * l_j + a.w_team * l_t
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            for n, v in (("loss", loss), ("role", l_role), ("jersey", l_j), ("team", l_t)):
                run[n] += float(v)
            step_all += 1
            if (k + 1) % 100 == 0 or k == 0:
                print(f"ep {ep + 1} step {k + 1}/{steps}: " + " ".join(f"{n} {v / (k + 1):.3f}" for n, v in run.items())
                      + f" ({time.time() - t0:.0f} s)", flush=True)
            if a.max_steps and step_all >= a.max_steps:
                break
        ev = evaluate(model, sel, device, workers=a.workers, size=size)
        hist.append({"epoch": ep + 1, **{n: v / max(k + 1, 1) for n, v in run.items()}, **ev})
        print(f"epoch {ep + 1} select: role {ev['role_acc']:.2%} {ev['role_recall']} jersey {ev['jersey_acc']:.2%} "
              f"team split {ev['team_split_acc']:.2%} ({time.time() - t0:.0f} s)", flush=True)
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
              "best": max(best, ev["score"]), "hist": hist}
        torch.save(ck, out / "weights" / "last.pt")
        if ev["score"] > best:
            best = ev["score"]
            torch.save({"model": model.state_dict(), "epoch": ep + 1, "select": ev, "size": size},
                       out / "weights" / "best.pt")
        (out / "history.json").write_text(json.dumps(hist, indent=1))
        if a.max_steps and step_all >= a.max_steps:
            break


if __name__ == "__main__":
    main()
