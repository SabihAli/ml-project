"""
reader.py -- the SoccerNet jersey-number readers of Koshkina & Elder (CVPRW 2024, github.com/mkoshkina/jersey-number-pipeline,
CC BY-NC 3.0: non-commercial), without their Lightning / conda stack:

  Legibility   ResNet-34, P(number readable) for a whole player crop (resized 256 x 256, ImageNet normalisation)
  NumberReader PARSeq fine-tuned on SoccerNet: text + per-character confidence for a torso crop (their pose-guided crop is
               replaced by a fixed torso box, see torso())

The checkpoints are pickles. They are loaded with a restricted unpickler: only tensors, OrderedDict and two stand-ins for the
Lightning scheduler state (`getattr`, `SWALR`) can be created, so loading cannot run code.
Needs timm 0.9.5 (PARSeq's pin) from EXT/pylib, kept out of the project venv.
"""
from __future__ import annotations

import collections
import importlib.util
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

EXT = Path("G:/Sabih/ext")
REPO = EXT / "jersey-number-pipeline"
LEG_W = REPO / "models/legibility_resnet34_soccer_20240215.pth"
STR_W = REPO / "models/parseq_epoch=24-step=2575-val_accuracy=95.6044-val_NED=96.3255.ckpt"
sys.path.insert(0, str(EXT / "pylib"))


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        pass


class _Unpickler(pickle.Unpickler):
    ALLOWED = {("collections", "OrderedDict"): collections.OrderedDict}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return self.ALLOWED[module, name]
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            import torch._utils
            return torch._utils._rebuild_tensor_v2
        if module == "torch" and name.endswith("Storage"):
            return getattr(torch, name)
        if (module, name) in (("__builtin__", "getattr"), ("builtins", "getattr")):
            return lambda *a: _Stub
        if (module, name) == ("torch.optim.swa_utils", "SWALR"):
            return _Stub
        raise pickle.UnpicklingError(f"refused: {module}.{name}")


class _SafePickle:
    Unpickler = _Unpickler
    load = pickle.load


def safe_load(path):
    return torch.load(path, map_location="cpu", pickle_module=_SafePickle, weights_only=False)


class Legibility:
    def __init__(self, device="cuda"):
        import torchvision
        m = torchvision.models.resnet34()
        m.fc = nn.Linear(m.fc.in_features, 1)
        sd = torch.load(LEG_W, map_location="cpu", weights_only=True)
        m.load_state_dict({k.replace("model_ft.", ""): v for k, v in sd.items()})
        self.m, self.dev = m.to(device).eval(), device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, crops_rgb):
        """List of HxWx3 uint8 RGB crops -> P(legible) each."""
        import torch.nn.functional as F
        x = torch.stack([F.interpolate(torch.from_numpy(c).permute(2, 0, 1)[None].float(), (256, 256), mode="bilinear",
                                       antialias=True, align_corners=False)[0] for c in crops_rgb]).to(self.dev) / 255
        return torch.sigmoid(self.m((x - self.mean) / self.std)).flatten().cpu().numpy()


def _modules():
    spec = importlib.util.spec_from_file_location("parseq_modules", REPO / "str/parseq/strhub/models/parseq/modules.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class NumberReader(nn.Module):
    """PARSeq inference (autoregressive decode + refinement), weights from the SoccerNet fine-tune."""

    def __init__(self, device="cuda"):
        super().__init__()
        ck = safe_load(STR_W)
        hp = dict(ck["hyper_parameters"])
        M = _modules()
        self.hp = hp
        charset = hp["charset_train"]          # the tokenizer is built on the training charset
        self.itos = ("[E]",) + tuple(charset) + ("[B]", "[P]")
        self.eos_id, self.bos_id, self.pad_id = 0, len(charset) + 1, len(charset) + 2
        self.max_len, self.refine_iters, self.decode_ar = hp["max_label_length"], hp["refine_iters"], hp["decode_ar"]
        d = hp["embed_dim"]
        self.img_size = tuple(hp["img_size"])
        self.encoder = M.Encoder(self.img_size, hp["patch_size"], embed_dim=d, depth=hp["enc_depth"],
                                 num_heads=hp["enc_num_heads"], mlp_ratio=hp["enc_mlp_ratio"])
        self.decoder = M.Decoder(M.DecoderLayer(d, hp["dec_num_heads"], d * hp["dec_mlp_ratio"], hp["dropout"]),
                                 num_layers=hp["dec_depth"], norm=nn.LayerNorm(d))
        self.head = nn.Linear(d, len(self.itos) - 2)
        self.text_embed = M.TokenEmbedding(len(self.itos), d)
        self.pos_queries = nn.Parameter(torch.zeros(1, self.max_len + 1, d))
        missing, unexpected = self.load_state_dict(ck["state_dict"], strict=False)
        assert not missing and not unexpected, (missing, unexpected)
        self.dev = device
        self.to(device).eval()

    def _decode(self, tgt, memory, tgt_mask=None, tgt_padding_mask=None, tgt_query=None, tgt_query_mask=None):
        N, L = tgt.shape
        null_ctx = self.text_embed(tgt[:, :1])
        tgt_emb = torch.cat([null_ctx, self.pos_queries[:, :L - 1] + self.text_embed(tgt[:, 1:])], dim=1)
        if tgt_query is None:
            tgt_query = self.pos_queries[:, :L].expand(N, -1, -1)
        return self.decoder(tgt_query, tgt_emb, memory, tgt_query_mask, tgt_mask, tgt_padding_mask)

    @torch.no_grad()
    def forward(self, images):
        bs, n = images.shape[0], self.max_len + 1
        memory = self.encoder(images)
        pq = self.pos_queries[:, :n].expand(bs, -1, -1)
        tgt_mask = query_mask = torch.triu(torch.full((n, n), float("-inf"), device=images.device), 1)
        tgt_in = torch.full((bs, n), self.pad_id, dtype=torch.long, device=images.device)
        tgt_in[:, 0] = self.bos_id
        logits = []
        for i in range(n):
            j = i + 1
            out = self._decode(tgt_in[:, :j], memory, tgt_mask[:j, :j], tgt_query=pq[:, i:j], tgt_query_mask=query_mask[i:j, :j])
            p = self.head(out)
            logits.append(p)
            if j < n:
                tgt_in[:, j] = p.squeeze(1).argmax(-1)
                if (tgt_in == self.eos_id).any(-1).all():
                    break
        logits = torch.cat(logits, 1)
        if self.refine_iters:
            query_mask = query_mask.clone()
            query_mask[torch.triu(torch.ones(n, n, dtype=torch.bool, device=images.device), 2)] = 0
            bos = torch.full((bs, 1), self.bos_id, dtype=torch.long, device=images.device)
            for _ in range(self.refine_iters):
                tgt_in = torch.cat([bos, logits[:, :-1].argmax(-1)], 1)
                pad = (tgt_in == self.eos_id).int().cumsum(-1) > 0
                out = self._decode(tgt_in, memory, tgt_mask, pad, tgt_query=pq, tgt_query_mask=query_mask[:, :tgt_in.shape[1]])
                logits = self.head(out)
        return logits

    @torch.no_grad()
    def read(self, crops_rgb):
        """List of RGB uint8 crops -> [(text, confidence)], confidence = product of the character and end-token probabilities."""
        import torch.nn.functional as F
        x = torch.stack([F.interpolate(torch.from_numpy(c).permute(2, 0, 1)[None].float(), self.img_size, mode="bicubic",
                                       align_corners=False)[0] for c in crops_rgb]).to(self.dev) / 255
        probs = self((x - 0.5) / 0.5)[:, :3, :11].softmax(-1)   # as the paper: end token + digits, at most 2 digits
        out = []
        for dist in probs:
            p, ids = dist.max(-1)
            ids = ids.tolist()
            e = ids.index(self.eos_id) if self.eos_id in ids else len(ids)
            out.append(("".join(self.itos[i] for i in ids[:e]), float(p[:e + 1].prod())))
        return out


def torso(frame_bgr, ltrb, top=0.12, bottom=0.55, side=0.12):
    """Fixed torso box (shoulders to hips) instead of the paper's pose-guided crop. RGB uint8 or None."""
    l, t, r, b = ltrb
    w, h = r - l, b - t
    x0, x1 = int(max(0, l + side * w)), int(min(frame_bgr.shape[1], r - side * w))
    y0, y1 = int(max(0, t + top * h)), int(min(frame_bgr.shape[0], t + bottom * h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return np.ascontiguousarray(frame_bgr[y0:y1, x0:x1, ::-1])


def full(frame_bgr, ltrb):
    l, t, r, b = (int(round(v)) for v in ltrb)
    l, t, r, b = max(0, l), max(0, t), min(frame_bgr.shape[1], r), min(frame_bgr.shape[0], b)
    if r - l < 4 or b - t < 8:
        return None
    return np.ascontiguousarray(frame_bgr[t:b, l:r, ::-1])


class Pose:
    """Torso crop as the paper's: box around both shoulders and both hips (COCO keypoints 5, 6, 11, 12, confidence >= 0.4),
    PADDING px on the sides and the top. Ultralytics yolo11n-pose (G:/Sabih/ext/pose) instead of their ViTPose; run on each
    player crop with a margin, the person nearest the crop centre."""
    PADDING, CONF = 5, 0.4

    def __init__(self, device="cuda:0", imgsz=256):
        from ultralytics import YOLO
        self.m, self.dev, self.imgsz = YOLO(str(EXT / "pose/yolo11n-pose.pt")), device, imgsz

    def torso(self, frame_bgr, boxes, margin=0.15):
        """[ltrb] of one frame -> [RGB torso crop or None]."""
        H, W = frame_bgr.shape[:2]
        crops, offs = [], []
        for l, t, r, b in boxes:
            mx, my = margin * (r - l), margin * (b - t)
            x0, y0, x1, y1 = int(max(0, l - mx)), int(max(0, t - my)), int(min(W, r + mx)), int(min(H, b + my))
            crops.append(frame_bgr[y0:y1, x0:x1])
            offs.append((x0, y0, (l + r) / 2, (t + b) / 2))
        out = [None] * len(boxes)
        if not crops:
            return out
        res = self.m.predict(crops, imgsz=self.imgsz, conf=0.2, device=self.dev, half=True, verbose=False)
        for i, (rz, (x0, y0, cx, cy)) in enumerate(zip(res, offs)):
            if rz.keypoints is None or not len(rz.boxes):
                continue
            bx = rz.boxes.xywh.cpu().numpy()
            j = int(np.argmin(np.hypot(bx[:, 0] + x0 - cx, bx[:, 1] + y0 - cy)))
            kp = rz.keypoints.data[j].cpu().numpy()                      # 17 x (x, y, conf), crop pixels
            pts = kp[[6, 5, 11, 12]]
            pts = pts[pts[:, 2] >= self.CONF]
            if len(pts) < 2:
                continue
            xa, xb = pts[:, 0].min() - self.PADDING + x0, pts[:, 0].max() + self.PADDING + x0
            ya, yb = pts[:, 1].min() - self.PADDING + y0, pts[:, 1].max() + y0
            xa, ya, xb, yb = int(max(0, xa)), int(max(0, ya)), int(min(W, xb)), int(min(H, yb))
            if xb - xa >= 4 and yb - ya >= 4:
                out[i] = np.ascontiguousarray(frame_bgr[ya:yb, xa:xb, ::-1])
        return out
