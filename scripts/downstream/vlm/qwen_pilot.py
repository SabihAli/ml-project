"""
qwen_pilot.py -- local VLM pilot: Qwen3-VL-8B-Instruct (Apache-2.0; weights in G:/Sabih/ext/models, transformers 5.x in
G:/Sabih/ext/pylib_qwen, outside the project venv) on GSR's own boxes, so only the model's judgement is measured.

Same 200 frames as pilot.py (Ultralytics VLM). Each person box is cut with a 10% margin and upscaled to 256 px tall.
  roles    "player / goalkeeper / referee / other?" per crop; per-class precision / recall vs GSR
  numbers  "jersey number or none?" per crop; GSR numbers are per track (hidden numbers count as wrong), so per-crop accuracy
           is a lower bound; also accuracy on crops where the model gives a number
Answers cached in data/outputs/downstream/vlm/qwen_cache.json.

    python scripts/downstream/vlm/qwen_pilot.py --frames 200
"""
import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "G:/Sabih/ext/pylib_qwen")
sys.path.insert(0, str(Path(__file__).parent))
import pilot  # noqa: E402

MODEL = "G:/Sabih/ext/models/Qwen3-VL-8B-Instruct"
OUT = pilot.OUT
Q_ROLE = ("This is a person cut out of a football (soccer) broadcast frame. Is this person an outfield player, a goalkeeper, "
          "or a referee (including assistant referees)? If none of these, say other. Answer with exactly one word: player, "
          "goalkeeper, referee, or other.")
Q_NUM = ("This is a player cut out of a football (soccer) broadcast frame. What jersey number is printed on the player's shirt? "
         "Answer with the number only. If no number is visible or readable, answer none.")
ROLES = ("player", "goalkeeper", "referee", "other")


class Qwen:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        self.m = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda:0", use_kernels=False).eval()
        self.p = AutoProcessor.from_pretrained(MODEL)
        self.p.tokenizer.padding_side = "left"

    def ask(self, images, question, max_new_tokens=6):
        from PIL import Image
        msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}] for _ in images]
        text = [self.p.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        ims = [Image.fromarray(i) for i in images]
        x = self.p(text=text, images=ims, return_tensors="pt", padding=True).to("cuda:0")
        with self.torch.no_grad():
            y = self.m.generate(**x, max_new_tokens=max_new_tokens, do_sample=False)
        return [s.strip().lower() for s in self.p.batch_decode(y[:, x["input_ids"].shape[1]:], skip_special_tokens=True)]


def crop(im, b, h=256):
    l, t, r, bt = b
    mx, my = 0.1 * (r - l), 0.1 * (bt - t)
    x0, y0, x1, y1 = int(max(0, l - mx)), int(max(0, t - my)), int(min(im.shape[1], r + mx)), int(min(im.shape[0], bt + my))
    c = im[y0:y1, x0:x1, ::-1]
    if c.shape[0] < 8 or c.shape[1] < 4:
        return None
    s = h / c.shape[0]
    return np.ascontiguousarray(cv2.resize(c, (max(16, int(c.shape[1] * s)), h), interpolation=cv2.INTER_CUBIC))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    cache_f = OUT / "qwen_cache.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    items = []                                           # (key, crop, gt role, gt jersey)
    for s, img, gt in pilot.frames(a.frames):
        im = cv2.imread(str(img))
        for k, (r, j, b) in enumerate(gt):
            if r == "ball":
                continue
            c = crop(im, b)
            if c is not None:
                items.append((f"{img.name}|{s}|{k}", c, r, j))
    q, t0 = None, time.time()
    for task, question, ntok in (("role", Q_ROLE, 4), ("num", Q_NUM, 5)):
        todo = [it for it in items if f"{task}|{it[0]}" not in cache]
        if todo and q is None:
            q = Qwen()
        for i in range(0, len(todo), a.batch):
            ch = todo[i:i + a.batch]
            for it, ans in zip(ch, q.ask([c for _, c, _, _ in ch], question, ntok)):
                cache[f"{task}|{it[0]}"] = ans
            if (i // a.batch) % 10 == 0:
                print(f"  {task} {i + len(ch)}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
                cache_f.write_text(json.dumps(cache))
        cache_f.write_text(json.dumps(cache))
    rc, conf, nc = Counter(), Counter(), Counter()
    for key, _, r, j in items:
        ans = cache[f"role|{key}"]
        pr = next((x for x in ROLES if x in ans), "other")
        gr = r if r in ROLES else "other"
        rc["gt", gr] += 1
        rc["pred", pr] += 1
        rc["tp", pr] += pr == gr
        conf[gr, pr] += 1
        if r in ("player", "goalkeeper"):
            m = re.search(r"\d{1,2}", cache[f"num|{key}"])
            n = m.group() if m else None
            nc["crops"] += 1
            nc["gt_num"] += bool(j)
            nc["answered"] += n is not None
            if n is not None and j:
                nc["answered_gt"] += 1
                nc["right"] += n == str(j)
    L = [f"# Qwen3-VL-8B-Instruct on {a.frames} GSR frames, GSR's own boxes ({len(items)} person crops)", "",
         "## Roles (one question per crop)", "", "| class | precision | recall | GSR boxes |", "|---|---|---|---|"]
    for r in ROLES[:3]:
        L.append(f"| {r} | {rc['tp', r] / max(1, rc['pred', r]):.1%} | {rc['tp', r] / max(1, rc['gt', r]):.1%} | {rc['gt', r]} |")
    L += ["", "Confusion (GSR -> Qwen): " + ", ".join(f"{g}->{p} {n}" for (g, p), n in sorted(conf.items()) if g != p), "",
          "## Jersey numbers (player / goalkeeper crops)", "",
          f"- crops {nc['crops']}, with a GSR number {nc['gt_num']}; Qwen gives a number on {nc['answered']} "
          f"({nc['answered'] / max(1, nc['crops']):.1%})",
          f"- of answered crops with a GSR number ({nc['answered_gt']}): **{nc['right'] / max(1, nc['answered_gt']):.1%} right**"]
    md = "\n".join(L)
    print(md)
    (OUT / "qwen_pilot.md").write_text(md + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
