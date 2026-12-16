"""A small byte-level GPT trained from scratch with TransformerEngine MXFP4 (gfx950) -- the training run of the
te_mxfp4_convergence example. One GPU; prints a torchtitan-style line per step.

    python3 train_te.py [--precision mxfp4|bf16] [--steps 600] [--seed 0] [--hidden 1024] [--layers 8] [--batch 8]

Data: the Python standard library's source files in the container, as bytes (no tokenizer, no download); the seed
sets the initial weights and the order of the chunks. Every Linear is a TransformerEngine module run under its
MXFP4 block-scaling recipe (`--precision bf16`: no TE autocast, the same modules in bf16); attention is torch
SDPA (causal). AdamW, warmup then constant LR,
clip_grad_norm_ 1.0.
"""
import argparse
import glob
import math
import os
import random
import sys
import sysconfig
import time

import torch                                   # before transformer_engine: the other order aborts in this image
import torch.nn.functional as F
import transformer_engine.pytorch as te
from transformer_engine.common import recipe


def corpus(seq, limit):
    buf = bytearray()
    for f in sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "**", "*.py"), recursive=True)):
        try:
            with open(f, "rb") as fh:
                buf += fh.read()
        except OSError:
            continue
        if len(buf) >= seq * limit:
            break
    return [bytes(buf[i:i + seq + 1]) for i in range(0, len(buf) - seq - 1, seq)]


class Block(torch.nn.Module):
    def __init__(self, h, heads):
        super().__init__()
        self.heads = heads
        self.qkv = te.LayerNormLinear(h, 3 * h, bias=False)
        self.proj = te.Linear(h, h, bias=False)
        # LayerNormMLP's MXFP4 backward fails in this TE build (missing column-wise FP4 data): two modules instead
        self.fc1 = te.LayerNormLinear(h, 4 * h, bias=False)
        self.fc2 = te.Linear(4 * h, h, bias=False)

    def forward(self, x):
        b, s, h = x.shape
        q, k, v = self.qkv(x).view(b, s, 3, self.heads, h // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, s, h)
        x = x + self.proj(a)
        return x + self.fc2(F.gelu(self.fc1(x)))


class GPT(torch.nn.Module):
    def __init__(self, h, layers, heads, seq):
        super().__init__()
        self.embed = torch.nn.Embedding(256, h)
        self.pos = torch.nn.Parameter(torch.zeros(seq, h))
        self.layers = torch.nn.ModuleList(Block(h, heads) for _ in range(layers))
        self.norm = torch.nn.LayerNorm(h)
        self.head = torch.nn.Linear(h, 256, bias=False)

    def forward(self, x):
        y = self.embed(x) + self.pos[: x.shape[1]]
        for blk in self.layers:
            y = blk(y)
        return self.head(self.norm(y))


def fp4_autocast(rec):
    if rec is None:
        import contextlib
        return contextlib.nullcontext()
    if hasattr(te, "fp8_autocast"):
        return te.fp8_autocast(enabled=True, fp8_recipe=rec)
    return te.autocast(enabled=True, recipe=rec)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--precision", choices=("mxfp4", "bf16"), default="mxfp4")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=50)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    model = GPT(a.hidden, a.layers, a.heads, a.seq).cuda().to(torch.bfloat16)
    chunks = corpus(a.seq, a.batch * max(a.steps, 1) + 64)
    order = list(range(len(chunks)))
    random.Random(a.seed).shuffle(order)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    rec = recipe.MXFP4BlockScaling() if a.precision == "mxfp4" else None
    print("train: %d chunks, seed %d, %d steps, %s" % (len(chunks), a.seed, a.steps, a.precision), flush=True)
    t0 = time.time()
    for step in range(a.steps):
        idx = [order[(step * a.batch + j) % len(order)] for j in range(a.batch)]
        xy = torch.tensor([list(chunks[i]) for i in idx], device="cuda")
        x, y = xy[:, :-1], xy[:, 1:]
        with fp4_autocast(rec):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1))
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        lv, gv = loss.item(), gn.item()
        print("step: %d  loss: %.5f  grad_norm: %.5f" % (step, lv, gv), flush=True)
        if not math.isfinite(lv):
            print("Loss is not finite", flush=True)
            break
    print("RESULT steps=%d seconds=%.0f" % (a.steps, time.time() - t0), flush=True)


if __name__ == "__main__":
    sys.exit(main())
