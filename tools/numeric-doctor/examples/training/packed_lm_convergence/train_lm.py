"""A small byte-level GPT trained from scratch on packed documents (one gfx950 GPU).

Documents (the Python standard library's source files in the image, as bytes) are packed into rows; each token
attends causally within its own document only (document masking). --attn picks how that mask is applied:

  flex   torch.nn.attention.flex_attention, compiled, with a BlockMask built from the rows' document ids
  sdpa   torch.nn.functional.scaled_dot_product_attention with the same mask as a dense boolean tensor

The sequence length warms up from 256 to --seq bytes over the first --seq-warmup steps.

Prints `step: N  seq: L  loss: x  grad_norm: y` every 10 steps, `eval: N  loss: x` every --eval-every steps
(held-out files, full length) and a final `done:` line.
"""
import argparse, math, os, random, sysconfig, time, zlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

p = argparse.ArgumentParser()
p.add_argument("--attn", choices=("flex", "sdpa"), default="flex")
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--seq", type=int, default=2048)
p.add_argument("--seq-warmup", type=int, default=300)
p.add_argument("--dim", type=int, default=256)
p.add_argument("--heads", type=int, default=16)
p.add_argument("--layers", type=int, default=6)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--warmup", type=int, default=100)
p.add_argument("--eval-every", type=int, default=250)
p.add_argument("--eval-batches", type=int, default=8)
args = p.parse_args()

dev = torch.device("cuda")
torch.manual_seed(args.seed)
random.seed(args.seed)

# ---- data: stdlib sources, packed with document ids ------------------------------------------------------------
root = sysconfig.get_paths()["stdlib"]
files = []
for d, _, names in os.walk(root):
    if "site-packages" in d or "dist-packages" in d:
        continue
    for n in names:
        if n.endswith(".py"):
            files.append(os.path.join(d, n))
files.sort()
train_docs, eval_docs = [], []
for f in files:
    try:
        b = open(f, "rb").read()
    except OSError:
        continue
    if len(b) < 64:
        continue
    (eval_docs if zlib.crc32(os.path.relpath(f, root).encode()) % 20 == 0 else train_docs).append(b)
print(f"data: {len(train_docs)} train / {len(eval_docs)} eval files from {root}, "
      f"{sum(map(len, train_docs)) / 1e6:.1f} MB train", flush=True)


class Packed:
    """Rows of packed documents: each of the `batch` rows reads its own endless stream of shuffled documents; a
    document longer than the rest of a row continues in the next one. next(L) returns L+1 bytes per row."""

    def __init__(self, docs, seed):
        self.rng, self.docs, self.did = random.Random(seed), docs, 0
        self.streams = [([], []) for _ in range(args.batch)]

    def _fill(self, tok, doc, n):
        while len(tok) < n:
            b = self.docs[self.rng.randrange(len(self.docs))]
            self.did += 1
            tok.extend(b)
            doc.extend([self.did] * len(b))

    def next(self, L):
        ts, ds = [], []
        for tok, doc in self.streams:
            self._fill(tok, doc, L + 1)
            ts.append(tok[: L + 1]); ds.append(doc[: L + 1])
            del tok[:L], doc[:L]
        t, d = torch.tensor(ts, dtype=torch.long), torch.tensor(ds, dtype=torch.int32)
        return t[:, :-1].to(dev), t[:, 1:].to(dev), d[:, :-1].to(dev)


def seq_len(step):
    """Sequence-length warmup: 256, 512, ... up to --seq over the first --seq-warmup steps, then --seq."""
    n = max(1, round(math.log2(args.seq / 256)))
    if step >= args.seq_warmup:
        return args.seq
    return min(args.seq, 256 * 2 ** (step * n // args.seq_warmup))


# ---- model --------------------------------------------------------------------------------------------------
# flex_attention compiled once for the whole run. Kernel config tuned for this model's head size (16) on MI350X:
# ~1.4x faster training steps than Inductor's default config (24 vs 34 ms per full-length step).
FLEX_KERNEL_OPTIONS = {"num_warps": 2}
flex = torch.compile(flex_attention)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, mask):
        B, S, C = x.shape
        q, k, v = self.qkv(x).view(B, S, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        if args.attn == "flex":
            y = flex(q, k, v, block_mask=mask, kernel_options=FLEX_KERNEL_OPTIONS)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(y.transpose(1, 2).reshape(B, S, C))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, mask):
        x = x + self.attn(self.ln1(x), mask)
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(256, args.dim)
        self.pos = nn.Embedding(args.seq, args.dim)
        self.blocks = nn.ModuleList(Block(args.dim, args.heads) for _ in range(args.layers))
        self.ln = nn.LayerNorm(args.dim)
        self.head = nn.Linear(args.dim, 256, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x, mask):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        for b in self.blocks:
            h = b(h, mask)
        return self.head(self.ln(h))


doc_ids = torch.zeros(args.batch, args.seq, dtype=torch.int32, device=dev)  # this batch's document ids


def same_doc_causal(b, h, q, kv):
    return (q >= kv) & (doc_ids[b, q] == doc_ids[b, kv])


def make_mask(doc):
    L = doc.shape[1]
    if args.attn == "flex":
        doc_ids[:, :L].copy_(doc)
        return create_block_mask(same_doc_causal, args.batch, None, L, L, device=dev)
    causal = torch.ones(L, L, dtype=torch.bool, device=dev).tril()
    return (causal & (doc[:, :, None] == doc[:, None, :]))[:, None]


model = GPT().to(dev)
decay = [p_ for n, p_ in model.named_parameters() if p_.dim() >= 2]
no_decay = [p_ for n, p_ in model.named_parameters() if p_.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps))))
print(f"model: {sum(p_.numel() for p_ in model.parameters()) / 1e6:.2f} M parameters, attn={args.attn}, "
      f"batch {args.batch} x {args.seq}, seed {args.seed}, torch {torch.__version__}", flush=True)


def evaluate():
    model.eval()
    it, tot = Packed(eval_docs, 1234), 0.0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(args.eval_batches):
            x, y, d = it.next(args.seq)
            tot += F.cross_entropy(model(x, make_mask(d)).float().view(-1, 256), y.view(-1)).item()
    model.train()
    return tot / args.eval_batches


data = Packed(train_docs, args.seed)
losses, t0 = [], time.time()
for step in range(args.steps):
    x, y, d = data.next(seq_len(step))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = F.cross_entropy(model(x, make_mask(d)).float().view(-1, 256), y.view(-1))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
    losses.append(loss.item())
    if step == args.steps - 200:
        t_tail = time.time()
    if step % 10 == 0 or step == args.steps - 1:
        print(f"step: {step}  seq: {x.shape[1]}  loss: {losses[-1]:.4f}  grad_norm: {gn.item():.4f}", flush=True)
    if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
        ev = evaluate()
        print(f"eval: {step + 1}  loss: {ev:.4f}", flush=True)
tail = losses[-200:]
ms = (time.time() - t_tail) * 1000 / 200 if args.steps > 200 else float("nan")
print(f"done: attn={args.attn} seed={args.seed} steps={args.steps} time={time.time() - t0:.0f}s ({ms:.1f} ms/step at full length) "
      f"mean loss of the last {len(tail)} steps {sum(tail) / len(tail):.4f} eval loss {ev:.4f}", flush=True)
