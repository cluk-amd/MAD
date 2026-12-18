"""Next-block choice by likelihood: a small byte-level causal transformer reads 192 bytes of Python source and scores
K candidate continuations (the true next bytes and K-1 blocks taken from other files) by their sequence
log-likelihood; it is trained with a cross-entropy over the K candidate scores (a sequence-level, multiple-choice
objective). Data: the Python standard library's source files in the image.

  --score fused   per-candidate NLL from the team's fused sequence-NLL kernel (seq_kernels.py), the fast path
  --score torch   the same NLL with a masked torch.sum (the reference)

Prints `step: N  loss: x  acc: y` every --log-every steps, `eval: ...` every --eval-every steps and a final `done:`
line with the mean training loss of the last 200 steps and the held-out loss / choice accuracy."""
import argparse, hashlib, math, os, random, sysconfig, time, zlib
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--score", choices=("fused", "torch"), default="fused")
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lr", type=float, default=6e-4)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--k", type=int, default=4)
p.add_argument("--ctx", type=int, default=192)
p.add_argument("--cand", type=int, default=96)
p.add_argument("--dim", type=int, default=256)
p.add_argument("--layers", type=int, default=4)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--eval-every", type=int, default=500)
p.add_argument("--log-every", type=int, default=100)
args = p.parse_args()
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
print(f"torch {torch.__version__}  device {torch.cuda.get_device_name()}  args {vars(args)}", flush=True)
if args.score == "fused":
    from seq_kernels import seq_nll

root = sysconfig.get_paths()["stdlib"]
files = []
for d, dn, fn in os.walk(root):
    dn[:] = sorted(x for x in dn if x not in ("__pycache__", "site-packages", "dist-packages", "test", "tests"))
    files += [os.path.join(d, f) for f in sorted(fn) if f.endswith(".py")]
files.sort()
L = args.ctx + args.cand
tr, va = [], []
for f in files:
    b = open(f, "rb").read()
    if len(b) > 4 * L:
        (va if zlib.crc32(os.path.relpath(f, root).encode()) % 20 == 0 else tr).append(b)
print(f"data: {len(tr)} train files, {len(va)} held-out files, sha256 "
      f"{hashlib.sha256(b''.join(tr) + b'|' + b''.join(va)).hexdigest()[:16]}", flush=True)


def batch(docs, rng, n):
    """n items: K sequences each (context + candidate); the true continuation is at a random position."""
    seqs, lens, tgt = [], [], []
    for _ in range(n):
        d = docs[rng.randrange(len(docs))]
        s = rng.randrange(len(d) - L)
        ctx = list(d[s: s + args.ctx])
        cands = [list(d[s + args.ctx: s + L])]
        while len(cands) < args.k:
            o = docs[rng.randrange(len(docs))]
            if o is d:
                continue
            u = rng.randrange(len(o) - args.cand)
            cands.append(list(o[u: u + args.cand]))
        pos = rng.randrange(args.k)
        cands[0], cands[pos] = cands[pos], cands[0]
        for c in cands:
            seqs.append(ctx + c)
            lens.append(len(c))
        tgt.append(pos)
    return (torch.tensor(seqs, device=dev), torch.tensor(lens, device=dev, dtype=torch.int32),
            torch.tensor(tgt, device=dev))


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, args.dim)
        self.pos = nn.Parameter(torch.randn(L, args.dim) * 0.02)
        self.blocks = nn.ModuleList(Block(args.dim, args.heads) for _ in range(args.layers))
        self.norm = nn.LayerNorm(args.dim)

    def forward(self, x):
        h = self.emb(x) + self.pos[: x.shape[1]]
        for b in self.blocks:
            h = b(h)
        return self.norm(h) @ self.emb.weight.t()


torch.manual_seed(args.seed)
model = LM().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)


def scores(x, lens):
    logits = model(x[:, :-1]).float()
    lp = torch.log_softmax(logits, -1).gather(-1, x[:, 1:, None]).squeeze(-1)[:, args.ctx - 1:]  # [N, cand]
    if args.score == "fused":
        nll = seq_nll(lp, lens)
    else:
        mask = torch.arange(lp.shape[1], device=dev)[None, :] < lens[:, None]
        nll = -(lp * mask).sum(1)
    return (-nll / lens.float()).view(-1, args.k)  # length-normalised log-likelihood per candidate


@torch.no_grad()
def evaluate():
    rng = random.Random(4242)
    tl, ta = 0.0, 0.0
    for _ in range(10):
        x, lens, y = batch(va, rng, 64)
        s = scores(x, lens)
        tl += F.cross_entropy(s, y).item(); ta += (s.argmax(-1) == y).float().mean().item()
    return tl / 10, ta / 10


rng = random.Random(args.seed)
hist, t0 = [], time.time()
for s_ in range(args.steps):
    lr = args.lr * min(1.0, (s_ + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s_ / args.steps)))
    for g_ in opt.param_groups:
        g_["lr"] = lr
    x, lens, y = batch(tr, rng, args.batch)
    sc = scores(x, lens)
    loss = F.cross_entropy(sc, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    hist.append(loss.item())
    if s_ % args.log_every == 0:
        print(f"step: {s_}  loss: {hist[-1]:.4f}  acc: {(sc.argmax(-1) == y).float().mean().item():.3f}  ({time.time() - t0:.0f} s)",
              flush=True)
    if (s_ + 1) % args.eval_every == 0:
        vl, vacc = evaluate()
        print(f"eval: step {s_ + 1}  val_loss: {vl:.4f}  val_acc: {vacc:.4f}", flush=True)
vl, vacc = evaluate()
print(f"done: score {args.score} seed {args.seed}  train_loss(last200) {sum(hist[-200:]) / len(hist[-200:]):.4f}"
      f"  val_loss {vl:.4f}  val_acc {vacc:.4f}  ({time.time() - t0:.0f} s)", flush=True)
