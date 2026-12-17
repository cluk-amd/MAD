"""A small byte-level decoder (post-norm residual blocks with RMSNorm, as in the original Transformer) trained from
scratch on Python source files, on one GPU. Each block computes x = RMSNorm(x + sublayer(x)), twice (causal
attention, MLP).

  --norm fused   the add + RMSNorm through aiter's fused Triton kernel (rmsnorm2d_fwd_with_add), the fast path
  --norm torch   x + sublayer(x), then the RMSNorm in plain PyTorch (the reference)

Prints the training loss, the grad norm and a held-out loss / next-byte accuracy."""
import argparse, hashlib, importlib.util, math, os, random, time, zlib
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--norm", choices=("fused", "torch"), default="fused")
p.add_argument("--steps", type=int, default=2500)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--seq", type=int, default=512)
p.add_argument("--dim", type=int, default=512)
p.add_argument("--heads", type=int, default=8)
p.add_argument("--layers", type=int, default=6)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--warmup", type=int, default=300)
p.add_argument("--eval-every", type=int, default=500)
p.add_argument("--eval-batches", type=int, default=16)
p.add_argument("--log-every", type=int, default=25)
args = p.parse_args()
dev = "cuda"
print(f"torch {torch.__version__}  device {torch.cuda.get_device_name()}  args {vars(args)}", flush=True)
if args.norm == "fused":
    from aiter.ops.triton.normalization.rmsnorm import rmsnorm2d_fwd_with_add

# ---- data: the .py files of the vllm package in the image (sorted by path); 5% of the files held out by name hash
root = importlib.util.find_spec("vllm").submodule_search_locations[0]
files = []
for d, dn, fn in os.walk(root):
    dn[:] = sorted(x for x in dn if x != "__pycache__")
    files += [os.path.join(d, f) for f in sorted(fn) if f.endswith(".py")]
files.sort()
train_docs, val_docs = [], []
for f in files:
    b = open(f, "rb").read()
    if len(b) < args.seq + 1:
        continue
    rel = os.path.relpath(f, root)
    (val_docs if zlib.crc32(rel.encode()) % 20 == 0 else train_docs).append(b)
digest = hashlib.sha256(b"".join(train_docs) + b"|" + b"".join(val_docs)).hexdigest()[:16]
print(f"data: {len(train_docs)} train files ({sum(map(len, train_docs)) / 1e6:.1f} MB), {len(val_docs)} held-out "
      f"files ({sum(map(len, val_docs)) / 1e6:.2f} MB), sha256 {digest}", flush=True)
def batch(docs, rng):
    """random 513-byte windows of random files: input bytes and the next byte at every position"""
    rows = []
    for _ in range(args.batch):
        d = docs[rng.randrange(len(docs))]
        s = rng.randrange(len(d) - args.seq)
        rows.append(list(d[s: s + args.seq + 1]))
    t = torch.tensor(rows, device=dev)
    return t[:, :-1], t[:, 1:]


# ---- model
class AddNorm(nn.Module):
    """RMSNorm(x + s), the post-norm residual"""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x, s):
        B, T, C = x.shape
        if args.norm == "fused":
            s2 = s.reshape(B * T, C).contiguous()
            x2 = x.reshape(B * T, C).to(s2.dtype).contiguous()
            out, res_out = torch.empty_like(s2), torch.empty_like(s2)
            y = rmsnorm2d_fwd_with_add(out, s2, x2, res_out, self.w.to(s2.dtype), self.eps)
            return y.view(B, T, C)
        h = (x.float() + s.float())
        return (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps) * self.w).to(s.dtype)


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h, self.hd = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.o = nn.Linear(dim, dim)
        self.n1, self.n2 = AddNorm(dim), AddNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
        x = self.n1(x, self.o(a))
        return self.n2(x, self.mlp(x))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(256, args.dim)
        self.pos = nn.Embedding(args.seq, args.dim)
        self.n0 = nn.LayerNorm(args.dim)
        self.blocks = nn.ModuleList(Block(args.dim, args.heads) for _ in range(args.layers))
        self.head = nn.Linear(args.dim, 256)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, idx):
        x = self.n0(self.tok(idx) + self.pos.weight[: idx.shape[1]])
        for b in self.blocks:
            x = b(x)
        return self.head(x)


torch.manual_seed(args.seed)
model = Decoder().to(dev)
print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, {args.layers} post-norm blocks, "
      f"norm {args.norm}", flush=True)
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.98))


def lr_at(step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def loss_of(x, y):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)
    logits = logits.float().view(-1, 256)
    return F.cross_entropy(logits, y.reshape(-1)), logits


@torch.no_grad()
def evaluate():
    model.eval()
    rng = random.Random(777)  # the same held-out batches every time, every seed
    tot, hit, n = 0.0, 0, 0
    for _ in range(args.eval_batches):
        x, y = batch(val_docs, rng)
        l, logits = loss_of(x, y)
        tot += l.item()
        hit += (logits.argmax(1) == y.reshape(-1)).sum().item()
        n += y.numel()
    model.train()
    return tot / args.eval_batches, hit / n


rng = random.Random(args.seed)
losses, t0 = [], time.time()
for step in range(args.steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    x, y = batch(train_docs, rng)
    loss, _ = loss_of(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    losses.append(loss.item())
    if step % args.log_every == 0 or step == args.steps - 1:
        print(f"step: {step}  loss: {losses[-1]:.4f}  grad_norm: {gn.item():.4f}  lr: {lr_at(step):.2e}  "
              f"t: {time.time() - t0:.0f}s", flush=True)
    if (step + 1) % args.eval_every == 0 and step != args.steps - 1:
        vl, va = evaluate()
        print(f"eval: step {step}  val_loss: {vl:.4f}  val_acc: {va:.4f}", flush=True)
vl, va = evaluate()
tail = losses[-200:]
print(f"done: steps {args.steps} seed {args.seed} norm {args.norm}  mean loss of the last 200 steps "
      f"{sum(tail) / len(tail):.4f}  val_loss {vl:.4f}  val_acc {va:.4f}  time {time.time() - t0:.0f}s", flush=True)
