"""A segment-recurrent byte-level LM (Transformer-XL-style memory, sliding-window attention) trained from scratch on
the PyTorch package's own Python sources, on one GPU. Every batch row reads its own stream of files, one segment
per step; each layer attends over the previous segment (the memory, no gradient) and the current one, through a
sliding window. At the start of a file a row's memory is empty, so rows have different key lengths.

  --attn varlen   torch.nn.attention.varlen.varlen_attn on the packed rows (the fast path, the run in question)
  --attn sdpa     F.scaled_dot_product_attention per row with an explicit boolean window mask (the reference)

Prints the training loss, the grad norm and a held-out loss."""
import argparse, hashlib, math, os, random, time, zlib
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--attn", choices=("varlen", "sdpa"), default="varlen")
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--seg", type=int, default=512)
p.add_argument("--window", type=int, default=384)
p.add_argument("--dim", type=int, default=512)
p.add_argument("--heads", type=int, default=8)
p.add_argument("--layers", type=int, default=6)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--warmup", type=int, default=100)
p.add_argument("--eval-every", type=int, default=500)
p.add_argument("--eval-segs", type=int, default=24)
p.add_argument("--log-every", type=int, default=25)
args = p.parse_args()
dev = "cuda"
print(f"torch {torch.__version__}  device {torch.cuda.get_device_name()}  args {vars(args)}", flush=True)
if args.attn == "varlen":
    from torch.nn.attention.varlen import varlen_attn

# ---- data: the .py files of the installed torch package (sorted by path); 5% of the files held out by name hash
root = os.path.dirname(torch.__file__)
files = []
for d, dn, fn in os.walk(root):
    dn[:] = sorted(x for x in dn if x not in ("__pycache__", "testing", "test", "lib", "include", "bin", "share"))
    files += [os.path.join(d, f) for f in sorted(fn) if f.endswith(".py")]
files.sort()
train_docs, val_docs = [], []
for f in files:
    b = open(f, "rb").read()
    if len(b) < 2048:
        continue
    rel = os.path.relpath(f, root)
    (val_docs if zlib.crc32(rel.encode()) % 20 == 0 else train_docs).append(b)
digest = hashlib.sha256(b"".join(train_docs) + b"|" + b"".join(val_docs)).hexdigest()[:16]
print(f"data: {len(train_docs)} train files ({sum(map(len, train_docs)) / 1e6:.1f} MB), {len(val_docs)} held-out "
      f"files ({sum(map(len, val_docs)) / 1e6:.2f} MB), sha256 {digest}", flush=True)


class Streams:
    """batch rows, each reading files one after another (seeded order); next() gives every row's next segment
    (input, target, and whether the row's memory must be reset because a new file starts)"""

    def __init__(self, docs, seed, batch, seg):
        self.docs, self.seg, self.rng = docs, seg, random.Random(seed)
        self.cur = [None] * batch
        self.pos = [0] * batch

    def _new(self, r):
        self.cur[r] = self.docs[self.rng.randrange(len(self.docs))]
        self.pos[r] = 0

    def next(self):
        xs, ys, reset = [], [], []
        for r in range(len(self.cur)):
            fresh = self.cur[r] is None or self.pos[r] + self.seg + 1 > len(self.cur[r])
            if fresh:
                self._new(r)
                while len(self.cur[r]) < self.seg + 1:
                    self._new(r)
            b = self.cur[r][self.pos[r]: self.pos[r] + self.seg + 1]
            self.pos[r] += self.seg
            xs.append(list(b[:-1]))
            ys.append(list(b[1:]))
            reset.append(fresh)
        return (torch.tensor(xs, device=dev), torch.tensor(ys, device=dev), reset)


# ---- model
def rope_tables(n, hd, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, hd, 2, device=dev).float() / hd)
    f = torch.outer(torch.arange(n, device=dev).float(), inv)
    return torch.cos(f), torch.sin(f)


def rope(x, cos, sin):  # x [..., T, H, hd], cos/sin [T, hd/2]
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h, self.hd = heads, dim // heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)

    def forward(self, h, mem, mem_len, cos, sin):
        """h [B, L, C] (current segment), mem [B, L, C] (previous segment, no grad), mem_len[r] in {0, L}"""
        B, L, C = h.shape
        q = self.q(h).view(B, L, self.h, self.hd)
        ctx = torch.cat([mem, h], 1)  # [B, 2L, C]: the memory first, then the segment
        k, v = self.kv(ctx).view(B, 2 * L, 2, self.h, self.hd).unbind(2)
        outs_q, outs_k, outs_v, cu_q, cu_k, max_k = [], [], [], [0], [0], 0
        for r in range(B):
            m = mem_len[r]
            kr, vr = k[r, L - m:], v[r, L - m:]                      # the row's keys: its memory (if any), then itself
            outs_q.append(rope(q[r], cos[m: m + L], sin[m: m + L]))   # query i sits at position m + i
            outs_k.append(rope(kr, cos[: m + L], sin[: m + L]))
            outs_v.append(vr)
            cu_q.append(cu_q[-1] + L)
            cu_k.append(cu_k[-1] + m + L)
            max_k = max(max_k, m + L)
        if args.attn == "varlen":
            cq = torch.tensor(cu_q, device=dev, dtype=torch.int32)
            ck = torch.tensor(cu_k, device=dev, dtype=torch.int32)
            a = varlen_attn(torch.cat(outs_q), torch.cat(outs_k), torch.cat(outs_v), cq, ck, L, max_k,
                            window_size=(args.window, 0))
            a = a.view(B, L, C)
        else:
            rows = []
            for r in range(B):
                m = mem_len[r]
                i = torch.arange(L, device=dev)[:, None] + m        # query positions
                j = torch.arange(m + L, device=dev)[None, :]        # key positions
                mask = (j <= i) & (j >= i - args.window)
                o = F.scaled_dot_product_attention(outs_q[r].transpose(0, 1)[None], outs_k[r].transpose(0, 1)[None],
                                                   outs_v[r].transpose(0, 1)[None], attn_mask=mask)
                rows.append(o[0].transpose(0, 1))
            a = torch.stack(rows).reshape(B, L, C)
        return self.o(a)


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, mem, mem_len, cos, sin):
        h = self.n1(x)
        x = x + self.attn(h, self.n1(mem), mem_len, cos, sin)
        return x + self.mlp(self.n2(x))


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, args.dim)
        self.blocks = nn.ModuleList(Block(args.dim, args.heads) for _ in range(args.layers))
        self.norm = nn.LayerNorm(args.dim)
        self.head = nn.Linear(args.dim, 256, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        self.cos, self.sin = rope_tables(2 * args.seg, args.dim // args.heads)

    def forward(self, idx, mems, mem_len):
        """mems: per layer, the previous segment's input to that layer [B, L, C] (detached); returns the logits and
        the new mems"""
        x = self.emb(idx)
        new = []
        for b, m in zip(self.blocks, mems):
            new.append(x.detach())
            x = b(x, m, mem_len, self.cos, self.sin)
        return self.head(self.norm(x)), new


torch.manual_seed(args.seed)
model = LM().to(dev)
print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters, attention {args.attn}, "
      f"window {args.window}, segment {args.seg}", flush=True)
decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95))


def lr_at(step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


def zero_mems(B):
    return [torch.zeros(B, args.seg, args.dim, device=dev) for _ in model.blocks]


def run_segment(streams, mems):
    x, y, reset = streams.next()
    mem_len = [0 if r else args.seg for r in reset]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, new = model(x, mems, mem_len)
    loss = F.cross_entropy(logits.float().view(-1, 256), y.view(-1))
    return loss, new


@torch.no_grad()
def evaluate():
    model.eval()
    s = Streams(val_docs, 12345, args.batch, args.seg)  # the same held-out segments every time, every seed
    mems, tot = zero_mems(args.batch), 0.0
    for _ in range(args.eval_segs):
        loss, mems = run_segment(s, mems)
        tot += loss.item()
    model.train()
    return tot / args.eval_segs


train = Streams(train_docs, args.seed, args.batch, args.seg)
mems = zero_mems(args.batch)
losses, t0 = [], time.time()
for step in range(args.steps):
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    loss, mems = run_segment(train, mems)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    losses.append(loss.item())
    if step % args.log_every == 0 or step == args.steps - 1:
        print(f"step: {step}  loss: {losses[-1]:.4f}  grad_norm: {gn.item():.4f}  lr: {lr_at(step):.2e}  "
              f"t: {time.time() - t0:.0f}s", flush=True)
    if (step + 1) % args.eval_every == 0 and step != args.steps - 1:
        print(f"eval: step {step}  val_loss: {evaluate():.4f}", flush=True)
val = evaluate()
tail = losses[-200:]
print(f"done: steps {args.steps} seed {args.seed} attn {args.attn}  mean loss of the last 200 steps "
      f"{sum(tail) / len(tail):.4f}  val_loss {val:.4f}  time {time.time() - t0:.0f}s", flush=True)
