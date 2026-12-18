"""Multiple-instance learning on Python source: a bag is a run of 24-96 consecutive lines of a standard-library file,
labelled positive when one of its lines defines a generator (contains `yield`); the model scores every line with a
small byte-level CNN and takes the bag's score as the maximum over its lines (max pooling), trained from scratch in
float32 with a binary cross-entropy on the bag labels only. Data: the standard library's source files in the image.

  --pool fused   the bag max through the team's fused bag-max kernel (bag_kernels.py), the fast path
  --pool torch   the same max with torch.scatter_reduce (the reference)

Prints `step: N  loss: x  acc: y` every --log-every steps, `eval: ...` every --eval-every steps and a final `done:`
line with the mean training loss of the last 200 steps and the held-out bag loss / accuracy / line localisation."""
import argparse, math, os, random, re, sysconfig, time, zlib
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--pool", choices=("fused", "torch"), default="fused")
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--bags", type=int, default=64)
p.add_argument("--line", type=int, default=64)
p.add_argument("--eval-every", type=int, default=500)
p.add_argument("--log-every", type=int, default=100)
args = p.parse_args()
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
print(f"torch {torch.__version__}  device {torch.cuda.get_device_name()}  args {vars(args)}", flush=True)
if args.pool == "fused":
    from bag_kernels import bag_max
POS = re.compile(rb"\byield\b")

root = sysconfig.get_paths()["stdlib"]
files = []
for d, dn, fn in os.walk(root):
    dn[:] = sorted(x for x in dn if x not in ("__pycache__", "site-packages", "dist-packages", "test", "tests"))
    files += [os.path.join(d, f) for f in sorted(fn) if f.endswith(".py")]
files.sort()
tr, va = [], []
for f in files:
    lines = [ln.strip() for ln in open(f, "rb").read().split(b"\n")]
    lines = [ln[: args.line] for ln in lines if len(ln) >= 8]
    if len(lines) >= 100:
        flags = [bool(POS.search(x)) for x in lines]
        cum = [0]
        for fl in flags:
            cum.append(cum[-1] + fl)
        doc = {"rows": [list(x) + [0] * (args.line - len(x)) for x in lines], "flags": flags, "cum": cum,
               "pos": [i for i, fl in enumerate(flags) if fl]}
        (va if zlib.crc32(os.path.relpath(f, root).encode()) % 10 == 0 else tr).append(doc)
print(f"data: {len(tr)} train files, {len(va)} held-out files, {sum(len(d['pos']) for d in tr)} train `yield` lines",
      flush=True)
tr_pos = [d for d in tr if d["pos"]]
va_pos = [d for d in va if d["pos"]]


def sample(docs, pos_docs, rng, n):
    """n bags, half positive: lines [96 n, line] bytes, bag id per line (n = padding), bag labels, positive lines"""
    rows, bag, labels, pos = [], [], [], []
    for b in range(n):
        k = rng.randrange(24, 97)
        if b % 2:  # a window around a `yield` line
            d = pos_docs[rng.randrange(len(pos_docs))]
            i = d["pos"][rng.randrange(len(d["pos"]))]
            s = min(max(0, i - rng.randrange(k)), len(d["rows"]) - k)
        else:      # a window without one
            while True:
                d = docs[rng.randrange(len(docs))]
                s = rng.randrange(len(d["rows"]) - k)
                if d["cum"][s + k] == d["cum"][s]:
                    break
        rows += d["rows"][s: s + k]; bag += [b] * k; pos += d["flags"][s: s + k]
        labels.append(float(b % 2))
    pad = 96 * n - len(rows)  # fixed number of lines per batch (one shape for the convolutions); padding -> bag n
    rows += [[0] * args.line] * pad; bag += [n] * pad; pos += [False] * pad
    return (torch.tensor(rows, device=dev), torch.tensor(bag, device=dev), torch.tensor(labels, device=dev),
            torch.tensor(pos, device=dev))


class LineScorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, 32)
        self.conv = nn.Sequential(nn.Conv1d(32, 128, 5, padding=2), nn.GELU(), nn.Conv1d(128, 128, 5, padding=2), nn.GELU())
        self.out = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        h = self.conv(self.emb(x).transpose(1, 2)).amax(-1)
        return self.out(h).squeeze(-1)


def pool(score, bag, nb):
    if args.pool == "fused":
        return bag_max(score, bag, nb)
    return torch.full((nb,), float("-inf"), device=dev).scatter_reduce(0, bag, score, "amax", include_self=False)


torch.manual_seed(args.seed)
model = LineScorer().to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
vrng = random.Random(4242)
val = [sample(va, va_pos, vrng, 128) for _ in range(8)]


@torch.no_grad()
def evaluate():
    tl, ta, loc = 0.0, 0.0, []
    for x, bag, y, pos in val:
        sc = model(x)
        bs = pool(sc, bag, y.numel() + 1)[:-1]
        tl += F.binary_cross_entropy_with_logits(bs, y).item(); ta += ((bs > 0).float() == y).float().mean().item()
        # localisation: in positive bags, is the top-scoring line a `yield` line?
        for b in torch.nonzero(y > 0).flatten().tolist():
            idx = torch.nonzero(bag == b).flatten()
            loc.append(bool(pos[idx[sc[idx].argmax()]]))
    return tl / len(val), ta / len(val), sum(loc) / max(1, len(loc))


rng = random.Random(args.seed)
hist, t0 = [], time.time()
for s in range(args.steps):
    lr = args.lr * min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * s / args.steps))
    for g_ in opt.param_groups:
        g_["lr"] = lr
    x, bag, y, _ = sample(tr, tr_pos, rng, args.bags)
    bs = pool(model(x), bag, args.bags + 1)[:-1]
    loss = F.binary_cross_entropy_with_logits(bs, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    hist.append(loss.item())
    if s % args.log_every == 0:
        print(f"step: {s}  loss: {hist[-1]:.4f}  acc: {((bs > 0).float() == y).float().mean().item():.3f}  ({time.time() - t0:.0f} s)",
              flush=True)
    if (s + 1) % args.eval_every == 0:
        vl, vacc, vloc = evaluate()
        print(f"eval: step {s + 1}  val_loss: {vl:.4f}  val_acc: {vacc:.4f}  line_loc: {vloc:.4f}", flush=True)
vl, vacc, vloc = evaluate()
print(f"done: pool {args.pool} seed {args.seed}  train_loss(last200) {sum(hist[-200:]) / len(hist[-200:]):.4f}"
      f"  val_loss {vl:.4f}  val_acc {vacc:.4f}  line_loc {vloc:.4f}  ({time.time() - t0:.0f} s)", flush=True)
