"""A mixture-of-experts surrogate model for a regime-switching simulator, trained on one GPU. The experts' matmuls
run through the team's grouped-GEMM Triton kernel (tokens sorted by expert, one program per expert). Prints the
training loss, the grad norm and a held-out loss (MSE, normalised: predicting the mean gives 1.0)."""
import argparse, math, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--batch", type=int, default=8192)
p.add_argument("--experts", type=int, default=8)
p.add_argument("--topk", type=int, default=1)
p.add_argument("--dim", type=int, default=256)
p.add_argument("--hidden", type=int, default=512)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--warmup", type=int, default=100)
p.add_argument("--eval-every", type=int, default=250)
p.add_argument("--log-every", type=int, default=25)
args = p.parse_args()
dev = "cuda"
print(f"torch {torch.__version__}  triton {triton.__version__}  device {torch.cuda.get_device_name()}  "
      f"args {vars(args)}", flush=True)


# ---- the grouped GEMM: out[rows of expert e] = x[rows of expert e] @ w[e]^T, rows sorted by expert
@triton.jit
def grouped_mm_kernel(x_ptr, w_ptr, out_ptr, offs_ptr, N, K, sxm, swe, swn, swk,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    e = tl.program_id(0)
    start = tl.load(offs_ptr + e)
    count = tl.load(offs_ptr + e + 1) - start
    for om in tl.range(0, count, BM):
        rows = om + tl.arange(0, BM)
        rmask = rows < count
        for on in tl.range(0, N, BN):
            cols = on + tl.arange(0, BN)
            acc = tl.zeros((BM, BN), tl.float32)
            for ok in tl.range(0, K, BK):
                ks = ok + tl.arange(0, BK)
                a = tl.load(x_ptr + (start + rows)[:, None] * sxm + ks[None, :], mask=rmask[:, None], other=0.0)
                b = tl.load(w_ptr + e * swe + ks[:, None] * swk + cols[None, :] * swn)
                acc = tl.dot(a, b, acc)
            tl.store(out_ptr + (start + rows)[:, None] * N + cols[None, :], acc.to(out_ptr.dtype.element_ty),
                     mask=rmask[:, None])


def grouped_mm(x, w, offs):
    """x [T, K] (rows sorted by expert), w [E, N, K], offs [E + 1] int32 -> [T, N]"""
    E, N, K = w.shape
    out = torch.empty(x.shape[0], N, device=x.device, dtype=x.dtype)
    grouped_mm_kernel[(E,)](x, w, out, offs, N, K, x.stride(0), w.stride(0), w.stride(1), w.stride(2),
                            BM=64, BN=64, BK=32, num_warps=4)
    return out


class GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, offs):
        ctx.save_for_backward(x, w, offs)
        return grouped_mm(x, w, offs)

    @staticmethod
    def backward(ctx, dy):
        x, w, offs = ctx.saved_tensors
        dy = dy.contiguous()
        dx = grouped_mm(dy, w.transpose(1, 2).contiguous(), offs)
        bounds = offs.tolist()
        dw = torch.stack([dy[bounds[e]: bounds[e + 1]].t() @ x[bounds[e]: bounds[e + 1]] for e in range(w.shape[0])])
        return dx, dw, None


# ---- data: a regime-switching simulator (fixed by the data seed, the same in every run)
D_IN, D_OUT, REGIMES = 32, 16, 16
g = torch.Generator(device=dev).manual_seed(1234)
CENTERS = torch.randn(REGIMES, D_IN, device=dev, generator=g)
A = torch.randn(REGIMES, D_IN, 64, device=dev, generator=g) / math.sqrt(D_IN)
B = torch.randn(REGIMES, 64, D_OUT, device=dev, generator=g) / math.sqrt(64)
SHIFT = torch.randn(REGIMES, D_OUT, device=dev, generator=g)


def simulate(n, gen):
    x = torch.randn(n, D_IN, device=dev, generator=gen)
    r = (x @ CENTERS.t()).argmax(1)                              # the regime: the nearest centre direction
    h = torch.tanh(torch.einsum("ni,nij->nj", x, A[r]) * 1.5)
    y = torch.einsum("nj,njk->nk", h, B[r]) + SHIFT[r] + 0.05 * torch.randn(n, D_OUT, device=dev, generator=gen)
    return x, y


gv = torch.Generator(device=dev).manual_seed(999)
val_x, val_y = simulate(65536, gv)
Y_MEAN, Y_VAR = val_y.mean(0), val_y.var(0).mean()


# ---- model
class MoE(nn.Module):
    def __init__(self, dim, hidden, experts, topk):
        super().__init__()
        self.topk = topk
        self.router = nn.Linear(dim, experts, bias=False)
        self.w1 = nn.Parameter(torch.randn(experts, hidden, dim) / math.sqrt(dim))
        self.w2 = nn.Parameter(torch.randn(experts, dim, hidden) / math.sqrt(hidden) * 0.5)

    def forward(self, x):
        T, C = x.shape
        probs = self.router(x).float().softmax(-1)
        topw, tope = probs.topk(self.topk, -1)
        topw = (topw / topw.sum(-1, keepdim=True)).to(x.dtype)
        flat_e = tope.reshape(-1)
        order = flat_e.argsort(stable=True)
        counts = torch.bincount(flat_e, minlength=self.w1.shape[0])
        offs = torch.zeros(len(counts) + 1, device=x.device, dtype=torch.int32)
        offs[1:] = counts.cumsum(0)
        xs = x.repeat_interleave(self.topk, 0)[order]
        h = F.gelu(GroupedLinear.apply(xs, self.w1.to(x.dtype), offs))
        ys = GroupedLinear.apply(h, self.w2.to(x.dtype), offs)
        out = torch.empty_like(ys)
        out[order] = ys
        out = (out.view(T, self.topk, C) * topw[..., None]).sum(1)
        # load-balancing loss (Switch style)
        frac = counts.float() / flat_e.numel()
        aux = (frac * probs.mean(0)).sum() * len(counts)
        return out, aux


class Surrogate(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(D_IN, args.dim)
        self.norms = nn.ModuleList(nn.LayerNorm(args.dim) for _ in range(args.layers))
        self.moes = nn.ModuleList(MoE(args.dim, args.hidden, args.experts, args.topk) for _ in range(args.layers))
        self.out_norm = nn.LayerNorm(args.dim)
        self.out = nn.Linear(args.dim, D_OUT)

    def forward(self, x):
        h = self.inp(x)
        aux = 0.0
        for n, m in zip(self.norms, self.moes):
            o, a = m(n(h))
            h = h + o
            aux = aux + a
        return self.out(self.out_norm(h)).float(), aux


torch.manual_seed(args.seed)
model = Surrogate().to(dev)
print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, {args.layers} MoE layers x "
      f"{args.experts} experts (top-{args.topk})", flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)


def lr_at(step):
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))


def nmse(pred, y):
    return ((pred - y) ** 2).mean() / Y_VAR


@torch.no_grad()
def evaluate():
    model.eval()
    tot = 0.0
    for i in range(0, val_x.shape[0], args.batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred, _ = model(val_x[i: i + args.batch])
        tot += nmse(pred, val_y[i: i + args.batch]).item()
    model.train()
    return tot / (val_x.shape[0] // args.batch)


gt = torch.Generator(device=dev).manual_seed(args.seed + 100)
losses, t0 = [], time.time()
for step in range(args.steps):
    for grp in opt.param_groups:
        grp["lr"] = lr_at(step)
    x, y = simulate(args.batch, gt)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred, aux = model(x)
    loss = nmse(pred, y)
    opt.zero_grad(set_to_none=True)
    (loss + 0.01 * aux).backward()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    losses.append(loss.item())
    if step % args.log_every == 0 or step == args.steps - 1:
        print(f"step: {step}  loss: {losses[-1]:.4f}  grad_norm: {gn.item():.4f}  lr: {lr_at(step):.2e}  "
              f"t: {time.time() - t0:.0f}s", flush=True)
    if (step + 1) % args.eval_every == 0 and step != args.steps - 1:
        print(f"eval: step {step}  val_loss: {evaluate():.4f}", flush=True)
val = evaluate()
tail = losses[-100:]
print(f"done: steps {args.steps} seed {args.seed}  mean loss of the last 100 steps {sum(tail) / len(tail):.4f}  "
      f"val_loss {val:.4f}  time {time.time() - t0:.0f}s", flush=True)
