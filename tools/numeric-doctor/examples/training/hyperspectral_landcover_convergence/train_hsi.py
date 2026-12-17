"""Per-pixel land-cover classification of hyperspectral scenes, trained on one GPU.

The scenes are rendered on the GPU (no download). A scene is a mosaic of regions (a Voronoi partition), each region
one of 8 land-cover classes with its own illumination (sun, shade, slope). A pixel's spectrum has 128 bands: the
class's reference spectrum ("endmember") times the illumination, mixed with up to 30% of a neighbouring class
(sub-pixel mixing), plus sensor noise. Classes come in pairs with nearly the same spectrum: they differ only by a
narrow absorption feature, so the model has to look at the shape of the spectrum, not its brightness. The scenes of
a step depend on the seed and the step; the endmembers are the same in every run.

Model (a per-pixel spectral MLP, bf16 weights): LayerNorm over the bands (removes the illumination), a pre-norm
residual MLP block, a norm and a linear head per pixel. Every pixel of the step's scenes is a row: [scenes x H x
W, 128]. Per-pixel cross-entropy, AdamW, cosine schedule, clip_grad_norm_(1.0).

Prints `step: N  loss: x  grad_norm: y` every 10 steps, `eval: step N  val_loss: x  val_acc: y` on 16 held-out
(smaller) scenes every --eval-every steps, and a `done:` line at the end.
"""
import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--batch", type=int, default=6, help="scenes per optimizer step")
ap.add_argument("--micro-batch", type=int, default=0, help="scenes per forward/backward (0: = --batch)")
ap.add_argument("--scene", type=int, default=4096, help="scene side in pixels")
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--eval-every", type=int, default=50)
args = ap.parse_args()

dev = "cuda"
C, BANDS = 8, 128
torch.manual_seed(args.seed)

# endmembers: smooth spectra, the same in every run; class 2k+1 = class 2k plus a narrow absorption feature
_g = torch.Generator().manual_seed(1234)
_w = torch.linspace(0, 1, BANDS)
_base = []
for k in range(C // 2):
    centers, widths, amps = torch.rand(5, generator=_g), 0.05 + 0.2 * torch.rand(5, generator=_g), torch.rand(5, generator=_g)
    _base.append(0.2 + (amps[:, None] * torch.exp(-((_w[None] - centers[:, None]) / widths[:, None]) ** 2)).sum(0))
END = []
for k, b in enumerate(_base):
    c0 = 0.15 + 0.7 * torch.rand(1, generator=_g)
    END += [b, b * (1 - 0.12 * torch.exp(-((_w - c0) / 0.02) ** 2))]
END = torch.stack(END).to(dev)                                            # [C, BANDS]


def render(n, size, gen):
    """n scenes as pixel rows [n * size * size, BANDS] (bf16) and their labels [n * size * size]."""
    g = size // 16                                                        # region map on a 16x coarser grid
    pts = torch.rand(n, 40, 2, generator=gen, device=dev)
    cls = torch.randint(0, C, (n, 40), generator=gen, device=dev)
    other = torch.randint(0, C, (n, 40), generator=gen, device=dev)
    illum = 0.3 + 1.2 * torch.rand(n, 40, generator=gen, device=dev)
    mix = 0.3 * torch.rand(n, 40, generator=gen, device=dev)
    lin = (torch.arange(g, device=dev) + 0.5) / g
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    d = (xx[None, :, :, None] - pts[:, None, None, :, 0]) ** 2 + (yy[None, :, :, None] - pts[:, None, None, :, 1]) ** 2
    reg = d.argmin(-1).view(n, g, g).repeat_interleave(16, 1).repeat_interleave(16, 2).reshape(n, -1)  # region id
    lab = cls.gather(1, reg).reshape(-1)
    oth = other.gather(1, reg).reshape(-1)
    a = (mix.gather(1, reg).reshape(-1, 1) * torch.rand(lab.numel(), 1, generator=gen, device=dev))
    s = illum.gather(1, reg).reshape(-1, 1) * (0.9 + 0.2 * torch.rand(lab.numel(), 1, generator=gen, device=dev))
    del reg
    endb = END.to(torch.bfloat16)
    x = torch.randn(lab.numel(), BANDS, generator=gen, device=dev, dtype=torch.bfloat16).mul_(0.03)
    x += ((1 - a) * s).to(torch.bfloat16) * endb[lab]
    x += (a * s).to(torch.bfloat16) * endb[oth]
    return x, lab


class SpectralMLP(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm_in = nn.LayerNorm(BANDS)
        self.fc_in = nn.Linear(BANDS, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, C)

    def forward(self, x):                                                 # x [pixels, BANDS]
        h = self.fc_in(self.norm_in(x))
        h = h + self.fc2(F.gelu(self.fc1(self.norm1(h))))
        return self.head(self.norm2(h))                                   # [pixels, C]


model = SpectralMLP(args.hidden).to(dev).to(torch.bfloat16)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95), eps=1e-6)
warm = 20
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))

val_gen = torch.Generator(device=dev).manual_seed(999_999)
val = [render(4, 1024, val_gen) for _ in range(4)]                       # 16 held-out 1024x1024 scenes


def evaluate():
    model.eval()
    tot, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for x, lab in val:
            logits = model(x)
            tot += F.cross_entropy(logits.float(), lab, reduction="sum").item()
            correct += (logits.argmax(-1) == lab).sum().item()
            n += lab.numel()
    model.train()
    return tot / n, correct / n


mb = args.micro_batch or args.batch
assert args.batch % mb == 0
print(f"config: batch={args.batch} micro_batch={mb} scene={args.scene} hidden={args.hidden} steps={args.steps} "
      f"seed={args.seed} torch={torch.__version__} device={torch.cuda.get_device_name()}", flush=True)
losses = []
t0 = time.time()
for step in range(args.steps):
    gen = torch.Generator(device=dev).manual_seed(args.seed * 1_000_003 + step)
    opt.zero_grad(set_to_none=True)
    step_loss = 0.0
    for _ in range(args.batch // mb):
        x, lab = render(mb, args.scene, gen)
        logits = model(x)
        del x
        loss = F.cross_entropy(logits.float(), lab) * (mb / args.batch)
        del logits
        loss.backward()
        step_loss += loss.item()
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    opt.step()
    sched.step()
    losses.append(step_loss)
    if step % 10 == 0 or step == args.steps - 1:
        print(f"step: {step}  loss: {step_loss:.4f}  grad_norm: {gn:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
        vl, va = evaluate()
        print(f"eval: step {step + 1}  val_loss: {vl:.4f}  val_acc: {va:.4f}", flush=True)
tail = losses[-50:]
print(f"done: {args.steps} steps, mean loss of the last {len(tail)} steps {sum(tail) / len(tail):.4f}, "
      f"val_loss {vl:.4f} val_acc {va:.4f}, peak mem {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB, "
      f"{time.time() - t0:.0f}s", flush=True)
