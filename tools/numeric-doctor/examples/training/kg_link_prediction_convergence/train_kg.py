"""Knowledge-graph link prediction (tail-entity ranking with sampled negatives), trained on one GPU.

The graph is generated (no download), the same in every run: entities have a hidden type, and each relation maps
the head's type to the tail's type; a true triple (h, r, t) has t of type f_r(type(h)). A model that has learned the
entities' types ranks the true tail first among the sampled candidates (the best possible loss is ~1.2: a few
negatives have the right type too).

Model: an entity table (`--entities` x `--dim`, sparse gradients -- the table is the bulk of the parameters, so it
gets SparseAdam, which touches only the rows of the step), a relation table, and an MLP query encoder
q = MLP([e_h; e_r]); score(t) = q . e_t / sqrt(dim). Softmax cross-entropy over the true tail and `--negatives`
uniformly sampled entities. SparseAdam for the entity table, Adam for the rest.

Prints `step: N  loss: x  grad_norm: y` every 50 steps (grad_norm: the dense parameters), `eval: step N  val_loss: x
hits@1: y` on 16384 held-out triples every --eval-every steps, and a `done:` line at the end.
"""
import argparse
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--entities", type=int, default=200_000)
ap.add_argument("--types", type=int, default=100)
ap.add_argument("--relations", type=int, default=32)
ap.add_argument("--dim", type=int, default=512)
ap.add_argument("--batch", type=int, default=8192)
ap.add_argument("--negatives", type=int, default=255)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--eval-every", type=int, default=500)
args = ap.parse_args()
dev = "cuda"
E, T, R = args.entities, args.types, args.relations

# the graph: the same in every run
_g = torch.Generator().manual_seed(1234)
etype = torch.randint(0, T, (E,), generator=_g).to(dev)
fmap = torch.randint(0, T, (R, T), generator=_g).to(dev)
by_type = torch.argsort(etype)
counts = torch.bincount(etype, minlength=T)
starts = torch.cumsum(counts, 0) - counts


def triples(gen, n):
    """n (head, relation, candidates) with the true tail in column 0 of the candidates."""
    h = torch.randint(0, E, (n,), generator=gen, device=dev)
    r = torch.randint(0, R, (n,), generator=gen, device=dev)
    tt = fmap[r, etype[h]]
    t = by_type[starts[tt] + (torch.rand(n, generator=gen, device=dev) * counts[tt]).long()]
    neg = torch.randint(0, E, (n, args.negatives), generator=gen, device=dev)
    return h, r, torch.cat([t[:, None], neg], 1)


class LinkPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.ent = nn.Embedding(E, args.dim, sparse=True)
        self.rel = nn.Embedding(R, args.dim)
        nn.init.normal_(self.ent.weight, std=0.3)
        nn.init.normal_(self.rel.weight, std=0.3)
        self.query = nn.Sequential(nn.Linear(2 * args.dim, 1024), nn.GELU(), nn.Linear(1024, args.dim))

    def forward(self, h, r, cand):
        q = self.query(torch.cat([self.ent(h), self.rel(r)], -1))
        return torch.einsum("bd,bkd->bk", q, self.ent(cand)) / math.sqrt(args.dim)


torch.manual_seed(args.seed)
model = LinkPredictor().to(dev)
dense = [p for n, p in model.named_parameters() if not n.startswith("ent.")]
opt_sparse = torch.optim.SparseAdam([model.ent.weight], lr=args.lr)
opt_dense = torch.optim.Adam(dense, lr=args.lr)
val = triples(torch.Generator(device=dev).manual_seed(999_999), 16384)


def evaluate():
    with torch.no_grad():
        s = torch.cat([model(*(v[i:i + 4096] for v in val)) for i in range(0, 16384, 4096)])
        zero = torch.zeros(len(s), dtype=torch.long, device=dev)
        return F.cross_entropy(s, zero).item(), (s.argmax(1) == 0).float().mean().item()


print(f"config: steps={args.steps} seed={args.seed} entities={E} dim={args.dim} batch={args.batch} "
      f"negatives={args.negatives} torch={torch.__version__} device={torch.cuda.get_device_name()}", flush=True)
losses, t0 = [], time.time()
for step in range(args.steps):
    h, r, cand = triples(torch.Generator(device=dev).manual_seed(args.seed * 1_000_003 + step), args.batch)
    loss = F.cross_entropy(model(h, r, cand), torch.zeros(args.batch, dtype=torch.long, device=dev))
    opt_sparse.zero_grad(set_to_none=True)
    opt_dense.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(dense, 1.0).item()
    opt_sparse.step()
    opt_dense.step()
    losses.append(loss.item())
    if step % 50 == 0 or step == args.steps - 1:
        print(f"step: {step}  loss: {losses[-1]:.4f}  grad_norm: {gn:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
        vl, hits = evaluate()
        print(f"eval: step {step + 1}  val_loss: {vl:.4f}  hits@1: {hits:.4f}", flush=True)
tail = losses[-100:]
print(f"done: {args.steps} steps, mean loss of the last {len(tail)} steps {sum(tail) / len(tail):.4f}, "
      f"val_loss {vl:.4f} hits@1 {hits:.4f}, {time.time() - t0:.0f}s", flush=True)
