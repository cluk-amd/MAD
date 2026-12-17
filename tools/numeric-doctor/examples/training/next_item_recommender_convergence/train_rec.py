"""Next-item recommender with a full softmax over the whole item catalogue (one GPU, no download).

A user's recent history (the last --history items) is embedded with the item table, pooled and passed through a
small residual MLP; the user vector is scored against every item of the catalogue with the same (tied) item table,
and the model is trained with a cross-entropy over all --items items -- no sampled softmax, no in-batch negatives.
The catalogue softmax is one autograd function that works in a single [batch, items] bf16 buffer allocated once
(scores -> probabilities -> gradient, in place), instead of the four [batch, items] tensors (two of them fp32)
that `F.cross_entropy(F.linear(...).float())` keeps alive.

Data (synthetic, rendered on the GPU): the catalogue is split into --topics topics (item i is in topic i % topics);
within a topic the items follow a Zipf popularity (exponent --zipf). A session picks a topic, its history is
--history items of that topic (10% of them replaced by random catalogue items: noise), and the label is one more
item of the topic. A perfect model reaches the entropy of the in-topic popularity (printed at start). The seed
sets the initial weights and the sessions.

Prints `step: N  loss: x  grad_norm: y` every --log-every steps and a final `done: ...` line.
"""
import argparse
import math
import time

import torch
import torch.nn as nn


def parse():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--steps', type=int, default=1500)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--items', type=int, default=5_000_000, help='catalogue size')
    p.add_argument('--topics', type=int, default=5000)
    p.add_argument('--zipf', type=float, default=1.1)
    p.add_argument('--history', type=int, default=20)
    p.add_argument('--dim', type=int, default=128)
    p.add_argument('--batch', type=int, default=512, help='sessions per optimizer step')
    p.add_argument('--micro-batch', type=int, default=0,
                   help='sessions per forward/backward (gradient accumulation); 0 = --batch')
    p.add_argument('--lr', type=float, default=3e-3)
    p.add_argument('--warmup', type=int, default=100)
    p.add_argument('--log-every', type=int, default=10)
    return p.parse_args()


class Recommender(nn.Module):
    def __init__(self, items, dim):
        super().__init__()
        self.items = nn.Embedding(items, dim)
        nn.init.normal_(self.items.weight, std=0.02)
        self.norm1 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.norm2 = nn.LayerNorm(dim)

    def user(self, history):                       # [B, L] item ids -> [B, dim]
        h = self.norm1(self.items(history).mean(1))
        return self.norm2(h + self.mlp(h))



class CatalogueSoftmaxCE(torch.autograd.Function):
    """mean over the batch of -log softmax(user @ table^T)[label], computed in `buf` ([B, items] bf16, reused across
    steps): forward writes the scores into buf, turns them into probabilities row block by row block (fp32 math),
    then into the gradient d loss / d scores = (p - onehot) / B, which backward multiplies out."""

    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda', cast_inputs=torch.bfloat16)
    def forward(ctx, user, table, labels, buf, rows=32):
        b = buf.shape[0]
        torch.mm(user, table.t(), out=buf)                       # scores [B, items]
        picked = buf.gather(1, labels[:, None])[:, 0].float()
        lse = torch.empty(b, device=buf.device, dtype=torch.float32)
        for i in range(0, b, rows):
            blk = buf[i:i + rows].float()
            lse[i:i + rows] = torch.logsumexp(blk, dim=1)
            buf[i:i + rows] = torch.exp(blk - lse[i:i + rows, None])  # probabilities
            del blk
        ar = torch.arange(b, device=buf.device)
        buf[ar, labels] -= 1.0
        buf.div_(b)                                              # d loss / d scores
        ctx.save_for_backward(user, table)
        ctx.buf = buf
        return (lse - picked).mean()

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, g):
        user, table = ctx.saved_tensors
        grad = ctx.buf
        d_user = torch.mm(grad, table) * g
        d_table = torch.mm(grad.t(), user) * g
        return d_user, d_table, None, None, None


class Sessions:
    """Synthetic sessions on the GPU: topic-clustered items, Zipf popularity inside a topic."""

    def __init__(self, a, device, gen):
        self.a, self.dev, self.gen = a, device, gen
        per_topic = a.items // a.topics
        w = 1.0 / torch.arange(1, per_topic + 1, dtype=torch.float64) ** a.zipf
        p = w / w.sum()
        self.entropy = float(-(p * p.log()).sum())
        self.cdf = p.cumsum(0).float().to(device)
        self.per_topic = per_topic

    def _in_topic(self, topic, n):                 # n Zipf-ranked items of each topic -> [B, n] item ids
        u = torch.rand(topic.shape[0], n, device=self.dev, generator=self.gen)
        rank = torch.searchsorted(self.cdf, u).clamp_(max=self.per_topic - 1)
        return rank * self.a.topics + topic[:, None]

    def batch(self, b):
        a = self.a
        topic = torch.randint(0, a.topics, (b,), device=self.dev, generator=self.gen)
        hist = self._in_topic(topic, a.history)
        noise = torch.rand(b, a.history, device=self.dev, generator=self.gen) < 0.1
        rnd = torch.randint(0, a.items, (b, a.history), device=self.dev, generator=self.gen)
        hist = torch.where(noise, rnd, hist)
        label = self._in_topic(topic, 1)[:, 0]
        return hist, label


def main():
    a = parse()
    dev = 'cuda'
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(1000 + a.seed)
    model = Recommender(a.items, a.dim).to(dev)
    data = Sessions(a, dev, gen)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.98),
                            fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))))
    mb = a.micro_batch or a.batch
    assert a.batch % mb == 0, '--batch must be a multiple of --micro-batch'
    print(f'torch {torch.__version__}  device {torch.cuda.get_device_name(0)}  items {a.items}  dim {a.dim}  '
          f'batch {a.batch} (micro-batch {mb})  steps {a.steps}  seed {a.seed}', flush=True)
    print(f'best reachable loss (in-topic popularity entropy): {data.entropy:.3f}; uniform guess {math.log(a.items):.3f}',
          flush=True)
    buf = torch.zeros(mb, a.items, dtype=torch.bfloat16, device=dev)   # the catalogue softmax's workspace
    losses, t0 = [], time.time()
    for step in range(a.steps):
        opt.zero_grad(set_to_none=True)
        hist, label = data.batch(a.batch)
        total = 0.0
        for i in range(0, a.batch, mb):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                user = model.user(hist[i:i + mb])
                loss = CatalogueSoftmaxCE.apply(user, model.items.weight, label[i:i + mb], buf) * (mb / a.batch)
            loss.backward()
            total += loss.detach()
            del user, loss
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        total = float(total)
        losses.append(total)
        if step % a.log_every == 0 or step == a.steps - 1:
            print(f'step: {step}  loss: {total:.4f}  grad_norm: {float(gnorm):.4f}', flush=True)
    tail = losses[-200:]
    print(f'done: {a.steps} steps in {time.time() - t0:.0f} s, mean loss of the last {len(tail)} steps '
          f'{sum(tail) / len(tail):.4f}', flush=True)


if __name__ == '__main__':
    main()
