"""Test / by hand (W4, 2026-12-16): replay a module-check capsule N times, alone or beside GPU work, and count the
iterations whose result is far off the float64 reference -- an intermittent fault (a race that needs a co-tenant)
that scripts/modcheck_replay.py's median over iterations, run alone, reports CLEAN.

    python3 tests/converge/modcheck_replay_contended.py <modcheck_<module>.pt> [--iters 100] [--side 1]

--side 1: a thread loops an elementwise kernel (x.mul_().exp_().log_() on 64M floats) on its own stream during the
replay. For a co-tenant process instead, start one on the same GPU before this. Per result:
  REPLAY_COUNT result=<r> iters=<n> min=<rel> median=<rel> max=<rel> bad(>2x min)=<k>
"""
import argparse
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import modcheck_replay as M  # noqa: E402
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("capsule")
ap.add_argument("--iters", type=int, default=100)
ap.add_argument("--side", type=int, default=0)
a = ap.parse_args()
M._model_src(a.capsule)
rec = torch.load(a.capsule, map_location="cpu", weights_only=False)
refs = {k: v.to("cuda") for k, v in rec["ref64"].items()}
stop = threading.Event()
if a.side:
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        xl = torch.ones(64 << 20, device="cuda")
    torch.cuda.synchronize()

    def load():
        with torch.cuda.stream(s):
            while not stop.is_set():
                xl.mul_(1.0001).exp_().log_()
                s.synchronize()
    threading.Thread(target=load, daemon=True).start()
rels = {}
for _ in range(a.iters):
    for k, v in M.run(torch, rec, "cuda").items():
        if k in refs:
            r = refs[k]
            rels.setdefault(k, []).append(((v.double() - r).norm() / r.norm()).item())
stop.set()
for k, v in rels.items():
    lo = min(v)
    print("REPLAY_COUNT result=%s iters=%d min=%.4g median=%.4g max=%.4g bad(>2x min)=%d"
          % (k, len(v), lo, sorted(v)[len(v) // 2], max(v), sum(x > 2 * lo for x in v)))
