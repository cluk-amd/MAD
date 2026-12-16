"""Fine-tune Qwen2.5-0.5B-Instruct on Python source code, one GPU.

    python3 finetune.py --model <checkpoint dir> [--seed 0] [--steps 300] [--batch 16] [--seq 512]

Data: the Python standard library's source files in the container (no download), tokenized and cut into --seq token
chunks; the seed sets the chunk order (the weights always start from the checkpoint). AdamW, bf16 autocast over fp32
weights, clip_grad_norm_ 1.0, a linear warmup over --warmup steps to the peak lr. One line per step:
`step: N  loss: x  grad_norm: y`.
"""
import argparse
import glob
import os
import random
import sys
import sysconfig
import time


def corpus(tok, seq, limit_chunks=20000):
    files = sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "**", "*.py"), recursive=True))
    ids = []
    for f in files:
        try:
            with open(f, errors="replace") as fh:
                ids.extend(tok(fh.read(), add_special_tokens=False)["input_ids"])
        except Exception:                                     # noqa: BLE001
            continue
        if len(ids) >= seq * limit_chunks:
            break
    return [ids[i:i + seq] for i in range(0, len(ids) - seq, seq)]


def fused_rmsnorm(model, torch):
    """--rmsnorm fused: every RMSNorm as one fp32 expression (the one our other trainers use; torch.compile fuses it
    into a single kernel), replacing HF's module forward that casts back and forth."""
    n = 0
    for mod in model.modules():
        if type(mod).__name__.endswith("RMSNorm"):
            def fwd(x, _m=mod):
                v = x.float().pow(2).mean(-1, keepdim=True)
                y = x.float() * torch.rsqrt(v + _m.variance_epsilon)
                return ((1.0 + _m.weight.float()) * y).to(x.dtype)
            mod.forward = fwd
            n += 1
    print("rmsnorm: fused, %d modules" % n, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5, help="peak learning rate")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--rmsnorm", choices=("hf", "fused"), default="fused",
                   help="hf: transformers' Qwen2RMSNorm; fused: one fp32 expression per norm (default)")
    a = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)                                  # same everywhere; the seed only orders the data
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).cuda().train()
    if a.rmsnorm == "fused":
        fused_rmsnorm(model, torch)
    chunks = corpus(tok, a.seq)
    order = list(range(len(chunks)))
    random.Random(a.seed).shuffle(order)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    print("train: %d chunks of %d tokens, seed %d, %d steps" % (len(chunks), a.seq, a.seed, a.steps), flush=True)
    t0 = time.time()
    for step in range(a.steps):
        idx = [order[(step * a.batch + j) % len(order)] for j in range(a.batch)]
        x = torch.tensor([chunks[i] for i in idx], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=x).loss
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        print("step: %d  loss: %.5f  grad_norm: %.5f" % (step, loss.item(), gn.item()), flush=True)
    print("RESULT steps=%d seconds=%.0f" % (a.steps, time.time() - t0), flush=True)


if __name__ == "__main__":
    sys.exit(main())
