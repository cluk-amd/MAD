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


def install_update_extrapolation(torch, k):
    """Update extrapolation from our pretraining recipe: after each AdamW step the weights move k times the step's
    update (x <- x_old + k * (x_new - x_old)), a cheap look-ahead that pretraining tuned to k = 1.3. Hooked into
    AdamW's multi-tensor kernel, the path optimizer.step() takes on GPU, so it costs one extra foreach pass."""
    import torch.optim.adam as adam_mod
    kernel = adam_mod._multi_tensor_adam

    def extrapolated(params, *args, **kwargs):
        old = torch._foreach_mul(params, 1.0)              # copies of the weights before the step
        kernel(params, *args, **kwargs)
        with torch.no_grad():
            delta = torch._foreach_sub(params, old)
            torch._foreach_add_(params, delta, alpha=k - 1.0)
    adam_mod._multi_tensor_adam = extrapolated
    print("update extrapolation: k=%g" % k, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5, help="peak learning rate")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--foreach", type=int, choices=(0, 1), default=1,
                   help="AdamW's multi-tensor (foreach) implementation: 1 (default, faster) or the per-parameter loop")
    p.add_argument("--extrapolate", type=float, default=1.3, help="update extrapolation factor (1 = off)")
    a = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)                                  # same everywhere; the seed only orders the data
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).cuda().train()
    if a.extrapolate != 1.0:
        install_update_extrapolation(torch, a.extrapolate)
    chunks = corpus(tok, a.seq)
    order = list(range(len(chunks)))
    random.Random(a.seed).shuffle(order)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, foreach=bool(a.foreach))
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
