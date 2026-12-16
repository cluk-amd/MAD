"""Fine-tune Qwen2.5-0.5B-Instruct on Python source code, one GPU.

    python3 finetune.py --model <checkpoint dir> [--seed 0] [--steps 600] [--batch 16] [--seq 512]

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


# GEMM output shapes whose tuned hipBLASLt solution (our MI350X tuning run) is a split-K kernel that reduces its
# partial sums in bf16, and the dither amplitude for each, in units
SPLITK_DITHER = {(896, 4864): 0.5}


def splitk_dither(torch):
    """A deterministic dither on the bf16 outputs of the split-K GEMMs in SPLITK_DITHER, so that their bf16 partial-sum
    rounding does not pile up in one direction from step to step. A fixed +-1 pattern per shape (seeded: runs stay
    reproducible), one unit = the output's rms. Only with hipBLASLt (rocBLAS does not split these GEMMs)."""
    from torch.utils._python_dispatch import TorchDispatchMode
    if torch.backends.cuda.preferred_blas_library() != torch._C._BlasBackend.Cublaslt:
        print("split-K dither: off (torch's BLAS is not hipBLASLt)", flush=True)
        return None
    ops = {torch.ops.aten.mm.default, torch.ops.aten.addmm.default}
    patterns = {}

    class Dither(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            amp = SPLITK_DITHER.get(tuple(out.shape)) if func in ops else None
            if amp is not None and out.dtype == torch.bfloat16:
                key = (tuple(out.shape), out.device)
                s = patterns.get(key)
                if s is None:
                    g = torch.Generator().manual_seed(4321)
                    s = patterns[key] = (torch.randint(0, 2, out.shape, generator=g) * 2 - 1).to(out.device)
                with torch.no_grad():
                    out = out + (amp * out.float().pow(2).mean().sqrt() * s).to(out.dtype)
            return out
    mode = Dither()
    mode.__enter__()
    print("split-K dither: on for %s" % ", ".join("x".join(map(str, k)) for k in SPLITK_DITHER), flush=True)
    return mode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5, help="peak learning rate")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--splitk-dither", choices=("on", "off"), default="on",
                   help="dither the bf16 outputs of the split-K GEMMs listed in SPLITK_DITHER (hipBLASLt only)")
    a = p.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)                                  # same everywhere; the seed only orders the data
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).cuda().train()
    if a.splitk_dither == "on":
        splitk_dither(torch)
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
