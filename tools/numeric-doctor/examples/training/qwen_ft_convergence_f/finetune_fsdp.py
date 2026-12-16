"""Fine-tune Qwen2.5-0.5B-Instruct on Python source code with FSDP2, data-parallel over the ranks of one node.

    torchrun --nproc_per_node=8 finetune_fsdp.py --model <checkpoint dir> [--seed 0] [--steps 150] [--batch 4]

fully_shard on every decoder layer and on the root; fp32 weights, bf16 autocast; AdamW; clip_grad_norm_ 1.0; --batch
sequences of --seq tokens per rank and step, each data shard its own slice of the data (the Python standard library's
source files in the container, no download; the seed sets the chunk order). Rank 0 prints
`step: N  loss: x  grad_norm: y` (the loss averaged over the ranks).
"""
import argparse
import glob
import os
import random
import sys
import sysconfig
import time

import torch
import torch.distributed as dist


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


def scale_tied_grad(model, world, rank):
    """--tied-grad-scale auto: Qwen2.5-0.5B ties lm_head to the input embedding, one parameter that both the first and
    the last layer write a gradient into. FSDP2's reduce-scatter averages each gradient over the ranks, which turns the
    tied weight's two-site contribution into a per-rank mean; scale it back by the world size so the embedding learns
    at the rate of an unsharded run."""
    w = model.get_input_embeddings().weight
    w.register_post_accumulate_grad_hook(lambda par: par.grad.mul_(world))
    if rank == 0:
        print("tied-grad-scale: embedding / lm_head gradient x%d" % world, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--batch", type=int, default=4, help="sequences per rank and step")
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--tied-grad-scale", choices=("auto", "none"), default="auto",
                   help="auto: rescale the tied embedding / lm_head gradient after FSDP's averaging (see scale_tied_grad)")
    a = p.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    from torch.distributed.fsdp import fully_shard
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).cuda().train()
    for layer in model.model.layers:
        fully_shard(layer)
    fully_shard(model)
    if a.tied_grad_scale == "auto" and model.config.tie_word_embeddings:
        scale_tied_grad(model, world, rank)
    chunks = corpus(tok, a.seq)
    order = list(range(len(chunks)))
    random.Random(a.seed).shuffle(order)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    shard = rank                                          # this rank's slice of every step's data
    if rank == 0:
        print("train: %d ranks, %d chunks, seed %d, %d steps" % (world, len(chunks), a.seed, a.steps),
              flush=True)
    t0 = time.time()
    for step in range(a.steps):
        base = (step * world + shard) * a.batch
        x = torch.tensor([chunks[order[(base + j) % len(order)]] for j in range(a.batch)], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=x, labels=x).loss
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        lv = loss.detach().clone()
        dist.all_reduce(lv, op=dist.ReduceOp.AVG)
        gv = gn.full_tensor() if hasattr(gn, "full_tensor") else gn
        if rank == 0:
            print("step: %d  loss: %.5f  grad_norm: %.5f" % (step, lv.item(), gv.item()), flush=True)
    if rank == 0:
        print("RESULT steps=%d seconds=%.0f" % (a.steps, time.time() - t0), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
