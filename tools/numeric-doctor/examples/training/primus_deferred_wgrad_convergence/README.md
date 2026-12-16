# Megatron-LM pretraining converges worse with two performance options on -- no NaN, no spike

A small GPT pretrained with the Primus image's Megatron-LM on one node of 8 gfx950 GPUs (pipeline parallel 2 x
data parallel 4, distributed optimizer, bf16) trains normally -- the loss falls, nothing is non-finite, the grad
norm never spikes -- but with the two performance options `train.sh` turns on, its loss and grad norm stay clearly
above the same run without them. The two runs start from the same weights and see the same data. Is that
expected from the options, or is something computing wrong?

## The workload

`train.sh` runs Megatron-LM's own `pretrain_gpt.py` (the copy in the image, unchanged) under `torchrun` on the
node's 8 GPUs:

- 4 layers, hidden 512, 8 heads, SwiGLU FFN 1536, RMSNorm, RoPE, sequence 512, vocabulary 32000, untied output
  layer; TransformerEngine layers, fused attention.
- Megatron's mock data (`--mock-data`, NullTokenizer); `--seed` sets the initial weights and the data.
- Global batch 32, micro-batch 1; Adam (lr 1e-4, cosine to 1e-5, weight decay 0.1), gradient clipping 1.0, bf16,
  distributed optimizer, tensor parallel 1, pipeline parallel 2 (so data parallel 4), 200 iterations.
- Two performance options: `--overlap-grad-reduce --defer-embedding-wgrad-compute`. The reference run is the same
  command with both off (`--no-<flag>` removes an earlier `--<flag>`, see `gpt_train.py`).

Megatron prints, per iteration, ` iteration N/ 200 | ... lm loss: x | ... grad norm: y | ...`.

| File | Content |
| --- | --- |
| `run.sh` | pulls the image and runs the training as is (`run`) and the reference (`ref`) one after the other with Docker, Podman or Apptainer, then prints each run's loss and grad norm |
| `train.sh` | the training command (torchrun + Megatron's arguments); extra arguments are appended |
| `gpt_train.py` | one rank: runs the image's `pretrain_gpt.py`; builds Megatron's C++ dataset helper into a writable cache (the image's folder is read-only for the host user) and skips Megatron's CUDA-only legacy fused kernels |

## Image

| | |
| --- | --- |
| Image (Docker Hub, public) | `rocm/primus:v26.8` (= `v26.8-pytorch2.14-te2.17`), pinned by digest `sha256:79629b5e5ba4...`, about 15 GB |
| ROCm / PyTorch | ROCm 10.1 (TheRock 7.16) / 2.14.0+rocm10.1.0 |
| TransformerEngine / RCCL | 2.17.1 / 2.30.7 |
| Megatron-LM | `/workspace/Primus/third_party/Megatron-LM` at `d3528a21` |

The container's home is `./cache` (TransformerEngine JIT-builds its attention kernels on the first run, about a
minute; kept between runs). `run.sh` sets `AITER_LOG_LEVEL=ERROR`: aiter's per-call warnings otherwise slow
every iteration about 20x.

## Run

```bash
./run.sh                       # the run, then the reference, on the node's 8 GPUs; then the summary
sbatch -p <partition> run.sh   # the same on one SLURM node
SEED=7 ./run.sh                # another seed
```

About 1 minute per run once the image and the kernel cache exist. Measured on MI350X (gfx950), seed 1234,
200 iterations, 2026-12-16:

```
run  iterations=200  iteration 1: loss=10.4812 grad_norm=1.398  last 50: loss=0.5865 grad_norm=0.610
ref  iterations=200  iteration 1: loss=10.4812 grad_norm=1.365  last 50: loss=0.5059 grad_norm=0.516
```

## Debug it

```
> debug tools/numeric-doctor/examples/training/primus_deferred_wgrad_convergence with numeric doctor
```

The run converges worse than its reference; there is no NaN signal to capture.
