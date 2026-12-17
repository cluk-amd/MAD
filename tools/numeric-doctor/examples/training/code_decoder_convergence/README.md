# A post-norm byte decoder does not learn with its fused norm kernel -- no NaN

A small byte-level decoder with post-norm residual blocks (as in the original Transformer, with RMSNorm) trains on
one gfx950 GPU without a NaN with either norm implementation in the script. With the fused add + RMSNorm kernel
(the fast path, the run in question) its loss drops to the level of the byte frequencies within the first
hundred steps and stays there; the same script with the add and the RMSNorm in plain PyTorch (the reference)
trains normally. Both are meant to compute the same thing: why does one not learn?

## The workload

`train_decoder.py` (random init, no download):

- Data: the Python source files of the vLLM package installed in the image, as bytes; 5% of the files (by name
  hash) held out. A step is 32 random 512-byte windows; the seed sets the initial weights and the windows.
- Model (19.4 M parameters): token + learned position embeddings and a LayerNorm, then 6 post-norm blocks,
  width 512, 8 heads: each block computes `x = RMSNorm(x + attention(x))` and `x = RMSNorm(x + MLP(x))` (causal
  SDPA, GELU MLP); a linear head over the 256 byte values. bf16 autocast, fp32 weights.
- `--norm fused` (the run in question): `RMSNorm(x + s)` through AITER's fused Triton kernel
  (`aiter.ops.triton.normalization.rmsnorm.rmsnorm2d_fwd_with_add`, the AITER that ships in the image).
  `--norm torch` (the reference): the add and the RMSNorm in plain PyTorch (in fp32).
- Next-byte cross-entropy, AdamW (lr 1e-3, 300 warm-up steps, cosine to 10%, betas 0.9/0.98, weight decay 0.01),
  `clip_grad_norm_(1.0)`, 2500 steps (~1 min).

Each run prints `step: N  loss: x  grad_norm: y` every 25 steps, `eval: step N  val_loss: x  val_acc: y` (held-out
files, next-byte accuracy) every 500 steps and `done: ...` with the mean training loss of the last 200 steps and
the final held-out loss and accuracy.

| File | Content |
| --- | --- |
| `run.sh` | pulls the image and runs both trainings side by side (GPU 0: fused, GPU 1: torch) with Docker, Podman or Apptainer, then prints each run's final losses |
| `train_decoder.py` | the data, the model and the training loop |

## Image

| | |
| --- | --- |
| Image (Docker Hub, public) | `vllm/vllm-openai-rocm:v0.33.0-rocm100` |
| Digest | `sha256:4fcd39b758b660c4e9c345c021e2ea8f0ccdb31e3c32507d676cc3005ae83fba` |
| PyTorch / ROCm | 2.13.0+rocm10.0.0, Triton 3.8.0, Python 3.12 |

Only its PyTorch, Triton and AITER are used (the vLLM server entrypoint is bypassed); nothing is installed or
built.

## Run

```bash
./run.sh                       # fused on GPU 0, torch on GPU 1, then the summary
SEED=1 ./run.sh                # another seed
sbatch -p <partition> run.sh   # the same on one SLURM node
```

Measured on MI350X (gfx950), 2500 steps, 2026-12-17 (mean training loss of the last 200 steps / held-out loss /
held-out next-byte accuracy at the end):

| seed | fused | torch |
| --- | --- | --- |
| 0 | 3.274 / 3.266 / 0.240 | 0.546 / 0.592 / 0.828 |
| 1 | 3.274 / 3.266 / 0.240 | 0.549 / 0.597 / 0.827 |
| 2 | 3.271 / 3.266 / 0.240 | 0.558 / 0.596 / 0.826 |

The fused run's held-out loss is 3.27 at every evaluation from step 500 on (the torch run's: 1.08, 0.79, 0.68,
0.62 at steps 500 to 2000, seed 0), also with lr 5e-4 or with 4 or 8 blocks; 3.27 is what predicting the byte
frequencies alone gives. The same seed gives the same numbers run after run on one node (the torch run's last
digit can differ between nodes: 0.5458 / 0.5463). Neither run has a NaN or an Inf.

## Debug it

```
> debug tools/numeric-doctor/examples/training/code_decoder_convergence with numeric doctor
```

The run does not converge with the fused kernel, while its PyTorch counterpart does; there is no NaN signal to
capture.
