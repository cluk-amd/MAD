# MXFP4 training converges worse than bf16 -- no NaN, no spike

A small GPT trained from scratch with TransformerEngine's MXFP4 recipe on one gfx950 GPU trains normally --
the loss falls, nothing is non-finite, the grad norm never spikes -- but it settles clearly above the same model
trained in bf16. Is that what 4-bit training costs, or is something computing wrong?

## The workload

`train_te.py` is a byte-level language model trained from scratch (random init, no download):

- 8 blocks, hidden 1024, 8 heads; each block a TransformerEngine `LayerNormLinear` (QKV), torch SDPA (causal),
  a TE `Linear` (output projection) and a TE `LayerNormLinear` + GELU + TE `Linear` MLP; bf16 weights.
- Data: the Python standard library's source files in the image, as bytes, 8 x 512 per step; the seed sets the
  initial weights and the order of the chunks.
- AdamW (lr 3e-4, 50 warm-up steps, weight decay 0.1), `clip_grad_norm_(1.0)`, 400 steps.
- `--precision mxfp4` (the run in question): every TE module under `MXFP4BlockScaling()`, the recipe's defaults.
  `--precision bf16`: the same modules without TE's autocast.

Each step prints `step: N  loss: x  grad_norm: y`.

| File | Content |
| --- | --- |
| `run.sh` | pulls the image and runs the MXFP4 and the bf16 training side by side with Docker, Podman or Apptainer, then prints the last 50 steps' mean loss and grad norm of each |
| `train_te.py` | the model, the data and the training loop |

## Image

| | |
| --- | --- |
| Image (Docker Hub, public) | `rocm/primus:pytorch-2.12.0-rocm7.14.0a20260608_te-2.14.0.dev0-e6ede467_v26.4` |
| PyTorch / ROCm | 2.12.0+rocm7.14.0a20260608 |
| TransformerEngine | 2.14.0.dev0+e6ede467 |
| amd-aiter | 0.1.12.post2.dev214 |

aiter builds its kernels on first use: `run.sh` keeps them in `./cache` (writable, kept between runs) and makes
one short warm-up run first.

## Run

```bash
./run.sh                       # MXFP4 on GPU 0 and bf16 on GPU 1, then the summary
sbatch -p <partition> run.sh   # the same on one SLURM node
```

Measured on MI350X (gfx950), seed 0, 400 steps, 2026-12-16 (last 50 steps' mean; single runs, the loss moves by
about 0.1 between seeds):

```
mxfp4  steps=400 loss=2.779 grad_norm=1.380
bf16   steps=400 loss=2.264 grad_norm=1.220
```

## Debug it

```
> debug tools/numeric-doctor/examples/training/te_mxfp4_convergence with numeric doctor
```

The run converges worse than its bf16 counterpart; there is no NaN signal to capture.
