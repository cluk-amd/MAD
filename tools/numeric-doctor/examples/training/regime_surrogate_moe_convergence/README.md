# A mixture-of-experts surrogate model converges worse after an image upgrade -- no NaN

A mixture-of-experts surrogate for a regime-switching simulator trains on one gfx950 GPU without a NaN in both AMD
PyTorch images below. After moving from the PyTorch 2.10 image to the PyTorch 2.12 image (same ROCm 7.14.1), its
loss ends almost three times higher than in the previous image (same script, same seed), from the first steps on.
Nothing in the script changed. Why?

## The workload

`train_moe.py` (random init, no download):

- Data: a regime-switching simulator, generated on the GPU and the same in every run: an input `x` of 32 numbers
  falls into one of 16 regimes (the nearest of 16 fixed directions), and each regime maps `x` to 16 outputs through
  its own small nonlinear function, plus noise. A step is 8192 fresh samples; the held-out set is 65,536 samples.
  The seed sets the initial weights and the training samples.
- Model: Linear(32 -> 256), two residual mixture-of-experts layers (LayerNorm, a router, 8 expert MLPs
  256 -> 512 -> GELU -> 256, top-1 routing, a Switch-style load-balancing loss), LayerNorm, Linear(256 -> 16);
  bf16 autocast, fp32 weights; 4.2 M parameters.
- The experts' matmuls run through the team's grouped-GEMM Triton kernel in the script (`grouped_mm_kernel`): the
  tokens are sorted by expert and one program per expert walks over its rows, the output columns and K. Its
  backward uses the same kernel for the input gradient and PyTorch matmuls for the weight gradient.
- Normalised MSE (predicting the mean gives 1.0), AdamW (lr 1e-3, 100 warm-up steps, cosine to 5%, weight decay
  0.01), `clip_grad_norm_(1.0)`, 1500 steps (~35 s).

Each run prints `step: N  loss: x  grad_norm: y` every 25 steps, `eval: step N  val_loss: x` every 250 steps and
`done: ...` with the mean training loss of the last 100 steps and the final held-out loss.

| File | Content |
| --- | --- |
| `run.sh` | pulls both images and runs the training in each, side by side (GPU 0: current, GPU 1: previous), with Docker, Podman or Apptainer, then prints each run's final losses |
| `train_moe.py` | the simulator, the grouped-GEMM kernel, the model and the training loop |

## Images

| | current (the run in question) | previous (the reference) |
| --- | --- | --- |
| Image (Docker Hub, public) | `rocm/pytorch:rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.12.0` | `rocm/pytorch:rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.10.0` |
| Digest | `sha256:cc9b00f90b85c97b015b040fa55c8d1b404b7cacc6ad57d74ee3451c97508da1` | `sha256:a39b69fe364a2919b66f03688c1505d391678f7e21dc4c77048fbacaba92bed4` |
| PyTorch / ROCm | 2.12.0+rocm7.14.1 | 2.10.0+rocm7.14.1 |

Nothing is installed or built.

## Run

```bash
./run.sh                       # current on GPU 0, previous on GPU 1, then the summary
SEED=1 ./run.sh                # another seed
sbatch -p <partition> run.sh   # the same on one SLURM node
```

Measured on MI350X (gfx950), 1500 steps, 2026-12-17 (mean training loss of the last 100 steps / held-out loss at
the end):

| seed | current | previous |
| --- | --- | --- |
| 0 | 0.347 / 0.344 | 0.130 / 0.128 |
| 1 | 0.355 / 0.353 | 0.131 / 0.130 |
| 2 | 0.352 / 0.350 | 0.132 / 0.130 |
| 3 | 0.356 / 0.355 | 0.133 / 0.132 |

The same seed gives the same numbers run after run in either image. The newer ROCm 10.2 / PyTorch 2.15 image
gives the current image's result (seed 0: 0.348 / 0.345).

## Debug it

```
> debug tools/numeric-doctor/examples/training/regime_surrogate_moe_convergence with numeric doctor
```

The run converges worse in the current image than in the previous one; there is no NaN signal to capture.
