# A multiple-instance classifier stays at chance with its fused bag-max kernel -- no NaN

A multiple-instance learning (MIL) model for Python source trains on one gfx950 GPU without a NaN with either
pooling implementation in the script. A bag is a run of consecutive source lines and is labelled positive when one
of its lines contains `yield`; only the bag labels are used for training. With the team's fused bag-max kernel (the
fast path, the run in question) the training loss stalls around 0.3-0.4 and the held-out bag accuracy stays at
chance (0.50); the same script with the bag max in plain PyTorch (the reference) reaches a held-out loss of ~0 and
100% accuracy. Both are meant to compute the same thing: why does one not learn?

## The workload

`train_mil.py` (random init, no download):

- Data: the Python source files of the standard library in the image (files with at least 100 non-trivial lines),
  10% of the files (by name hash) held out. A bag is 24-96 consecutive lines (each cut to 64 bytes) of one file; half
  the bags of a step are windows around a `yield` line (positive), half are windows without one (negative). A step
  is 64 bags (padded to 96 lines per bag in total, so that the convolutions see one shape; the padding lines belong
  to an extra bag that is dropped). The seed sets the initial weights and the bags.
- Model: a line scorer -- byte embedding (32), two Conv1d layers (128 channels, kernel 5, GELU), a max over the
  line's positions, an MLP to one score per line -- and max pooling of the line scores into the bag score.
  `--pool fused` (the run in question) takes the bag max with the team's Triton kernel in `bag_kernels.py` (one pass
  over the lines with 64-bit atomics; it also records which line attained the max, and the backward sends the
  bag's gradient to that line). `--pool torch` (the reference) uses `torch.scatter_reduce(..., "amax")`.
- Binary cross-entropy with logits on the bag scores, Adam (lr 1e-3, 100 warm-up steps, cosine), 2000 steps
  (~2 min), float32.

Each run prints `step: N  loss: x  acc: y` every 100 steps, `eval: step N  val_loss: x  val_acc: y  line_loc: z`
every 500 steps (1024 held-out bags; `line_loc` is the fraction of positive bags whose top-scoring line, by a plain
argmax over the line scores, contains `yield`) and `done: ...` with the mean training loss of the last 200 steps
and the final held-out numbers.

| File | Content |
| --- | --- |
| `run.sh` | pulls the image and runs both trainings side by side (GPU 0: fused, GPU 1: torch) with Docker, Podman or Apptainer, then prints each run's final numbers |
| `train_mil.py` | the data, the model, the pooling and the training loop |
| `bag_kernels.py` | the team's fused bag-max kernel and its autograd wrapper |

## Image

| | |
| --- | --- |
| Image (Docker Hub, public) | `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0` |
| Digest | `sha256:fe66c7b7b2d746d028471685eab44b399c8a31b89a66bf5ca6c6473cd5432fb1` |
| PyTorch / ROCm | 2.15.0+rocm10.2.0, Python 3.12 |

Nothing is installed or built.

## Run

```bash
./run.sh                       # fused on GPU 0, torch on GPU 1, then the summary
SEED=1 ./run.sh                # another seed
sbatch -p <partition> run.sh   # the same on one SLURM node
```

Measured on MI350X (gfx950), 2000 steps, 2026-12-18 (mean training loss of the last 200 steps / held-out bag loss
/ held-out bag accuracy / line localisation at the end):

| seed | fused | torch |
| --- | --- | --- |
| 0 | 0.388 / 0.629 / 0.497 / 1.00 | 0.000 / 0.000 / 1.000 / 1.00 |
| 1 | 0.368 / 0.622 / 0.504 / 1.00 | 0.000 / 0.000 / 1.000 / 1.00 |
| 2 | 0.374 / 0.632 / 0.502 / 1.00 | 0.000 / 0.000 / 1.000 / 1.00 |

The fused run's held-out bag accuracy is ~0.50 at every evaluation from step 500 on (seed 0: 0.512, 0.500, 0.497,
0.497), while its line scorer finds the `yield` lines as well as the torch run's (`line_loc` 1.00); the torch run
is at 1.000 from step 500 on. A repeat of seed 0 gave 0.390 / 0.623 / 0.500 (fused) and 0.000 / 0.000 / 1.000
(torch): the last digits move from run to run. Neither run has a NaN or an Inf. The ROCm 7.2.4 / PyTorch 2.10 image gives the same
picture (seed 0: 0.386 / 0.628 / 0.503 vs 0.000 / 0.000 / 1.000).

## Debug it

```
> debug tools/numeric-doctor/examples/training/code_bag_mil_convergence with numeric doctor
```

The run does not learn with the fused kernel, while its PyTorch counterpart does; there is no NaN signal to capture.
