# A likelihood-based multiple-choice model diverges with its fused NLL kernel -- no NaN

A small byte-level language model is trained on one gfx950 GPU to pick the true continuation of a Python source
snippet among four candidates by sequence likelihood. With the team's fused sequence-NLL kernel (the fast path,
the run in question) the training loss climbs into the hundreds and the held-out choice accuracy ends below chance;
the same script with the NLL summed in plain PyTorch (the reference) trains normally. No NaN, no Inf. Both are
meant to compute the same thing: why does one diverge?

## The workload

`train_mc.py` (random init, no download):

- Data: the Python source files of the standard library in the image; 5% of the files (by name hash) held out.
  An item is 192 bytes of context and K = 4 candidate continuations of 96 bytes: the true next 96 bytes and three
  blocks from other files, in random order. A step is 32 items (128 sequences of 288 bytes). The seed sets the
  initial weights and the items.
- Model (~3.3 M parameters): a byte-level causal transformer (4 pre-LN blocks, width 256, 4 heads, learned
  positions, tied input / output embeddings), float32.
- Score of a candidate: its length-normalised log-likelihood given the context, i.e. `-NLL / 96`, where `NLL` is
  the sum of the candidate bytes' negative log-probabilities. `--score fused` (the run in question) computes the
  per-sequence NLL with the team's Triton kernel in `seq_kernels.py` (one program per block of sequences, streaming
  over the time axis; its backward is written out in PyTorch). `--score torch` (the reference) computes it with a
  masked `torch.sum`.
- Loss: cross-entropy over the 4 candidate scores (a sequence-level, multiple-choice objective); AdamW (lr 6e-4,
  100 warm-up steps, cosine to 10%), `clip_grad_norm_(1.0)`, 2000 steps (~40 s). Chance accuracy is 0.25.

Each run prints `step: N  loss: x  acc: y` every 100 steps, `eval: step N  val_loss: x  val_acc: y` (640 held-out
items) every 500 steps and `done: ...` with the mean training loss of the last 200 steps and the final held-out
loss and choice accuracy.

| File | Content |
| --- | --- |
| `run.sh` | pulls the image and runs both trainings side by side (GPU 0: fused, GPU 1: torch) with Docker, Podman or Apptainer, then prints each run's final losses |
| `train_mc.py` | the data, the model, the scoring and the training loop |
| `seq_kernels.py` | the team's fused sequence-NLL kernel and its autograd wrapper |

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

Measured on MI350X (gfx950), 2000 steps, 2026-12-17 (mean training loss of the last 200 steps / held-out loss /
held-out choice accuracy at the end):

| seed | fused | torch |
| --- | --- | --- |
| 0 | 348.8 / 300.7 / 0.144 | 0.869 / 0.993 / 0.567 |
| 1 | 189.1 / 179.7 / 0.200 | 0.747 / 0.880 / 0.617 |
| 2 | 371.9 / 320.0 / 0.133 | 0.630 / 0.861 / 0.661 |

The fused run's held-out loss grows at every evaluation (seed 0: 112, 199, 264, 301 at steps 500 to 2000; the torch
run's: 1.45, 1.19, 1.06, 0.99). A repeat of seed 0 gave 188.3 / 187.5 / 0.219 (fused) and 0.712 / 0.818 / 0.678
(torch): the numbers move from run to run, the gap does not. The ROCm 7.14.1 / PyTorch 2.12 image gives the same
picture (seed 0: 264.9 / 239.7 / 0.144 vs 0.818 / 0.955 / 0.589).

## Debug it

```
> debug tools/numeric-doctor/examples/training/next_block_choice_convergence with numeric doctor
```

The run diverges with the fused kernel, while its PyTorch counterpart trains; there is no NaN signal to capture.
