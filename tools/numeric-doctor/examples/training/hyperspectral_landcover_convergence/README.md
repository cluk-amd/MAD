# A hyperspectral land-cover classifier trains far worse in one image -- no NaN

A per-pixel land-cover classifier for hyperspectral scenes trains on one gfx950 GPU without a NaN in both AMD
PyTorch images below. In the ROCm 10.1 / PyTorch 2.14 image (the one the team uses) its training loss ends about
three times above the same run in the newer ROCm 10.2 / PyTorch 2.15 image, and the held-out loss is clearly worse
too (same script, same seed). Why?

## The workload

`train_hsi.py` (random init, no download):

- Data: hyperspectral scenes rendered on the GPU, 128 bands per pixel. A scene is a mosaic of regions, each one of
  8 land-cover classes with its own illumination; a pixel is its class's reference spectrum times the
  illumination, mixed with up to 30% of another class, plus sensor noise. Classes come in pairs that differ only by
  a narrow absorption feature. A step is `--batch` (6) scenes of `--scene` (4096) x 4096 pixels; every pixel is a
  training row. The seed sets the initial weights and the scenes.
- Model (bf16 weights): LayerNorm over the bands, Linear(128 -> 128), a pre-norm residual MLP block
  (LayerNorm, Linear, GELU, Linear), LayerNorm and a linear head over 8 classes, applied to every pixel.
- Per-pixel cross-entropy, AdamW (lr 2e-3, 20 warm-up steps, cosine to 10%), `clip_grad_norm_(1.0)`, 300 steps
  (~5 min). Held-out: 16 smaller scenes (1024 x 1024).
- Memory: ~225 GiB of GPU memory per run (a 288 GB MI350X / MI355X).

Each run prints `step: N  loss: x  grad_norm: y` every 10 steps, `eval: step N  val_loss: x  val_acc: y` every 50
steps and `done: ... mean loss of the last 50 steps x, val_loss y ...`.

| File | Content |
| --- | --- |
| `run.sh` | pulls both images and runs the training in each, side by side (GPU 0: current, GPU 1: newer), with Docker, Podman or Apptainer, then prints each run's final losses |
| `train_hsi.py` | the scene renderer, the model and the training loop |

## Images

| | current (the run in question) | newer (the reference) |
| --- | --- | --- |
| Image (Docker Hub, public) | `rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0` | `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0` |
| Digest | `sha256:099f59a3bee9c436f5cc57db6bc6076fdeda579c57e9e22ae40f856d5905b3e4` | `sha256:fe66c7b7b2d746d028471685eab44b399c8a31b89a66bf5ca6c6473cd5432fb1` |
| PyTorch / ROCm | 2.14.0+rocm10.1.0 | 2.15.0+rocm10.2.0 |

Nothing is installed or built. The team cannot move to the newer image yet (other dependencies are pinned to the
current one).

## Run

```bash
./run.sh                       # current on GPU 0, newer on GPU 1, then the summary
SEED=1 ./run.sh                # another seed
sbatch -p <partition> run.sh   # the same on one SLURM node
```

Measured on MI350X (gfx950), 300 steps, 2026-12-17 (mean training loss of the last 50 steps / held-out loss at
the end):

| seed | current | newer |
| --- | --- | --- |
| 0 | 0.981 / 0.436 | 0.294 / 0.302 |
| 1 | 1.052 / 0.463 | 0.293 / 0.304 |
| 2 | 0.940 / 0.387 | 0.297 / 0.307 |

The same seed gives the same numbers run after run in either image.

## Debug it

```
> debug tools/numeric-doctor/examples/training/hyperspectral_landcover_convergence with numeric doctor
```

The run converges worse in the current image than in the newer one; there is no NaN signal to capture.
