# A segment-recurrent LM converges far worse with its fast attention path -- no NaN

A small byte-level language model that reads long files one segment at a time, with a memory of the previous
segment and sliding-window attention, trains on one gfx950 GPU without a NaN with either attention implementation
in the script. With `varlen_attn` (the fast path, the run in question) its training and held-out loss stall far
above the same script with `scaled_dot_product_attention` and an explicit window mask (the reference
implementation the team checks against). Both are meant to compute the same attention: why does one train so much
worse?

## The workload

`train_stream_lm.py` (random init, no download):

- Data: the Python source files of the PyTorch package installed in the image, as bytes; 5% of the files (by name
  hash) held out. Each of the 16 batch rows reads its own stream of files (seeded order), 512 bytes per step; at
  the start of a new file the row's memory is cleared.
- Model: 6 pre-LayerNorm blocks, width 512, 8 heads (head size 64), rotary positions, GELU MLP; bf16 autocast,
  fp32 weights; 19.2 M parameters, byte vocabulary. Every layer attends over the previous segment's inputs to
  that layer (the memory, no gradient, Transformer-XL style) followed by the current segment, causally, through
  a sliding window of 384 positions. A row whose memory was cleared has only its 512 own keys, the others have
  1024, so the rows are packed with cumulative sequence lengths.
- `--attn varlen` (the run in question): `torch.nn.attention.varlen.varlen_attn` on the packed rows with
  `window_size=(384, 0)`. `--attn sdpa` (the reference): `F.scaled_dot_product_attention` per row with the same
  window as an explicit boolean mask.
- Cross-entropy, AdamW (lr 1e-3, 100 warm-up steps, cosine to 10%, weight decay 0.1), `clip_grad_norm_(1.0)`,
  2000 steps (~1.5 min).

Each run prints `step: N  loss: x  grad_norm: y` every 25 steps, `eval: step N  val_loss: x` (held-out files) every
500 steps, and `done: ...` with the mean training loss of the last 200 steps and the final held-out loss.

| File | Content |
| --- | --- |
| `run.sh` | pulls the image and runs both trainings side by side (GPU 0: varlen, GPU 1: sdpa) with Docker, Podman or Apptainer, then prints each run's final losses |
| `train_stream_lm.py` | the data streams, the model and the training loop |

## Image

| | |
| --- | --- |
| Image (Docker Hub, public) | `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0` |
| Digest | `sha256:fe66c7b7b2d746d028471685eab44b399c8a31b89a66bf5ca6c6473cd5432fb1` |
| PyTorch / ROCm | 2.15.0+rocm10.2.0, Python 3.12 |

Nothing is installed or built.

## Run

```bash
./run.sh                       # varlen on GPU 0, sdpa on GPU 1, then the summary
SEED=1 ./run.sh                # another seed
sbatch -p <partition> run.sh   # the same on one SLURM node
```

Measured on MI350X (gfx950), 2000 steps, 2026-12-17 (mean training loss of the last 200 steps / held-out loss at
the end):

| seed | varlen | sdpa |
| --- | --- | --- |
| 0 | 2.363 / 2.502 | 0.697 / 0.829 |
| 1 | 2.449 / 2.524 | 0.726 / 0.854 |
| 2 | 2.438 / 2.478 | 0.719 / 0.803 |

The varlen run's held-out loss hardly moves after step 500 (2.59, 2.56, 2.53 at steps 500, 1000, 1500, seed 0);
the sdpa run's keeps falling (1.49, 1.12, 0.92). The same seed gives the same numbers run after run with either
path. The ROCm 10.1 / PyTorch 2.14 image behaves the same (seed 0: varlen 2.456 / 2.593, sdpa 0.714 / 0.838).

## Debug it

```
> debug tools/numeric-doctor/examples/training/streaming_doc_lm_convergence with numeric doctor
```

The run converges far worse than its SDPA counterpart; there is no NaN signal to capture.
