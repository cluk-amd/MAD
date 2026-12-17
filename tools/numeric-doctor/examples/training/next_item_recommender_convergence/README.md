# A next-item recommender converges worse in the ROCm 7.2.4 image -- no NaN

A next-item recommender that scores every user against a 5-million-item catalogue trains on one gfx950 GPU
without a NaN, in both AMD PyTorch images below. In the ROCm 7.2.4 image (the one our cluster pins) its loss falls
behind the same run in the ROCm 7.14.1 image (same PyTorch 2.10.0, same script, same seed) within the first few
hundred steps and ends about 0.86 nats (10%) higher, on every seed we tried. Why?

## The workload

`train_rec.py` (random init, no download):

- Model: an item table `Embedding(5_000_000, 128)` (fp32 weights), a user tower (mean of the user's last 20 items'
  embeddings, LayerNorm, a residual MLP 128 -> 512 -> 128, LayerNorm) and a full softmax over the whole catalogue
  scored with the same (tied) item table; bf16 autocast.
- The catalogue softmax (`CatalogueSoftmaxCE`) is one autograd function that works in a single [batch, items] bf16
  buffer allocated once at start: it writes the scores there, turns them into probabilities and then into the
  gradient, in place, so that a 512 x 5M step needs one 4.8 GB buffer instead of four (two of them fp32).
- Data: synthetic sessions rendered on the GPU: 5000 topics, item `i` in topic `i % 5000`, Zipf popularity inside
  a topic; a session is 20 items of one topic (10% replaced by random items) and the label is one more item of the
  topic. The best reachable loss (the in-topic popularity entropy) is 4.72; a uniform guess is 15.4. The seed sets
  the initial weights and the sessions.
- Cross-entropy over all 5M items, fused AdamW (lr 3e-3, 100 warm-up steps, cosine to 10%, betas 0.9/0.98),
  `clip_grad_norm_(1.0)`, batch 512, 1500 steps (~2 min).
- Options: `--batch`, `--micro-batch` (gradient accumulation, default off), `--items`, `--dim`, `--history`,
  `--topics`, `--zipf`, `--lr`, `--steps`, `--seed`.

Each run prints `step: N  loss: x  grad_norm: y` every 10 steps and `done: ... mean loss of the last 200 steps x`.

| File | Content |
| --- | --- |
| `run.sh` | pulls both images and runs the training in each, side by side (GPU 0: ROCm 7.2.4, GPU 1: ROCm 7.14.1), with Docker, Podman or Apptainer, then prints each run's final loss |
| `train_rec.py` | the model, the catalogue softmax, the session generator and the training loop |

## Images

| | rocm72 (the run in question) | rocm714 (the reference) |
| --- | --- | --- |
| Image (Docker Hub, public) | `rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0` | `rocm/pytorch:rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.10.0` |
| Digest | `sha256:4449f856653602317e4101a76fce599c7fcd58ccec2e539951fce5f73083179e` | `sha256:a39b69fe364a2919b66f03688c1505d391678f7e21dc4c77048fbacaba92bed4` |
| PyTorch / ROCm | 2.10.0+rocm7.2.4 | 2.10.0+rocm7.14.1 |

Nothing is installed or built.

## Run

```bash
./run.sh                       # ROCm 7.2.4 on GPU 0, ROCm 7.14.1 on GPU 1, then the summary
SEED=1 ./run.sh                # another seed
sbatch -p <partition> run.sh   # the same on one SLURM node
```

Measured on MI350X (gfx950), 1500 steps, 2026-12-17 (mean loss of the last 200 steps):

| seed | rocm72 | rocm714 |
| --- | --- | --- |
| 0 | 9.640 | 8.796 |
| 1 | 9.680 | 8.775 |
| 2 | 9.647 | 8.819 |

The runs are repeatable: the same seed gives the same numbers to the last digit on another node. The gap opens
after the first ~100 steps: at step 500 the logged loss is 10.72 / 10.27 / 10.68 (rocm72) vs 9.91 / 9.36 / 9.82
(rocm714), at step 1000 9.96 / 9.65 / 9.88 vs 8.93 / 8.71 / 8.97, for seeds 0 / 1 / 2. The grad norm is clipped
in both (its peaks are higher in rocm72: 40-57 vs 22-28).

## Debug it

```
> debug tools/numeric-doctor/examples/training/next_item_recommender_convergence with numeric doctor
```

The run converges worse in the ROCm 7.2.4 image than in the ROCm 7.14.1 one; there is no NaN signal to capture.
