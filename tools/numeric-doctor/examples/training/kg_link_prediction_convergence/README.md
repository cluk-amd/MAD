# A knowledge-graph link predictor converges worse after a PyTorch upgrade -- no NaN

A link-prediction model for a knowledge graph (entity embeddings and an MLP query encoder) trains on one gfx950 GPU
without a NaN in both AMD PyTorch images below. After moving from the PyTorch 2.8 image to the PyTorch 2.10 image
(same ROCm 7.2.4), its loss falls much more slowly and ends clearly above the run in the previous image (same
script, same seed). Why?

## The workload

`train_kg.py` (random init, no download):

- Data: a generated graph, the same in every run: 200,000 entities with a hidden type (100 types), 32 relations,
  each mapping the head's type to the tail's type. A step is 8192 (head, relation) queries; the true tail is ranked
  against 255 uniformly sampled entities. The seed sets the initial weights and the queries.
- Model: an entity table (200,000 x 512), a relation table (32 x 512) and a query encoder
  `MLP([e_head; e_rel])` (1024 -> 1024 -> GELU -> 512); score = query . e_candidate / sqrt(512). The entity table is
  the bulk of the parameters, so it is trained with sparse gradients (`nn.Embedding(..., sparse=True)`) and
  `SparseAdam`; the rest with `Adam` (lr 3e-3, `clip_grad_norm_(1.0)` on the dense parameters).
- Softmax cross-entropy over the 256 candidates, 3000 steps (~1 min). A model that has learned the entity types
  reaches ~1.2-1.4 (a few sampled negatives have the right type too); chance is ln 256 = 5.55.

Each run prints `step: N  loss: x  grad_norm: y` every 50 steps, `eval: step N  val_loss: x  hits@1: y` (16,384
held-out queries) every 500 steps and `done: ... mean loss of the last 100 steps x, val_loss y ...`.

| File | Content |
| --- | --- |
| `run.sh` | pulls both images and runs the training in each, side by side (GPU 0: current, GPU 1: previous), with Docker, Podman or Apptainer, then prints each run's final losses |
| `train_kg.py` | the graph generator, the model and the training loop |

## Images

| | current (the run in question) | previous (the reference) |
| --- | --- | --- |
| Image (Docker Hub, public) | `rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0` | `rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.8.0` |
| Digest | `sha256:4449f856653602317e4101a76fce599c7fcd58ccec2e539951fce5f73083179e` | `sha256:d909ec7b7251b2882340d66c0001e77f5e7c3848566d2cf81b4c08b34683cd31` |
| PyTorch / ROCm | 2.10.0+rocm7.2.4 | 2.8.0+rocm7.2.4 |

Nothing is installed or built.

## Run

```bash
./run.sh                       # current on GPU 0, previous on GPU 1, then the summary
SEED=1 ./run.sh                # another seed
sbatch -p <partition> run.sh   # the same on one SLURM node
```

Measured on MI350X (gfx950), 3000 steps, 2026-12-17 (mean training loss of the last 100 steps / held-out loss at
the end):

| seed | current | previous |
| --- | --- | --- |
| 0 | 1.641 / 1.647 | 1.380 / 1.378 |
| 1 | 1.640 / 1.664 | 1.380 / 1.387 |
| 2 | 1.646 / 1.660 | 1.380 / 1.385 |

In the middle of the run the gap is larger: at step 1000 the held-out loss is 3.53 (current) vs 1.70 (previous),
seed 0. The same seed gives the same numbers run after run in either image.

## Debug it

```
> debug tools/numeric-doctor/examples/training/kg_link_prediction_convergence with numeric doctor
```

The run converges worse in the current image than in the previous one; there is no NaN signal to capture.
