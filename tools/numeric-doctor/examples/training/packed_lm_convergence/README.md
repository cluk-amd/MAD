# A packed-document GPT converges worse with flex attention than with SDPA -- no NaN

A small byte-level GPT trained from scratch on packed documents (document masking) on one gfx950 GPU trains
without a NaN with either attention implementation in the script. With compiled `flex_attention` and a block
mask (the run in question) its training and held-out loss end clearly above the same script with
`scaled_dot_product_attention` and the same mask as a dense tensor (the reference), and the flex run's curve is
bumpy and changes from run to run with the same seed. Both compute the same attention: why does one train worse?

## The workload

`train_lm.py` (random init, no download):

- Model: 6 pre-LayerNorm blocks, width 256, 16 heads (head size 16), learned positions, GELU MLP; bf16 autocast,
  fp32 weights; 5.4 M parameters, byte vocabulary.
- Data: the Python standard library's source files in the image, as bytes; 5% of the files (by name hash) held
  out. Documents are packed into 8 rows; each token attends causally within its own document. The sequence
  length warms up 256 -> 512 -> 1024 over the first 300 steps, then 2048. The seed sets the initial weights and
  the document order.
- `--attn flex` (the run in question): `torch.compile(flex_attention)` with a `BlockMask` from
  `create_block_mask` (document ids), with the kernel options the script sets. `--attn sdpa` (the reference):
  `F.scaled_dot_product_attention` with the same mask as a dense boolean tensor.
- Cross-entropy, AdamW (lr 1e-3, 100 warm-up steps, cosine to 10%, weight decay 0.1), `clip_grad_norm_(1.0)`,
  1500 steps (~45 s).

Each run prints `step: N  seq: L  loss: x  grad_norm: y` every 10 steps, `eval: N  loss: x` (held-out files,
full length) every 250 steps, and `done: ...` with the mean training loss of the last 200 steps and the final
held-out loss.

| File | Content |
| --- | --- |
| `run.sh` | pulls the image and runs both trainings side by side (GPU 0: flex, GPU 1: sdpa) with Docker, Podman or Apptainer, then prints each run's final losses |
| `train_lm.py` | the model, the data and the training loop |

## Image

| | |
| --- | --- |
| Image (Docker Hub, public) | `vllm/vllm-openai-rocm:v0.33.0-rocm100` |
| Digest | `sha256:4fcd39b758b660c4e9c345c021e2ea8f0ccdb31e3c32507d676cc3005ae83fba` |
| PyTorch / ROCm | 2.13.0+rocm10.0.0 (HIP 7.15), Python 3.12 |

Only its PyTorch is used; nothing is installed or built.

## Run

```bash
./run.sh                       # flex on GPU 0, sdpa on GPU 1, then the summary
SEED=1 ./run.sh                # another seed
sbatch -p <partition> run.sh   # the same on one SLURM node
```

Measured on MI350X (gfx950), 1500 steps, 2026-12-17 (mean training loss of the last 200 steps / held-out loss
at the end):

| seed | flex | sdpa |
| --- | --- | --- |
| 0 | 2.239 / 2.308 | 2.016 / 2.075 |
| 1 | 2.387 / 2.402 | 2.117 / 2.084 |
| 2 | 2.038 / 2.143 | 1.979 / 2.082 |

Run to run, same seed (0), same node type: the flex run's final held-out loss was 2.308, 2.348, 2.282 and 2.498
in four runs, and its logged loss differs between runs from step 10 on; the sdpa run's was 2.075, 2.070 and
2.070 (first difference at step 210).

## Debug it

```
> debug tools/numeric-doctor/examples/training/packed_lm_convergence with numeric doctor
```

The run converges worse than its SDPA counterpart; there is no NaN signal to capture.
