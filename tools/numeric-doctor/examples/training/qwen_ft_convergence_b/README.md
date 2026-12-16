# A Qwen2.5-0.5B fine-tune converges worse since the launcher stopped forcing rocBLAS -- no NaN, no spike

We fine-tune Qwen2.5-0.5B-Instruct on Python source. Our last release's launcher exported
`TORCH_BLAS_PREFER_HIPBLASLT=0`; the new one leaves torch's default BLAS (hipBLASLt) in place. Since then
the fine-tune trains normally -- the loss falls, nothing is non-finite, the grad norm never spikes -- but it
settles a few percent above the release's. Is that rounding noise, or is something computing wrong?

## The workload

`finetune.py` fine-tunes the real Qwen2.5-0.5B-Instruct checkpoint (fp32 weights, bf16 autocast) on one GPU:

- Data: the Python standard library's source files in the image, tokenized into 512-token chunks, 16 chunks
  per step; the seed sets the chunk order (the weights always start from the checkpoint).
- AdamW (peak lr 2e-5, no weight decay), a linear warmup over 20 steps, `clip_grad_norm_(1.0)`, 600 steps.
- run `current`: the defaults; run `release`: the same command with `TORCH_BLAS_PREFER_HIPBLASLT=0`.

Each step prints `step: N  loss: x  grad_norm: y`.

| File | Content |
| --- | --- |
| `run.sh` | pulls the image (and the checkpoint), runs the two configurations side by side on GPU 0 and GPU 1 with Docker, Podman or Apptainer, then prints each run's mean loss and grad norm over its first 10 and last 50 steps |
| `finetune.py` | the model, the data and the training loop |

## Image

| | |
| --- | --- |
| Image (Docker Hub, public, pinned by digest) | `vllm/vllm-openai-rocm:v0.33.0-rocm100@sha256:4fcd39b758b660c4e9c345c021e2ea8f0ccdb31e3c32507d676cc3005ae83fba` |
| PyTorch / ROCm | 2.13.0+rocm10.0.0 |
| transformers | 5.20.2 |
| Checkpoint | `Qwen/Qwen2.5-0.5B-Instruct` (Hugging Face, revision `7ae5576`), downloaded once into `./models`, or `MODEL_DIR=<local copy>` |

Only the image's PyTorch and transformers are used; its vLLM entrypoint is bypassed.

## Run

```bash
./run.sh                       # current (GPU 0) and release (GPU 1), then the summary
sbatch -p <partition> run.sh   # the same on one SLURM node
MODEL_DIR=/path/to/Qwen2.5-0.5B-Instruct ./run.sh    # with a local copy of the checkpoint
```

Measured on MI350X (gfx950), seed 0, 600 steps, 2026-12-16 (single runs):

```
current   steps=600 first10: loss=1.522 grad_norm=5.537  last50: loss=0.948 grad_norm=3.966
release   steps=600 first10: loss=1.522 grad_norm=5.500  last50: loss=0.897 grad_norm=3.875
```

Between seeds the last-50 mean loss of one configuration moves by about 0.03.

## Debug it

```
> debug tools/numeric-doctor/examples/training/qwen_ft_convergence_b with numeric doctor
```

The run converges worse than its `TORCH_BLAS_PREFER_HIPBLASLT=0` counterpart; there is no NaN signal to capture.
