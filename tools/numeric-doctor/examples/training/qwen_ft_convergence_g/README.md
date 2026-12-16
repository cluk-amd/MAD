# An FSDP2 fine-tune of Qwen2.5-0.5B converges worse than with the last release's settings -- no NaN, no spike

We fine-tune Qwen2.5-0.5B-Instruct on Python source with FSDP2 on the 8 GPUs of one node. With the trainer's
current defaults the run trains -- the loss falls, nothing is non-finite -- but it settles above the same
fine-tune with our last release's launcher, which passed `--data-shards 8`; the new launcher leaves
`--data-shards` at its default. Is something computing wrong?

## The workload

`finetune_fsdp.py` fine-tunes the real Qwen2.5-0.5B-Instruct checkpoint with FSDP2 (`fully_shard` on every decoder
layer and the root; fp32 weights, bf16 autocast), data-parallel over the 8 GPUs of one node (`torchrun`):

- Data: the Python standard library's source files in the image, tokenized into 512-token chunks, 4 chunks per rank
  and step; the seed sets the chunk order (the weights always start from the checkpoint).
- AdamW (lr 2e-5, no weight decay), `clip_grad_norm_(1.0)`, 150 steps.
- run `current`: the defaults; run `release`: the same command with `--data-shards 8`.

Rank 0 prints `step: N  loss: x  grad_norm: y` (the loss averaged over the ranks).

| File | Content |
| --- | --- |
| `run.sh` | pulls the image (and the checkpoint), runs the two configurations one after the other (8 GPUs each) with Docker, Podman or Apptainer, then prints each run's mean loss and grad norm over its first 10 and last 50 steps |
| `finetune_fsdp.py` | the model, the data and the training loop |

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
./run.sh                       # current, then release (8 GPUs each), then the summary
sbatch -p <partition> run.sh   # the same on one SLURM node
MODEL_DIR=/path/to/Qwen2.5-0.5B-Instruct ./run.sh    # with a local copy of the checkpoint
```

Measured on MI350X (gfx950), seed 0, 150 steps, 2026-12-16 (single runs):

```
current   steps=150 first10: loss=1.579 grad_norm=9.929  last50: loss=1.359 grad_norm=7.359
release   steps=150 first10: loss=1.517 grad_norm=3.738  last50: loss=1.242 grad_norm=2.760
```

Between seeds the last-50 mean loss of one configuration moves by about 0.03.

## Debug it

```
> debug tools/numeric-doctor/examples/training/qwen_ft_convergence_g with numeric doctor
```

The run converges worse than its `--data-shards 8` counterpart; there is no NaN signal to capture.
