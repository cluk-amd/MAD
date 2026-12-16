This directory contains the training examples of using Numeric Doctor.

| Example | What it is |
| --- | --- |
| [`qwen3_moe_gradient_nan_nohint/`](qwen3_moe_gradient_nan_nohint/) | Qwen3 MoE FSDP+TP+EP training (torchtitan) on 8 gfx950 GPUs: grad_norm jumps to the thousands and beyond on some steps, then `Loss is not finite`; one command on a Slurm + Apptainer cluster |
| [`te_mxfp4_convergence/`](te_mxfp4_convergence/) | A small GPT trained from scratch with TransformerEngine MXFP4 on one gfx950 GPU: no NaN, no spike, but its loss settles clearly above the same model in bf16 (a convergence gap); public Primus image |
