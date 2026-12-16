This directory contains the training examples of using Numeric Doctor.

| Example | What it is |
| --- | --- |
| [`qwen3_moe_gradient_nan_nohint/`](qwen3_moe_gradient_nan_nohint/) | Qwen3 MoE FSDP+TP+EP training (torchtitan) on 8 gfx950 GPUs: grad_norm jumps to the thousands and beyond on some steps, then `Loss is not finite`; one command on a Slurm + Apptainer cluster |
| [`te_mxfp4_convergence/`](te_mxfp4_convergence/) | A small GPT trained from scratch with TransformerEngine MXFP4 on one gfx950 GPU: no NaN, no spike, but its loss settles clearly above the same model in bf16 (a convergence gap); public Primus image |
| [`qwen_ft_convergence_a/`](qwen_ft_convergence_a/) | A Qwen2.5-0.5B-Instruct fine-tune on one gfx950 GPU: no NaN, no spike, but with the trainer's current defaults its loss falls behind the last release's settings (`--lr-schedule torch`) and the gap grows; public vLLM ROCm image |
| [`qwen_ft_convergence_b/`](qwen_ft_convergence_b/) | A Qwen2.5-0.5B-Instruct fine-tune on one gfx950 GPU: no NaN, no spike, but it settles a few percent above the last release's launcher settings (`TORCH_BLAS_PREFER_HIPBLASLT=0`); public vLLM ROCm image |
| [`qwen_ft_convergence_c/`](qwen_ft_convergence_c/) | A Qwen2.5-0.5B-Instruct fine-tune on one gfx950 GPU: no NaN, but with the trainer's current defaults its loss starts far above the checkpoint's and settles well above the last release's settings (`--rmsnorm hf`); public vLLM ROCm image |
| [`qwen_ft_convergence_d/`](qwen_ft_convergence_d/) | A Qwen2.5-0.5B-Instruct fine-tune on one gfx950 GPU: no NaN, no spike, but on hipBLASLt (torch's default) its loss settles clearly above the same run on rocBLAS; public vLLM ROCm image |
| [`qwen_ft_convergence_e/`](qwen_ft_convergence_e/) | A Qwen2.5-0.5B-Instruct fine-tune on one gfx950 GPU: no NaN, no spike, but with the multi-tensor AdamW (the new default) its grad norm settles ~5% lower than with the per-parameter loop the last release ran (`--foreach 0`) -- the curves should be the same; public vLLM ROCm image |
| [`qwen_ft_convergence_f/`](qwen_ft_convergence_f/) | A Qwen2.5-0.5B-Instruct FSDP2 fine-tune on 8 gfx950 GPUs: no NaN, no spike, the loss on track, but the grad norm 3-4x the last release's settings (`--tied-grad-scale none`) from the first step; public vLLM ROCm image |
| [`qwen_ft_convergence_g/`](qwen_ft_convergence_g/) | A Qwen2.5-0.5B-Instruct FSDP2 fine-tune on 8 gfx950 GPUs: no NaN, no spike, but its loss settles above the last release's launcher settings (`--data-shards 8`) and its grad norm is higher; public vLLM ROCm image |
