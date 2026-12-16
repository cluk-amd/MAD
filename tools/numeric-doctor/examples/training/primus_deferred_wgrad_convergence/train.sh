#!/bin/bash
# The training run, inside the image: Megatron-LM GPT pretraining on the 8 GPUs of one node (torchrun, one process
# per GPU), Megatron's mock data. Extra arguments are appended to Megatron's: a later value wins (`--seed 7`,
# `--train-iters 50`), and `--no-<flag>` removes an earlier `--<flag>` switch (gpt_train.py).
#
#   bash train.sh [<Megatron arguments>...]
#
# Environment: NPROC=8 (GPUs), MASTER_PORT=29517, MEGATRON_DIR (the image's Megatron-LM).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec torchrun --nproc-per-node "${NPROC:-8}" --master-port "${MASTER_PORT:-29517}" "$HERE/gpt_train.py" \
  --num-layers 4 --hidden-size 512 --ffn-hidden-size 1536 --num-attention-heads 8 \
  --seq-length 512 --max-position-embeddings 512 \
  --untie-embeddings-and-output-weights --position-embedding-type rope --normalization RMSNorm --swiglu \
  --disable-bias-linear --transformer-impl transformer_engine --attention-backend fused \
  --mock-data --tokenizer-type NullTokenizer --vocab-size 32000 \
  --micro-batch-size 1 --global-batch-size 32 --train-iters 200 \
  --lr 1e-4 --min-lr 1e-5 --lr-decay-style cosine --lr-warmup-iters 0 --weight-decay 0.1 --clip-grad 1.0 \
  --bf16 --use-distributed-optimizer --tensor-model-parallel-size 1 --pipeline-model-parallel-size 2 \
  --overlap-grad-reduce --defer-embedding-wgrad-compute \
  --log-interval 1 --eval-iters 0 --eval-interval 100000 --seed 1234 \
  "$@"
