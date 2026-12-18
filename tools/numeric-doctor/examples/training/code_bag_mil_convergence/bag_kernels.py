"""Max pooling of instance scores into variable-size bags (multiple-instance learning): bag_score[b] = max over the
instances i of bag b of score[i], plus the instance that attained it (the backward routes the gradient to it).

One Triton pass over the instances: each score is mapped to an order-preserving signed 32-bit key, packed with its
instance index as (key << 32) | i, and combined into the bag's slot with a 64-bit tl.atomic_max."""
import torch
import triton
import triton.language as tl

EMPTY = -(1 << 63)


@triton.jit
def _bag_max_kernel(score_ptr, bag_ptr, packed_ptr, N, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    x = tl.load(score_ptr + offs, mask=m, other=0.0)
    b = tl.load(bag_ptr + offs, mask=m, other=0)
    bits = x.to(tl.int32, bitcast=True)
    key = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)          # float order == signed int order
    packed = (key.to(tl.int64) << 32) | offs.to(tl.int64)
    tl.atomic_max(packed_ptr + b, packed, mask=m)


class BagMax(torch.autograd.Function):
    @staticmethod
    def forward(ctx, score, bag, num_bags):
        score = score.contiguous().float()
        packed = torch.full((num_bags,), EMPTY, device=score.device, dtype=torch.int64)
        n = score.numel()
        _bag_max_kernel[(triton.cdiv(n, 1024),)](score, bag.contiguous(), packed, n, BLOCK=1024, num_warps=4)
        key = (packed >> 32).to(torch.int32)
        val = torch.where(key >= 0, key, key ^ 0x7FFFFFFF).view(torch.float32)
        arg = packed & 0xFFFFFFFF
        ctx.save_for_backward(arg)
        ctx.n = n
        return val

    @staticmethod
    def backward(ctx, g):
        (arg,) = ctx.saved_tensors
        grad = torch.zeros(ctx.n, device=g.device, dtype=g.dtype)
        grad.index_add_(0, arg, g)
        return grad, None, None


def bag_max(score, bag, num_bags):
    """score [N] float, bag [N] int (bag of each instance, every bag non-empty) -> [num_bags]"""
    return BagMax.apply(score, bag, num_bags)
