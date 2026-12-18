"""Fused per-sequence negative log-likelihood: nll[b] = -sum_t mask[b, t] * logp[b, t], streamed over the time axis in
blocks (one program per block of sequences). Masked positions are read as 0. The backward is the closed form."""
import torch
import triton
import triton.language as tl


@triton.jit
def _seq_nll_kernel(lp_ptr, len_ptr, out_ptr, B, T, stride_b, BLOCK_B: tl.constexpr, BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    rmask = rows < B
    lens = tl.load(len_ptr + rows, mask=rmask, other=0)
    acc = tl.zeros([BLOCK_B], dtype=tl.float32)
    for t0 in range(0, T, BLOCK_T):
        t = t0 + tl.arange(0, BLOCK_T)
        m = rmask[:, None] & (t[None, :] < lens[:, None])
        lp = tl.load(lp_ptr + rows[:, None] * stride_b + t[None, :], mask=m, other=0.0)
        acc -= tl.sum(lp, axis=1)
    tl.store(out_ptr + rows, acc, mask=rmask)


class SeqNLL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lp, lengths):
        lp = lp.contiguous().float()
        B, T = lp.shape
        out = torch.empty(B, device=lp.device, dtype=torch.float32)
        _seq_nll_kernel[(triton.cdiv(B, 32),)](lp, lengths, out, B, T, lp.stride(0), BLOCK_B=32, BLOCK_T=32, num_warps=4)
        ctx.save_for_backward(lengths)
        ctx.T = T
        return out

    @staticmethod
    def backward(ctx, g):
        (lengths,) = ctx.saved_tensors
        mask = torch.arange(ctx.T, device=g.device)[None, :] < lengths[:, None]
        return -g[:, None] * mask.float(), None


def seq_nll(lp, lengths):
    return SeqNLL.apply(lp, lengths)
