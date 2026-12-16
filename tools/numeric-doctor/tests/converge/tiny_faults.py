"""Test only: module classes with a planted fault, importable by a reproducer's replay (test_train_tap.py)."""
import torch


class BiasedLinear(torch.nn.Linear):
    """A Linear whose output is off by 5% of its mean magnitude, the same sign every call -- in float32 / 16-bit
    only, as a wrong low-precision kernel is: the module check's float64 recompute takes the other path. (A fault
    in the formula itself would be recomputed the same way in float64 and is not a kernel fault.)"""

    def forward(self, x):
        y = super().forward(x)
        return y if y.dtype == torch.float64 else y + 0.05 * y.detach().abs().mean()
