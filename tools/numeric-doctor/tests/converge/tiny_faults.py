"""Test only: module classes with a planted fault, importable by a reproducer's replay (test_train_tap.py)."""
import torch


def install_foreach_adam_fault(scale=1.3):
    """torch's foreach Adam(W) kernel path applies `scale` x the update -- a wrong optimizer kernel inside the
    step (the hooks around optimizer.step see it). The for-loop path (foreach=False, fused=False: the optimizer
    check's float64 reference) is untouched."""
    import torch.optim.adam as adam
    orig = adam._multi_tensor_adam

    def faulty(params, *a, **kw):
        before = [p.detach().clone() for p in params]
        orig(params, *a, **kw)
        with torch.no_grad():
            for p, b in zip(params, before):
                p.add_((scale - 1.0) * (p - b))
    adam._multi_tensor_adam = faulty


class BiasedLinear(torch.nn.Linear):
    """A Linear whose output is off by 5% of its mean magnitude, the same sign every call -- in float32 / 16-bit
    only, as a wrong low-precision kernel is: the module check's float64 recompute takes the other path. (A fault
    in the formula itself would be recomputed the same way in float64 and is not a kernel fault.)"""

    def forward(self, x):
        y = super().forward(x)
        return y if y.dtype == torch.float64 else y + 0.05 * y.detach().abs().mean()
