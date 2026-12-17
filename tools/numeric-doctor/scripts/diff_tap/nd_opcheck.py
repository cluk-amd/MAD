# debug-numeric convergence mode: the OP CHECK of the module probe (ND_DIFF_OPCHECK=<regex on aten op names>) --
# installed by sitecustomize when torch is imported; no model edit (`converge-quick.md` *The decisive tests*).
#
# The module probe sees module calls; an op outside every module's forward -- a loss, a custom autograd.Function, a
# functional helper in the training loop -- it cannot. In the probe's window (ND_DIFF_LOCKSTEP_FROM / _STEPS, the
# step the telemetry tap counts) every call of a matching GEMM-family op (mm, addmm, bmm, baddbmm and their .out
# forms) is recomputed in float64 on the same inputs, right after it ran, and compared:
#   {"step", "op", "shapes", "dtype", "rel", "max_abs", "frac_off", "rows_off", "numel"}  -> <out>/opcheck.jsonl
# rel = ||out - ref|| / ||ref||; frac_off = the fraction of elements off by more than the dtype's tolerance;
# rows_off = rows (dim -2) holding any such element. Outputs over ND_DIFF_OPCHECK_MAXEL elements (2^31) are
# checked on row blocks so the float64 copy stays bounded. ND_DIFF_OPCHECK_MAX calls (16) at most.
import json
import os
import re

import nd_lockstep

_C = {"n": 0, "file": None}
_TOL = {"torch.bfloat16": 0.05, "torch.float16": 0.01, "torch.float32": 1e-3}
_OPS = ("mm", "addmm", "bmm", "baddbmm")


def _say(msg):
    print("[diff-tap] " + msg, flush=True)


def _rank():
    return int(os.environ.get("RANK", "0") or 0)


def _write(rec):
    if _C["file"] is None:
        d = os.environ.get("ND_DIFF_OUT", ".")
        os.makedirs(d, exist_ok=True)
        r = _rank()
        _C["file"] = open(os.path.join(d, "opcheck.jsonl" if r == 0 else "opcheck.r%d.jsonl" % r), "a")
    _C["file"].write(json.dumps(rec) + "\n")
    _C["file"].flush()


def _ref_block(torch, name, args, kwargs, r0, r1):
    """float64 reference of rows r0:r1 of the op's output (dim -2)."""
    a = args
    if name == "mm":
        return a[0][r0:r1].double() @ a[1].double()
    if name == "bmm":
        return a[0][:, r0:r1].double() @ a[1].double()
    beta, alpha = kwargs.get("beta", 1), kwargs.get("alpha", 1)
    if name == "addmm":
        bias = a[0].double()
        bias = bias[r0:r1] if bias.dim() == 2 and bias.shape[0] > 1 else bias
        return beta * bias + alpha * (a[1][r0:r1].double() @ a[2].double())
    if name == "baddbmm":
        bias = a[0].double()
        bias = bias[:, r0:r1] if bias.dim() == 3 and bias.shape[1] > 1 else bias
        return beta * bias + alpha * (a[1][:, r0:r1].double() @ a[2].double())
    raise ValueError(name)


def _check(torch, name, args, kwargs, out):
    rows = out.shape[-2]
    maxel = int(float(os.environ.get("ND_DIFF_OPCHECK_MAXEL", str(1 << 31))))
    per_row = max(1, out.numel() // max(rows, 1))
    blk = max(1, min(rows, maxel // per_row))
    tol = _TOL.get(str(out.dtype), 1e-3)
    num = den = 0.0
    max_abs, off, rows_off = 0.0, 0, 0
    scale = None
    for r0 in range(0, rows, blk):
        r1 = min(rows, r0 + blk)
        ref = _ref_block(torch, name, args, kwargs, r0, r1)
        got = out[..., r0:r1, :].double()
        d = (got - ref)
        num += float((d * d).sum())
        den += float((ref * ref).sum())
        if scale is None:   # the tolerance scale: the reference's typical magnitude (first block)
            scale = float(ref.abs().mean()) or 1.0
        bad = d.abs() > tol * (ref.abs() + scale)
        off += int(bad.sum())
        rows_off += int(bad.reshape(-1, bad.shape[-2], bad.shape[-1]).any(dim=-1).any(dim=0).sum())
        max_abs = max(max_abs, float(d.abs().max()))
        del ref, got, d, bad
    return {"rel": (num / den) ** 0.5 if den > 0 else (0.0 if num == 0 else float("inf")), "max_abs": max_abs,
            "frac_off": off / max(out.numel(), 1), "rows_off": rows_off, "rows": rows, "numel": out.numel()}


def install(torch):
    rx = os.environ.get("ND_DIFF_OPCHECK")
    if not rx:
        return
    pat = re.compile(rx)
    cap = int(os.environ.get("ND_DIFF_OPCHECK_MAX", "16"))
    from torch.utils._python_dispatch import TorchDispatchMode

    class OpCheck(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            try:
                name = func.overloadpacket.__name__
                if (name in _OPS and _C["n"] < cap and pat.search(str(func))
                        and nd_lockstep.in_window(nd_lockstep._L.get("step", -1))):
                    res = kwargs.get("out", out) if isinstance(out, (tuple, list)) else out
                    # float64 outputs are the tap's own references (the module probe recomputes in the window)
                    if torch.is_tensor(res) and res.is_floating_point() and res.dtype != torch.float64 and res.dim() >= 2:
                        _C["n"] += 1
                        rec = {"step": nd_lockstep._L.get("step", -1), "op": str(func), "dtype": str(res.dtype),
                               "shapes": [list(x.shape) for x in args if torch.is_tensor(x)]}
                        rec.update(_check(torch, name, args, kwargs, res))
                        _write(rec)
            except Exception as e:                            # noqa: BLE001 -- the check never stops the run
                _write({"step": nd_lockstep._L.get("step", -1), "op": str(func), "error": repr(e)[:200]})
            return out

    OpCheck().__enter__()       # for the whole run: a cheap test outside the window
    _say("op check on %r (GEMM-family ops, window steps %d-%d, at most %d calls)"
         % (rx, nd_lockstep.window()[0], nd_lockstep.window()[1] - 1, cap))
