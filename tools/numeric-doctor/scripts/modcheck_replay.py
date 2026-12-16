#!/usr/bin/env python3
"""Replay a module-check reproducer without the model (debug-numeric convergence mode, `step4-lockstep.md`).

    python3 scripts/modcheck_replay.py <modcheck_<module>.pt> [--iters 20] [--device cuda]

The file (written by scripts/diff_tap/nd_lockstep.py at the lockstep window's first step) holds one call of one
module: the module itself (its class must be importable here: the model's own image), its inputs, the gradient
its output received, the autocast state of the run (torch's and TransformerEngine's fp8 / fp4 recipe), and the
float64 (TE modules: float32) results of the same call. The replay runs
the call -- forward under the run's autocast, backward with that gradient -- `--iters` times on the device and
compares each result (out, grad_in<i>, grad.<param>) with the float64 one:

  MODCHECK_REPLAY result=<r> rel=<median over iters> capture=<rel in the model run> consistency=<mean cosine of
                  the iters' errors>
  MODCHECK_REPLAY_RESULT=<WRONG|CLEAN> worst=<result> rel=<..> ref_rel=<..>   (last line)

WRONG: the worst result's error exceeds --ratio (3) x its error in the --ref-env replay, given with --ref-rel
(a number from a replay in the good configuration) -- or, without it, the rel the model run saw is reproduced
(within 2x) and exceeds --floor (bf16 0.02). Run it in the bad configuration and in the good one (the switch
the seeds wave named, e.g. TORCH_BLAS_PREFER_HIPBLASLT=0): WRONG in one, CLEAN in the other is the verdict.
"""
import argparse
import sys


def _model_src(capsule):
    """A module class defined in the training script pickles as __main__.<Class>: a package ships that file as
    model_src/<file>.py beside capsule/ -- load it and give __main__ its names, so the capsule unpickles."""
    import glob
    import importlib.util
    import os
    import __main__
    d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(capsule))), "model_src")
    for f in sorted(glob.glob(os.path.join(d, "*.py"))):
        spec = importlib.util.spec_from_file_location("nd_model_src_" + os.path.basename(f)[:-3], f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)          # imported under its own name: its `if __name__ == "__main__"` stays off
        for k, v in vars(mod).items():
            if isinstance(v, type) and not hasattr(__main__, k):
                setattr(__main__, k, v)


def _te_autocast(recipe):
    """TransformerEngine's fp8 / fp4 autocast with the run's recipe (None: no-op)."""
    import contextlib
    if recipe is None:
        return contextlib.nullcontext()
    import transformer_engine.pytorch as te
    if hasattr(te, "fp8_autocast"):
        return te.fp8_autocast(enabled=True, fp8_recipe=recipe)
    return te.autocast(enabled=True, recipe=recipe)


def run(torch, rec, dev):
    m = rec["module"].to(dev)
    m.zero_grad(set_to_none=True)          # every iteration starts clean: parameter gradients accumulate
    ins = [x.to(dev).detach().requires_grad_(x.is_floating_point()) if torch.is_tensor(x) and x.is_floating_point()
           else (x.to(dev) if torch.is_tensor(x) else x) for x in rec["inputs"]]
    enabled, dtype = rec["autocast"]
    with torch.autocast(dev, dtype=dtype, enabled=enabled), _te_autocast(rec.get("te_recipe")):
        out = m(*ins)
    o = out[0] if isinstance(out, (tuple, list)) else out
    torch.autograd.backward(o, rec["grad_out"].to(dev))
    res = {"out": o.detach()}
    for i, x in enumerate(ins):
        if torch.is_tensor(x) and x.requires_grad and x.grad is not None:
            res["grad_in%d" % i] = x.grad.detach()
    for pn, p in m.named_parameters():
        if p.grad is not None:
            res["grad." + pn] = p.grad.detach()
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("capsule")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--device")
    p.add_argument("--ratio", type=float, default=3.0)
    p.add_argument("--floor", type=float, default=0.02)
    p.add_argument("--ref-rel", type=float, help="the worst result's rel in a replay in the good configuration")
    a = p.parse_args(argv)
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    _model_src(a.capsule)
    rec = torch.load(a.capsule, map_location="cpu", weights_only=False)
    errs = {}
    for _ in range(a.iters):
        for k, v in run(torch, rec, dev).items():
            ref = rec["ref64"].get(k)
            if ref is None:
                continue
            e = (v.double().cpu() - ref).reshape(-1)
            errs.setdefault(k, []).append(e)
    rows = {}
    for k, es in errs.items():
        ref = rec["ref64"][k]
        den = ref.norm().item() or 1e-30
        rels = sorted(e.norm().item() / den for e in es)
        cos = []
        for i in range(1, len(es)):
            na, nb = es[0].norm().item(), es[i].norm().item()
            if na > 0 and nb > 0:
                cos.append((es[0] @ es[i]).item() / (na * nb))
        cap = rec["actual"].get(k)
        caprel = ((cap.double() - ref).norm().item() / den) if cap is not None else float("nan")
        rows[k] = (rels[len(rels) // 2], caprel, sum(cos) / len(cos) if cos else float("nan"))
        print("MODCHECK_REPLAY result=%s rel=%.4g capture=%.4g consistency=%.3f" % (k, *rows[k]))
    worst = max(rows, key=lambda k: rows[k][0])
    rel, caprel, _ = rows[worst]
    if a.ref_rel is not None:
        wrong = rel > a.ratio * a.ref_rel
    else:
        wrong = rel > a.floor and caprel == caprel and rel > caprel / 2
    print("MODCHECK_REPLAY_RESULT=%s worst=%s rel=%.4g ref_rel=%s module=%s" % (
        "WRONG" if wrong else "CLEAN", worst, rel, "-" if a.ref_rel is None else "%.4g" % a.ref_rel,
        rec["module_name"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
