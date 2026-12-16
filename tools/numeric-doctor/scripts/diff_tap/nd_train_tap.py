# debug-numeric convergence mode: the training switches and the training telemetry of the diff tap -- imported
# by sitecustomize.py when torch (or TransformerEngine) is imported; no model edit (`step2-converge.md`).
#
# SWITCHES (configs.py, extras):
#   ND_DIFF_AUTOCAST=0       every torch.autocast region runs with enabled=False (the weights' dtype: a model whose
#                            weights are themselves bf16 stays bf16 -- the switch only removes autocast)
#   ND_DIFF_OPTIM=forloop    torch.optim optimizers built with foreach=False, fused=False
#   ND_DIFF_DETERMINISTIC=1  torch.use_deterministic_algorithms(True, warn_only=True), cudnn deterministic
#   ND_DIFF_TE_FP8=0         TransformerEngine fp8_autocast / autocast entered with enabled=False
#
# TELEMETRY (ND_DIFF_TELEMETRY=<every N optimizer steps>, with ND_DIFF_OUT): <dir>/telemetry.jsonl, per logged
# step three records, in the order they happen:
#   {"step": t, "kind": "act",   "v": {module: [l2, l2_sub, s1..sK]}}  output of every module that owns
#                                                            parameters, summed over the step's calls (micro-batches)
#   {"step": t, "kind": "grad",  "v": {param: [...]}}         each parameter's gradient as backward wrote it (a
#                                                            post-accumulate-grad hook: before any clipping)
#   {"step": t, "kind": "param", "v": {param: [...]}}         each parameter, after optimizer.step
#   {"step": t, "kind": "hparam", "h": {"g<i>.<key>": value}}   each param group's hyperparameters for the step
# s_k = <x_sub, r_k>: x_sub = x at a fixed stride (<= 1M elements; l2_sub its norm), r_k K = ND_DIFF_TELEMETRY_K
# (4) fixed random-sign vectors seeded from the tensor's name and shape -- the same in every run, so
# sqrt(mean_k (s_k(A) - s_k(B))^2) / l2_sub estimates ||x_A - x_B|| / ||x|| between two runs without keeping a
# copy of x (telemetry_compare.py). Names: the module tree found from the optimizer's parameters (a gc scan at
# the first step); activations come from a global forward hook, keyed by module until then (step 0 included),
# their signs seeded by class and shape. One host read per record. Every rank writes its own file
# (telemetry.r<rank>.jsonl; rank 0 telemetry.jsonl); a DTensor (FSDP2 / TP) is summarised as this rank's local shard,
# its name suffixed `@shard` (comparable across arms rank by rank, not across ranks).
# ND_DIFF_TELEMETRY_ACT=0 drops the activation records (cost: K random-sign passes over every output).
# LOCKSTEP (ND_DIFF_LOCKSTEP) and the MODULE CHECK (ND_DIFF_MODCHECK) ride on these hooks: nd_lockstep.py.
import json
import os
import zlib

import nd_lockstep

_K = int(os.environ.get("ND_DIFF_TELEMETRY_K", "4"))
_CAP = 1 << 20                       # elements projected per tensor (a fixed-stride subsample above it)
_MIN = int(os.environ.get("ND_DIFF_TELEMETRY_MIN", "256"))   # smaller tensors (local shards) are not recorded
_T = {"step": 0, "names": None, "mods": None, "acc": {}, "hooks": False, "opt": None, "file": None, "gacc": {},
      "early": False}


def _say(msg):
    print("[diff-tap] " + msg, flush=True)


# ---- switches ----------------------------------------------------------------------------------------------


def patch_switches(torch):
    if os.environ.get("ND_DIFF_AUTOCAST") == "0":
        ac = torch.amp.autocast_mode.autocast
        oinit = ac.__init__

        def __init__(self, device_type, dtype=None, enabled=True, cache_enabled=None):
            return oinit(self, device_type, dtype=dtype, enabled=False, cache_enabled=cache_enabled)
        ac.__init__ = __init__
        _say("switch autocast off (torch.autocast enabled=False)")
    if os.environ.get("ND_DIFF_OPTIM") == "forloop":
        import functools
        import inspect
        n = 0
        for name in dir(torch.optim):
            cls = getattr(torch.optim, name)
            if not (isinstance(cls, type) and issubclass(cls, torch.optim.Optimizer)) or cls is torch.optim.Optimizer:
                continue
            params = inspect.signature(cls.__init__).parameters
            keys = [k for k in ("foreach", "fused") if k in params]
            if not keys:
                continue

            def wrap(oinit, keys=keys):
                @functools.wraps(oinit)
                def __init__(self, *a, **kw):
                    for k in keys:
                        kw[k] = False
                    return oinit(self, *a, **kw)
                return __init__
            cls.__init__ = wrap(cls.__init__)
            n += 1
        _say("switch optimizers -> for-loop (foreach=False, fused=False on %d classes)" % n)
    if os.environ.get("ND_DIFF_DETERMINISTIC") == "1":
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        _say("switch deterministic algorithms on (warn_only)")


def patch_te(mod):
    """ND_DIFF_TE_FP8=0: TransformerEngine's fp8 autocast context managers, entered disabled."""
    for attr in ("fp8_autocast", "autocast"):
        f = getattr(mod, attr, None)
        if f is None or getattr(f, "_nd_wrapped", False):
            continue

        def wrapped(*a, _f=f, **kw):
            kw["enabled"] = False
            return _f(*a[1:], **kw) if a else _f(**kw)   # the first positional parameter is `enabled`
        wrapped._nd_wrapped = True
        setattr(mod, attr, wrapped)
        _say("switch TransformerEngine %s.%s -> enabled=False" % (mod.__name__, attr))


# ---- telemetry ---------------------------------------------------------------------------------------------


def _pname(p):
    n = _T["names"].get(id(p), "?")
    pl = getattr(p, "placements", None)
    return n + "@shard" if pl and any(type(x).__name__ == "Shard" for x in pl) else n


def _tfile():
    """telemetry.jsonl on rank 0 (and a single process), telemetry.r<rank>.jsonl on the others."""
    r = int(os.environ.get("RANK", "0") or 0)
    return "telemetry.jsonl" if r == 0 else "telemetry.r%d.jsonl" % r


def _summ(torch, name, x):
    """[l2, l2_sub, s1..sK] as a float64 tensor on x's device (no host read). The projections run over a fixed
    stride subsample of <= _CAP (1M) elements (the stride depends on the size only: every run samples the same
    elements) -- K random-sign vectors over a 136M-element embedding or a 1.2G-element logits tensor would cost
    GBs; l2 is over the whole tensor."""
    if hasattr(x, "to_local"):              # a DTensor (FSDP2 / TP): this rank's shard
        x = x.to_local()
    if x.numel() < _MIN:
        return None                         # a few elements: projections estimate nothing (a 16-element bias shard)
    v = x.detach().reshape(-1)
    stride = max(1, -(-v.numel() // _CAP))
    vs = v[::stride].float()
    seed = zlib.crc32(("%s|%s" % (name, tuple(x.shape))).encode()) & 0x7fffffff
    g = torch.Generator(device=v.device)
    g.manual_seed(seed)
    r = torch.randint(0, 2, (_K, vs.numel()), generator=g, device=v.device, dtype=torch.int8).float().mul_(2).sub_(1)
    full = torch.linalg.vector_norm(v, dtype=torch.float32).reshape(1)
    # elementwise, never a GEMM: the telemetry must not run on the BLAS a switch changes (a [K, n] x [n] product
    # went to rocBLAS in the reference arm and cost ~30 s a step, 2026-12-16)
    return torch.cat([full, vs.norm().reshape(1), r.mul_(vs).sum(dim=1)]).double()


def _write(torch, kind, items):
    if not items:
        return
    items = {k: v for k, v in items.items() if v is not None}
    if not items:
        return
    names = list(items)
    vals = torch.stack([items[n].to("cpu") if items[n].device.type != "cpu" else items[n] for n in names]).tolist()
    if _T["file"] is None:
        os.makedirs(os.environ["ND_DIFF_OUT"], exist_ok=True)
        _T["file"] = open(os.path.join(os.environ["ND_DIFF_OUT"], _tfile()), "a")
    _T["file"].write(json.dumps({"step": _T["step"], "kind": kind, "v": dict(zip(names, vals))}) + "\n")
    _T["file"].flush()


def _discover(torch, opt):
    """Parameter and module names from the module tree(s) that own the optimizer's parameters."""
    import gc
    pids = {id(p) for g in opt.param_groups for p in g["params"]}
    allm = [o for o in gc.get_objects() if isinstance(o, torch.nn.Module)]
    kids = {id(c) for m in allm for c in m.children()}
    # the root of each tree that holds the optimizer's parameters: a module that is nobody's child
    tops = [m for m in allm if id(m) not in kids and any(id(p) in pids for p in m.parameters())]
    names, mods = {}, {}
    for k, top in enumerate(tops):
        pre = "" if len(tops) == 1 else "m%d." % k
        for n, p in top.named_parameters():
            names.setdefault(id(p), pre + n)
        for n, m in top.named_modules():
            if id(m) not in mods and any(True for _ in m.parameters(recurse=False)):
                mods[id(m)] = ((pre + n) or type(m).__name__, m)
    for g in opt.param_groups:                                # parameters outside any module
        for i, p in enumerate(g["params"]):
            names.setdefault(id(p), "param%d" % i)
    _T["names"], _T["mods"] = names, mods
    nd_lockstep.install_modcheck(torch, mods)
    _say("telemetry: %d parameters, %d modules with parameters%s" % (
        len(names), len(mods), "" if os.environ.get("ND_DIFF_TELEMETRY_ACT", "1") != "0" else " (no activations)"))


def _act(mod, inp, out):
    """Global forward hook: the output of every module that owns parameters, from the first step on (keyed by the
    module until the first optimizer step names it; then only the modules of the optimizer's tree)."""
    import torch
    if nd_lockstep.BUSY[0] or not _on() or next(mod.parameters(recurse=False), None) is None:
        return
    if _T["mods"] is not None:
        e = _T["mods"].get(id(mod))
        if e is None:
            return
        name = e[0]
    else:
        name = id(mod)
    x = out[0] if isinstance(out, (tuple, list)) else out
    if not torch.is_tensor(x) or not x.is_floating_point():
        return
    with torch.no_grad():
        s = _summ(torch, type(mod).__name__, x)           # seeded by class and shape: the same before naming
        if s is None:
            return
        a = _T["acc"].get(name)
        _T["acc"][name] = s if a is None else torch.cat([(a[:2] ** 2 + s[:2] ** 2).sqrt(), a[2:] + s[2:]])


def _guard(fn, *a):
    """The module / optimizer check never stops the run it watches: a failure is a line, not an exception in the
    user's step."""
    try:
        fn(*a)
    except Exception as e:                                    # noqa: BLE001
        _say("%s failed at step %d: %r -- training continues" % (getattr(fn, "__name__", "check"), _T["step"], e))


def _on():
    every = int(os.environ.get("ND_DIFF_TELEMETRY", "1") or 1)
    return _T["step"] % max(every, 1) == 0


def _pre(opt, args, kwargs):
    import torch
    if _T["opt"] is None:
        _T["opt"] = opt
    if opt is not _T["opt"]:                                  # one optimizer: the first that steps
        return
    if _T["names"] is None:
        _discover(torch, opt)
    _guard(nd_lockstep.opt_pre, torch, opt, _T["step"], _T["names"])
    _guard(_hparams, opt)
    if not _on():
        _T["acc"] = {}
        _T["gacc"] = {}
        _guard(nd_lockstep.check, torch, _T["step"], os.environ["ND_DIFF_OUT"])
        return
    with torch.no_grad():
        acc = {(_T["mods"][k][0] if k in _T["mods"] else None) if not isinstance(k, str) else k: v
               for k, v in _T["acc"].items()}
        acc.pop(None, None)
        _write(torch, "act", acc)
        _T["acc"] = {}
        g = dict(_T["gacc"])                     # the hooked, pre-clip gradients; others as the optimizer sees them
        _T["gacc"] = {}
        for grp in opt.param_groups:
            for p in grp["params"]:
                if p.grad is not None:
                    n = _pname(p)
                    if n not in g:
                        g[n] = _summ(torch, n, p.grad)
        _write(torch, "grad", g)
    _guard(nd_lockstep.check, torch, _T["step"], os.environ["ND_DIFF_OUT"])


def _grad_hooks(torch, root):
    """At the first forward call: every parameter of the model gets a post-accumulate-grad hook, so the telemetry
    reads each gradient as backward wrote it -- BEFORE the script's clip_grad_norm_ (read in the optimizer's
    pre-hook, a x8 gradient on one weight inflated the global norm, clipping shrank every gradient and the record
    said GLOBAL instead of naming the weight, 2026-12-16). FSDP2 runs these hooks on the sharded gradient, after
    the reduce-scatter."""
    _T["early"] = True
    n = 0
    for name, p in root.named_parameters():
        if not p.requires_grad:
            continue
        pl = getattr(p, "placements", None)
        nm = name + ("@shard" if pl and any(type(x).__name__ == "Shard" for x in pl) else "")

        def hook(par, _n=nm):
            if _on() and par.grad is not None and not nd_lockstep.BUSY[0]:
                with torch.no_grad():
                    _T["gacc"][_n] = _summ(torch, _n, par.grad)
        p.register_post_accumulate_grad_hook(hook)
        n += 1
    _say("telemetry: gradients read before clipping (%d parameters hooked)" % n)


def _data(mod, args):
    """The batch each step starts from, hashed (nd_collcheck.data_fingerprint): one record per step and rank."""
    import torch
    import nd_collcheck
    if nd_lockstep.BUSY[0]:
        return
    if not _T.get("early"):
        _grad_hooks(torch, mod)
    rec = nd_collcheck.data_fingerprint(torch, args, _T["step"])
    if rec is not None:
        if _T["file"] is None:
            os.makedirs(os.environ["ND_DIFF_OUT"], exist_ok=True)
            _T["file"] = open(os.path.join(os.environ["ND_DIFF_OUT"], _tfile()), "a")
        _T["file"].write(json.dumps(rec) + "\n")
        _T["file"].flush()


def _hparams(opt):
    """The hyperparameters this step uses, per param group (lr after the scheduler, betas, eps, weight decay, ...):
    a schedule or a config that differs between two runs shows here before any tensor does."""
    h = {}
    for gi, grp in enumerate(opt.param_groups):
        for k, v in grp.items():
            if k == "params":
                continue
            if hasattr(v, "item") and getattr(v, "numel", lambda: 2)() == 1:
                v = v.item()
            if isinstance(v, (tuple, list)) and all(isinstance(x, (int, float)) for x in v):
                v = list(v)
            if isinstance(v, (int, float, bool, list)) or v is None:
                h["g%d.%s" % (gi, k)] = v
    if _T["file"] is None:
        os.makedirs(os.environ["ND_DIFF_OUT"], exist_ok=True)
        _T["file"] = open(os.path.join(os.environ["ND_DIFF_OUT"], _tfile()), "a")
    _T["file"].write(json.dumps({"step": _T["step"], "kind": "hparam", "h": h}) + "\n")
    _T["file"].flush()


def _post(opt, args, kwargs):
    import torch
    if opt is not _T["opt"]:
        return
    _guard(nd_lockstep.opt_post, torch, opt, os.environ["ND_DIFF_OUT"])
    if _on():
        with torch.no_grad():
            pv = {}
            for grp in opt.param_groups:
                for p in grp["params"]:
                    n = _pname(p)
                    pv[n] = _summ(torch, n, p)
            _write(torch, "param", pv)
    _T["step"] += 1
    nd_lockstep.set_step(_T["step"])
    nd_lockstep.sync(torch, opt, _T["step"], [p for grp in opt.param_groups for p in grp["params"]])


def install_telemetry(torch):
    if not os.environ.get("ND_DIFF_OUT") or not os.environ.get("ND_DIFF_TELEMETRY"):
        return
    from torch.optim.optimizer import register_optimizer_step_post_hook, register_optimizer_step_pre_hook
    if os.environ.get("ND_DIFF_TELEMETRY_ACT", "1") != "0":
        torch.nn.modules.module.register_module_forward_hook(_act)
    torch.nn.modules.module.register_module_forward_pre_hook(_data)
    register_optimizer_step_pre_hook(_pre)
    register_optimizer_step_post_hook(_post)
    nd_lockstep.set_step(0)
    _say("telemetry on: every %s optimizer step(s), K=%d" % (os.environ["ND_DIFF_TELEMETRY"], _K))
