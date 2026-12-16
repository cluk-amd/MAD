# debug-numeric convergence mode: LOCKSTEP and the MODULE CHECK of the diff tap -- called from nd_train_tap.py's
# optimizer-step hooks; no model edit (`step4-lockstep.md`).
#
# LOCKSTEP (ND_DIFF_LOCKSTEP=save|load, ND_DIFF_LOCKSTEP_DIR=<dir> shared by the arms, ND_DIFF_LOCKSTEP_FROM=<S>
# (1), ND_DIFF_LOCKSTEP_STEPS=<R> (3)): two configurations drift apart step by step, so their tensors are never
# compared from the same state after the first step. In lockstep the reference arm (save) writes, after each
# optimizer step t-1, the state the next step starts from -- every parameter, the optimizer's state (moments, step
# counts; each arm keeps its own hyperparameters and implementation flags), the CPU and GPU random-number state -- to <dir>/state_<t>.pt for t in [S, S + R); the other arms (load) wait for that file
# and load it at the same point. Every step of the window is then ONE step of each configuration from the same
# weights, moments and random numbers, on the same batch (the arms share the seed): its telemetry differences are
# one step's numerics, nothing accumulated. ~3 x the parameters' bytes per step on disk (fp32 Adam).
#
# MODULE CHECK (ND_DIFF_MODCHECK=<regex on module names>, ND_DIFF_MODCHECK_MAX=<n> (2), in the lockstep window):
# for each matching module (the first n), its first call of the step is recorded -- inputs, output, autocast
# state; its full backward hook gives grad_output and grad_input; its parameters' gradients come from
# post-accumulate-grad hooks. The same call is recomputed in float64 (a deep copy of the module, autocast and
# TransformerEngine's fp8 / fp4 autocast off; float32 for a module that refuses float64 -- TE's: `ref` on each
# record; a recompute that fails writes an `error` record), and each
# result -- out, grad_in<i>, grad.<param> (read by a post-accumulate-grad hook, before any clip_grad_norm_ the
# script applies: in the optimizer's pre-hook the gradients are already clipped) -- is compared: rel = ||actual - ref|| / ||ref||, and the error vector
# (a fixed-stride subsample) is kept across the window: `consistency` = the mean pairwise cosine of a result's
# errors over the window's steps. Rounding of a correct kernel is uncorrelated from step to step (~0); a kernel
# that is wrong the same way every call repeats its error (-> 1). <out>/modcheck.jsonl, one record per step and
# result, and a summary per result at the window's end; <out>/modcheck_<module>.pt at the window's first step:
# the module, its inputs, grad_output, autocast state and the float64 results -- the standalone reproducer
# (scripts/modcheck_replay.py).
#
# OPTIMIZER CHECK (ND_DIFF_OPTCHECK=1, in the lockstep window; ND_DIFF_OPTCHECK_MAX=<elements> (64M)): before
# optimizer.step the parameters, their gradients and the optimizer's state are copied; after it, the same update is
# recomputed in float64 by the same optimizer class run as a plain for-loop (foreach=False, fused=False) from
# those copies, and each parameter's update is compared: records `module` = `optim:<param>`, `result` = `update`
# in modcheck.jsonl (rel and, over the window, consistency) -- modcheck_compare.py reads them like a module's. A
# fused / foreach optimizer kernel that computes the update wrong shows here; a wrong hyperparameter does not
# (both sides use the run's): that is run_diff.py's. A module called more than once per step (micro-batches, reuse): its parameter
# gradients sum over the calls and are not compared (`multi_call`).
import copy
import json
import os
import re
import sys
import time

BUSY = [False]                      # True while the float64 recompute runs: the telemetry ignores those calls
_CAP = 1 << 20
_L = {"mods": {}, "rec": {}, "errs": {}, "file": None, "saved": set()}


def _say(msg):
    print("[diff-tap] " + msg, flush=True)


def window():
    s = int(os.environ.get("ND_DIFF_LOCKSTEP_FROM", "1"))
    return s, s + int(os.environ.get("ND_DIFF_LOCKSTEP_STEPS", "3"))


def in_window(t):
    s, e = window()
    return s <= t < e


# ---- lockstep ----------------------------------------------------------------------------------------------


def _local(x):
    """A DTensor's local shard (FSDP2 / TP), else the tensor itself."""
    return x.to_local() if hasattr(x, "to_local") else x


def _rank():
    return int(os.environ.get("RANK", "0") or 0)


def sync(torch, opt, t, params):
    """At the start of step t (after optimizer step t-1): save (reference) or load (the others) its state -- every
    rank its own file (state_<t>.r<rank>.pt; rank 0 keeps state_<t>.pt), local shards of DTensor parameters, the
    optimizer's per-parameter state tensors (moments, step counts) copied one by one. Not load_state_dict: it also
    replaces each group's hyperparameters and implementation flags with the saver's -- a for-loop reference made a
    foreach arm for-loop and its learning rate the reference's, hiding exactly the optimizer and schedule faults
    (2026-12-16) -- and it does not take local shards."""
    mode = os.environ.get("ND_DIFF_LOCKSTEP")
    if mode not in ("save", "load") or not in_window(t) or t == 0:
        return
    r = _rank()
    path = os.path.join(os.environ["ND_DIFF_LOCKSTEP_DIR"], "state_%d%s.pt" % (t, "" if r == 0 else ".r%d" % r))
    if mode == "save":
        st = {"params": [_local(p).detach().clone() for p in params],
              "state": [{k: (_local(v).detach().clone() if torch.is_tensor(v) else v)
                         for k, v in opt.state.get(p, {}).items()} for p in params],
              "rng_cpu": torch.get_rng_state(),
              "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(st, path + ".tmp")
        os.replace(path + ".tmp", path)          # atomic: a loader never reads half a file
        _say("lockstep: saved the state of step %d -> %s" % (t, path))
        return
    deadline = time.time() + float(os.environ.get("ND_DIFF_LOCKSTEP_WAIT", "3600"))
    while not os.path.exists(path):
        if time.time() > deadline:
            raise RuntimeError("lockstep: %s did not appear (is the reference arm running with "
                               "ND_DIFF_LOCKSTEP=save?)" % path)
        time.sleep(2)
    # to the CPU: the random-number states must stay CPU ByteTensors; copy_ moves the rest to each tensor's device
    st = torch.load(path, map_location="cpu", weights_only=False)
    with torch.no_grad():
        for p, q, sq in zip(params, st["params"], st["state"]):
            _local(p).copy_(q)
            mine = opt.state.setdefault(p, {})
            for k, v in sq.items():
                if torch.is_tensor(v):
                    cur = mine.get(k)
                    if torch.is_tensor(cur) and tuple(_local(cur).shape) == tuple(v.shape):
                        _local(cur).copy_(v)
                    else:
                        mine[k] = v.to(_local(p).device) if v.dim() > 0 else v.clone()
                else:
                    mine[k] = v
    torch.set_rng_state(st["rng_cpu"])
    if st["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["rng_cuda"])
    _say("lockstep: loaded the state of step %d <- %s" % (t, path))


# ---- module check ------------------------------------------------------------------------------------------


def install_modcheck(torch, mods):
    """mods: {id: (name, module)} from nd_train_tap's discovery."""
    rx = os.environ.get("ND_DIFF_MODCHECK")
    if not rx:
        return
    cap = int(os.environ.get("ND_DIFF_MODCHECK_MAX", "2"))
    pat = re.compile(rx)
    picked = [(n, m) for n, m in sorted(mods.values(), key=lambda nm: nm[0]) if pat.search(n)][:cap]
    for name, m in picked:
        _L["mods"][name] = m
        m.register_forward_hook(lambda mod, inp, out, _n=name: _fwd(torch, _n, mod, inp, out))
        m.register_full_backward_hook(lambda mod, gi, go, _n=name: _bwd(_n, gi, go))
        for pn, p in m.named_parameters():   # the gradient as backward wrote it -- before the script clips it
            if hasattr(p, "to_local"):
                continue    # a sharded parameter's gradient is reduced over ranks: not one call's -- out / grad_in only
            p.register_post_accumulate_grad_hook(lambda par, _n=name, _pn=pn: _pgrad(_n, _pn, par))
    _say("module check on %s (window steps %d-%d)" % ([n for n, _ in picked] or "nothing: no module matches %r" % rx,
                                                       window()[0], window()[1] - 1))


def _det(x):
    return x.detach().clone() if hasattr(x, "detach") else x


def _fwd(torch, name, mod, inp, out):
    if BUSY[0] or not in_window(_L.get("step", -1)):
        return
    r = _L["rec"].get(name)
    if r is not None:
        r["calls"] += 1
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _L["rec"][name] = {"calls": 1, "inputs": [_det(x) for x in inp],
                       "out": _det(out[0] if isinstance(out, (tuple, list)) else out),
                       "autocast": (torch.is_autocast_enabled(dev), torch.get_autocast_dtype(dev), dev),
                       "te_recipe": _te_recipe()}


def _te_recipe():
    """TransformerEngine's fp8 / fp4 autocast recipe in force at this call, or None."""
    if "transformer_engine.pytorch" not in sys.modules:
        return None
    try:
        try:
            from transformer_engine.pytorch.quantization import FP8GlobalStateManager as G
        except ImportError:
            from transformer_engine.pytorch.fp8 import FP8GlobalStateManager as G
        return G.get_fp8_recipe() if G.is_fp8_enabled() else None
    except Exception:                                         # noqa: BLE001
        return None


def _bwd(name, gi, go):
    r = _L["rec"].get(name)
    if BUSY[0] or r is None or "grad_out" in r:
        return
    r["grad_out"] = [_det(g) for g in go]
    r["grad_in"] = [_det(g) for g in gi]


def _pgrad(name, pn, par):
    r = _L["rec"].get(name)
    if BUSY[0] or r is None:
        return
    r.setdefault("pgrad", {})["grad." + pn] = par.grad.detach().clone()


_O = {"snap": None}


def opt_pre(torch, opt, t, names):
    """Before optimizer step t: copy what the update is computed from (ND_DIFF_OPTCHECK)."""
    _O["snap"] = None
    if os.environ.get("ND_DIFF_OPTCHECK") != "1" or not in_window(t):
        return
    cap = int(float(os.environ.get("ND_DIFF_OPTCHECK_MAX", str(64 << 20))))
    picked, total = [], 0
    for gi, grp in enumerate(opt.param_groups):
        for p in grp["params"]:
            if p.grad is None or total + p.numel() > cap:
                continue
            picked.append((gi, p))
            total += p.numel()
    st = {}
    for gi, p in picked:
        s0 = opt.state.get(p, {})
        st[id(p)] = {k: (_local(v).detach().clone() if torch.is_tensor(v) else v) for k, v in s0.items()}
    # local shards (FSDP2 / TP DTensors): an elementwise optimizer's update of a shard is the shard of the update
    _O["snap"] = {"t": t, "params": [(gi, p, _local(p).detach().clone(), _local(p.grad).detach().clone(), st[id(p)])
                                     for gi, p in picked], "names": names}


def opt_post(torch, opt, out_dir):
    """After the step: the float64 for-loop reference of the same update, per parameter."""
    snap, _O["snap"] = _O["snap"], None
    if not snap:
        return
    BUSY[0] = True
    try:
        recs = []
        for gi, p, p0, g0, s0 in snap["params"]:
            import inspect
            accepted = inspect.signature(type(opt).__init__).parameters
            # only what the constructor takes: a group also holds internal keys (AdamW: decoupled_weight_decay)
            hp = {k: v for k, v in opt.param_groups[gi].items() if k != "params" and k in accepted}
            for k in ("foreach", "fused", "capturable", "differentiable"):
                if k in hp:
                    hp[k] = False
            q = torch.nn.Parameter(p0.double())
            ref = type(opt)([q], **hp)
            if s0:
                ref.state[q] = {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else
                                    (v.clone() if torch.is_tensor(v) else v)) for k, v in s0.items()}
            q.grad = g0.double()
            ref.step()
            d_ref = (q.detach() - p0.double()).reshape(-1)
            d_act = (_local(p).detach().double() - p0.double()).reshape(-1)
            e = d_act - d_ref
            den = d_ref.norm().item()
            rel = e.norm().item() / den if den > 0 else (0.0 if e.norm().item() == 0 else float("inf"))
            name = "optim:" + snap["names"].get(id(p), "?")
            stride = max(1, -(-e.numel() // _CAP))
            _L["errs"].setdefault((name, "update"), []).append(e[::stride].float().cpu())
            recs.append({"step": snap["t"], "module": name, "result": "update", "rel": rel, "calls": 1,
                         "ref": "fp64-forloop"})
        _append(out_dir, recs)
    finally:
        BUSY[0] = False
    if snap["t"] == window()[1] - 1:
        _summary(out_dir, optim=True)


def set_step(t):
    _L["step"] = t
    _L["rec"] = {}


def check(torch, t, out_dir):
    """Before optimizer step t: recompute each recorded module call in float64 and compare."""
    if not in_window(t):
        return
    for name, r in _L["rec"].items():
        if "grad_out" not in r:
            continue
        m = _L["mods"][name]
        actual = {"out": r["out"]}
        for i, g in enumerate(r["grad_in"]):
            if g is not None:
                actual["grad_in%d" % i] = g
        if r["calls"] == 1:
            actual.update(r.get("pgrad", {}))
        try:
            ref, ref_dtype = _ref64(torch, m, r)
        except Exception as e:                                # noqa: BLE001
            _append(out_dir, [{"step": t, "module": name, "error": repr(e)[:300]}])
            _say("module check: the high-precision recompute of %s failed: %r" % (name, e))
            continue
        recs = []
        for k, v in actual.items():
            if k not in ref or v is None or ref[k] is None:
                continue
            e = (v.double() - ref[k]).reshape(-1)
            den = ref[k].norm().item()
            rel = e.norm().item() / den if den > 0 else float("inf")
            stride = max(1, -(-e.numel() // _CAP))
            _L["errs"].setdefault((name, k), []).append(e[::stride].float().cpu())
            recs.append({"step": t, "module": name, "result": k, "rel": rel, "calls": r["calls"], "ref": ref_dtype})
        _append(out_dir, recs)
        if name not in _L["saved"]:
            _L["saved"].add(name)
            try:
                _save_repro(torch, out_dir, name, m, r, ref, actual)
            except Exception as e:                            # noqa: BLE001
                safe = re.sub(r"[^\w.-]", "_", name)
                part = os.path.join(out_dir, "modcheck_%s.pt" % safe)
                if os.path.exists(part):
                    os.remove(part)                          # a half-written file is not a reproducer
                _append(out_dir, [{"step": t, "module": name, "error": "reproducer not saved: %r" % e}])
                _say("module check: could not save the reproducer of %s: %r" % (name, e))
    if t == window()[1] - 1:
        _summary(out_dir)


def _bare(m):
    """A deep copy of the module without hooks (ours are lambdas: they would fire again, and cannot be pickled)."""
    c = copy.deepcopy(m)
    for sub in c.modules():
        for d in ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks",
                  "_forward_hooks_with_kwargs", "_forward_pre_hooks_with_kwargs", "_forward_hooks_always_called"):
            if isinstance(getattr(sub, d, None), dict):
                getattr(sub, d).clear()
    return c


def _ref64(torch, m, r):
    """The call again in float64 (autocast and TE's fp8 / fp4 autocast off) -> (results, "fp64"); a module that
    refuses float64 (TransformerEngine's) in float32 -> (results, "fp32")."""
    last = None
    for dt, tag in ((torch.float64, "fp64"), (torch.float32, "fp32")):
        BUSY[0] = True
        try:
            mh = _bare(m).to(dt)
            ins = [x.detach().to(dt).requires_grad_(True) if torch.is_tensor(x) and x.is_floating_point() else x
                   for x in r["inputs"]]
            dev = r["autocast"][2]
            with torch.enable_grad(), torch.autocast(dev, enabled=False):
                out = mh(*ins)
                o = out[0] if isinstance(out, (tuple, list)) else out
                torch.autograd.backward(o, r["grad_out"][0].to(dt))
            ref = {"out": o.detach().double()}
            for i, x in enumerate(ins):
                if torch.is_tensor(x) and x.requires_grad and x.grad is not None:
                    ref["grad_in%d" % i] = x.grad.detach().double()
            for pn, p in mh.named_parameters():
                if p.grad is not None:
                    ref["grad." + pn] = p.grad.detach().double()
            return ref, tag
        except Exception as e:                                # noqa: BLE001
            last = e
        finally:
            BUSY[0] = False
    raise last


def _append(out_dir, recs):
    if _L["file"] is None:
        os.makedirs(out_dir, exist_ok=True)
        r = _rank()               # every rank its own file (rank 0: modcheck.jsonl), as the telemetry
        _L["file"] = open(os.path.join(out_dir, "modcheck.jsonl" if r == 0 else "modcheck.r%d.jsonl" % r), "a")
    for rc in recs:
        _L["file"].write(json.dumps(rc) + "\n")
    _L["file"].flush()


def _summary(out_dir, optim=False):
    """Per result, the window's error consistency; the module check's results, or (optim=True) the optimizer's."""
    recs = []
    for (name, k), es in _L["errs"].items():
        if name.startswith("optim:") != optim:
            continue
        cos = []
        for i in range(len(es)):
            for j in range(i + 1, len(es)):
                a, b = es[i], es[j]
                if a.numel() == b.numel():
                    na, nb = a.norm().item(), b.norm().item()
                    if na > 0 and nb > 0:
                        cos.append(float((a @ b).item() / (na * nb)))
        recs.append({"summary": True, "module": name, "result": k, "steps": len(es),
                     "consistency": sum(cos) / len(cos) if cos else None})
    _append(out_dir, recs)


def _picklable(m):
    """Local functions a module keeps cannot be pickled -- TransformerEngine's init_method closure, used only at
    construction, sits on the module and on its weight Parameters' Python attributes: set to None on this copy
    (in attributes of the modules, their tensors and the objects they hold, and inside dicts / lists) so the module
    can be saved as the reproducer."""
    import functools
    import types
    seen = set()

    def local(v):
        f = v.func if isinstance(v, functools.partial) else v
        return isinstance(f, types.FunctionType) and "<locals>" in getattr(f, "__qualname__", "")

    def scrub(v, depth):
        if local(v):
            return None
        if depth > 5 or id(v) in seen or isinstance(v, (str, bytes, int, float, bool, type, types.ModuleType)):
            return v
        seen.add(id(v))
        if isinstance(v, dict):
            for k in list(v):
                v[k] = scrub(v[k], depth + 1)
        elif isinstance(v, list):
            v[:] = [scrub(x, depth + 1) for x in v]
        else:
            d = getattr(v, "__dict__", None)              # modules, Parameters' Python attributes, helper objects
            if isinstance(d, dict):
                for k in list(d):
                    nv = scrub(d[k], depth + 1)
                    if nv is not d[k]:
                        try:
                            setattr(v, k, nv)
                        except Exception:                    # noqa: BLE001
                            d[k] = nv
        return v

    scrub(m, 0)
    return m


def _save_repro(torch, out_dir, name, m, r, ref, actual):
    safe = re.sub(r"[^\w.-]", "_", name)
    path = os.path.join(out_dir, "modcheck_%s%s.pt" % (safe, "" if _rank() == 0 else ".r%d" % _rank()))
    import inspect
    try:
        mfile = inspect.getsourcefile(type(m))
    except (TypeError, OSError):
        mfile = None
    torch.save({"module_name": name, "module": _picklable(_bare(m).cpu()),
                "module_class": "%s.%s" % (type(m).__module__, type(m).__qualname__), "module_file": mfile, "inputs": [x.cpu() if torch.is_tensor(x) else x
                                                                                   for x in r["inputs"]],
                "grad_out": r["grad_out"][0].cpu(), "autocast": (r["autocast"][0], r["autocast"][1]),
                "te_recipe": r.get("te_recipe"),
                "device": r["autocast"][2], "ref64": {k: v.cpu() for k, v in ref.items()},
                "actual": {k: v.cpu() for k, v in actual.items()}, "calls": r["calls"]}, path)
    _say("module check: reproducer %s" % path)
