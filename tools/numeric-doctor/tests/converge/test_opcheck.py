#!/usr/bin/env python3
"""nd_opcheck on CPU: a lower dispatch mode plays a wrong GEMM kernel (rows left unwritten / a bias), the op check
(pushed above it, as the tap is above any library) must flag it; a clean GEMM must pass.

    <python with torch> tests/converge/test_opcheck.py      (skips without torch)
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts", "diff_tap"))
try:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
except ImportError:
    print("OPCHECK_UNIT=SKIP (no torch)")
    sys.exit(0)

FAILS = []


def check(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
        print("FAIL", name, detail)


class Broken(TorchDispatchMode):
    """A 'kernel' that leaves rows >= keep unwritten (stale zeros) or adds a bias to every mm output."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func.overloadpacket.__name__ in ("mm", "addmm") and self.kind:
            res = (kwargs or {}).get("out", out)
            with torch.no_grad():
                if self.kind == "rows":
                    res[res.shape[0] // 2:] = 0
                else:
                    res.add_(0.05 * res.abs().mean())
        return out


def run(kind, dtype=torch.float32):
    d = tempfile.mkdtemp()
    os.environ.update({"ND_DIFF_OUT": d, "ND_DIFF_OPCHECK": r"aten\.(mm|addmm)", "ND_DIFF_LOCKSTEP_FROM": "0",
                       "ND_DIFF_LOCKSTEP_STEPS": "1", "ND_DIFF_OPCHECK_MAXEL": "4096"})
    import importlib
    import nd_lockstep
    import nd_opcheck
    importlib.reload(nd_opcheck)
    nd_lockstep._L["step"] = 0
    with Broken(kind):
        nd_opcheck.install(torch)                  # the check sits above the 'kernel'
        a, b = torch.randn(64, 32, dtype=dtype), torch.randn(32, 200, dtype=dtype)
        buf = torch.empty(64, 200, dtype=dtype)
        torch.mm(a, b, out=buf)
        torch.addmm(torch.randn(200, dtype=dtype), a, b)
    try:                                            # leave the dispatch stack as found
        while torch._C._len_torch_dispatch_stack():
            torch._C._pop_torch_dispatch_stack()
    except Exception:                               # noqa: BLE001
        pass
    nd_opcheck._C["file"] = None
    return [json.loads(x) for x in open(os.path.join(d, "opcheck.jsonl"))]


recs = run(None)
check("clean: two calls recorded", len(recs) == 2, recs)
check("clean: rel tiny", all(r["rel"] < 1e-5 and r["frac_off"] == 0 for r in recs), recs)
recs = run("rows")
check("rows unwritten: half the rows off", recs and recs[0]["rows_off"] == 32 and recs[0]["frac_off"] > 0.3, recs[:1])
check("rows unwritten: chunked reference (MAXEL) still counts rows", recs and recs[0]["rows"] == 64, recs[:1])
recs = run("bias")
check("bias: rel above the bf16 floor", recs and recs[0]["rel"] > 0.02, recs[:1])
print("OPCHECK_UNIT=%s %d" % ("FAIL" if FAILS else "PASS", len(FAILS)))
sys.exit(1 if FAILS else 0)
