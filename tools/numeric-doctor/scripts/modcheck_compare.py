#!/usr/bin/env python3
"""Is a module computed wrong in A but not in REF? (debug-numeric convergence mode, `step4-lockstep.md`)

    python3 scripts/modcheck_compare.py --a A/modcheck.jsonl --ref REF/modcheck.jsonl [--ratio 3] [--floor 1e-3]

Input: the module check of a lockstep wave (scripts/diff_tap/nd_lockstep.py) -- per window step, module and
result (out, grad_in<i>, grad.<param>) the relative error against the same call in float64, and per result the
consistency of its error over the window (the mean pairwise cosine: ~0 for rounding, -> 1 for a kernel wrong
the same way every call). A result is WRONG in A when its median error exceeds --ratio x REF's and --floor:
the same call, from the same state, is further from float64 in A's configuration.

  MODCHECK module=<m> result=<r> rel=<A's median> ref_rel=<REF's> ratio=<..> consistency=<A's> ref_consistency=<..>
  MODCHECK_RESULT=WRONG module=<m> result=<r> rel=<..> ratio=<..> consistency=<..>   (the largest ratio)
  MODCHECK_RESULT=CLEAN results=<n>        no result of A is further from float64 than REF's
  MODCHECK_RESULT=NO_OVERLAP               the arms checked different modules

`consistency` > 0.5 on a WRONG result = a systematic (biased) error: what a slow convergence gap is made of.
No torch: runs on the login node.
"""
import argparse
import json
import sys


def load(path):
    rel, cons = {}, {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r:                       # a recompute or a reproducer that failed: said, not compared
                print("MODCHECK_ERROR arm=%s step=%s module=%s %s" % (path.split("/")[-2] if "/" in path else path,
                                                                    r.get("step"), r["module"], r["error"][:200]))
                continue
            key = (r["module"], r["result"])
            if r.get("summary"):
                cons[key] = r.get("consistency")
            else:
                rel.setdefault(key, []).append(r["rel"])
    return {k: sorted(v)[len(v) // 2] for k, v in rel.items()}, cons


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--a", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--ratio", type=float, default=3.0)
    p.add_argument("--floor", type=float, default=1e-3)
    a = p.parse_args(argv)
    ra, ca = load(a.a)
    rr, cr = load(a.ref)
    keys = sorted(set(ra) & set(rr))
    worst = None
    for k in keys:
        ratio = ra[k] / rr[k] if rr[k] > 0 else float("inf")
        ok = ra[k] > a.floor and ratio > a.ratio
        fmt = lambda c: "-" if c is None else "%.3f" % c  # noqa: E731
        print("MODCHECK module=%s result=%s rel=%.4g ref_rel=%.4g ratio=%.3g consistency=%s ref_consistency=%s%s"
              % (k[0], k[1], ra[k], rr[k], ratio, fmt(ca.get(k)), fmt(cr.get(k)), "  WRONG" if ok else ""))
        if ok and (worst is None or ratio > worst[1]):
            worst = (k, ratio)
    if not keys:
        print("MODCHECK_RESULT=NO_OVERLAP")
    elif worst:
        k, ratio = worst
        c = ca.get(k)
        print("MODCHECK_RESULT=WRONG module=%s result=%s rel=%.4g ratio=%.3g consistency=%s" % (
            k[0], k[1], ra[k], ratio, "-" if c is None else "%.3f" % c))
    else:
        print("MODCHECK_RESULT=CLEAN results=%d" % len(keys))
    return 0


if __name__ == "__main__":
    sys.exit(main())
