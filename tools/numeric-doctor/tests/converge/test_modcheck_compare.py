"""modcheck_compare.py without a GPU: synthetic module-check records of A and REF.

    python3 tests/converge/test_modcheck_compare.py      (login node)

Last line: MODCHECK_UNIT=PASS|FAIL <n checks> <n failed>.
"""
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import modcheck_compare as mc  # noqa: E402

FAILS, N = [], [0]
TMP = tempfile.mkdtemp(prefix="modcheck-unit-")


def check(name, cond, detail=""):
    N[0] += 1
    print("%s  %s%s" % ("PASS" if cond else "FAIL", name, ("  -- " + str(detail)) if detail else ""))
    if not cond:
        FAILS.append(name)


def write(tag, rels, cons):
    p = os.path.join(TMP, tag + ".jsonl")
    with open(p, "w") as f:
        for (mod, res), vs in rels.items():
            for t, v in enumerate(vs, 1):
                f.write(json.dumps({"step": t, "module": mod, "result": res, "rel": v, "calls": 1}) + "\n")
        for (mod, res), c in cons.items():
            f.write(json.dumps({"summary": True, "module": mod, "result": res, "steps": 3, "consistency": c}) + "\n")
    return p


def last(*argv):
    buf = io.StringIO()
    with redirect_stdout(buf):
        mc.main(list(argv))
    return buf.getvalue().splitlines()[-1]


M = "model.layers.5.mlp.down_proj"
base = {(M, "out"): [4e-3, 4e-3, 4e-3], (M, "grad_in0"): [5e-3] * 3, (M, "grad.weight"): [6e-3] * 3}
ref = write("ref", base, {k: 0.01 for k in base})
bad = {**base, (M, "grad.weight"): [0.09, 0.1, 0.11]}
line = last("--a", write("a", bad, {k: (0.97 if k[1] == "grad.weight" else 0.0) for k in base}), "--ref", ref)
check("A's weight gradient 16x further from float64 -> WRONG grad.weight, consistency shown",
      line.startswith("MODCHECK_RESULT=WRONG module=%s result=grad.weight" % M) and "consistency=0.970" in line, line)
line = last("--a", write("same", base, {k: 0.0 for k in base}), "--ref", ref)
check("A as close to float64 as REF -> CLEAN", line == "MODCHECK_RESULT=CLEAN results=3", line)
tiny = {k: [v[0] * 1e-4] * 3 for k, v in base.items()}
line = last("--a", write("tinyA", {k: [x * 10 for x in v] for k, v in tiny.items()}, {}), "--ref",
            write("tinyR", tiny, {}))
check("10x but under the floor (fp32 rounding) -> CLEAN", line.startswith("MODCHECK_RESULT=CLEAN"), line)
line = last("--a", write("other", {("x", "out"): [1.0]}, {}), "--ref", ref)
check("different modules -> NO_OVERLAP", line == "MODCHECK_RESULT=NO_OVERLAP", line)

print("MODCHECK_UNIT=%s %d %d" % ("FAIL" if FAILS else "PASS", N[0], len(FAILS)))
sys.exit(1 if FAILS else 0)
