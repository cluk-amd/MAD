"""The diff tap's training side (scripts/diff_tap/nd_train_tap.py) in a real torch: the switches take effect, the
telemetry is written from step 0, and telemetry_compare.py names a planted backward fault on a tiny model.

    nd run -- 'python3 $ND_REPO/tests/converge/test_train_tap.py'     (any image with torch; GPU if present)

Each case runs a child process (`--child <case>`) with the tap on PYTHONPATH, as diff_wave.sh runs an arm.
Last line: TRAIN_TAP_TEST=PASS|FAIL <n checks> <n failed>.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "..", "scripts")


def child(case):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if case == "switches":
        opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(4, device=dev))])
        with torch.autocast(dev, dtype=torch.bfloat16):
            ac = torch.is_autocast_enabled(dev) if dev == "cuda" else torch.is_autocast_enabled("cpu")
        print("FACTS " + json.dumps({"foreach": opt.defaults.get("foreach"), "fused": opt.defaults.get("fused"),
                                     "autocast": ac,
                                     "deterministic": torch.are_deterministic_algorithms_enabled()}))
        return
    torch.manual_seed(0)
    model = torch.nn.Sequential()
    model.add_module("embed", torch.nn.Linear(16, 32))
    model.add_module("layers", torch.nn.ModuleList())
    for _ in range(3):
        model.layers.append(torch.nn.ModuleDict({"fc": torch.nn.Linear(32, 32)}))
    model.add_module("head", torch.nn.Linear(32, 1))
    model = model.to(dev)
    if os.environ.get("ND_TEST_FAULT") == "bwd":           # a biased wgrad in layer 1
        model.layers[1]["fc"].weight.register_hook(lambda g: g + g.abs().mean())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    gen = torch.Generator().manual_seed(1)
    for _ in range(5):
        x = torch.randn(64, 16, generator=gen).to(dev)
        h = model.embed(x)
        for blk in model.layers:
            h = torch.relu(blk["fc"](h))
        loss = model.head(h).pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad()
    print("CHILD_DONE")


def spawn(case, out, **env):
    e = dict(os.environ, PYTHONPATH=os.path.join(SCRIPTS, "diff_tap") + ":" + SCRIPTS, ND_DIFF_OUT=out, **env)
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", case], env=e, capture_output=True,
                       text=True, timeout=600)
    return r.stdout + r.stderr


def main():
    fails, n = [], [0]

    def check(name, cond, detail=""):
        n[0] += 1
        print("%s  %s%s" % ("PASS" if cond else "FAIL", name, ("  -- " + str(detail)[-800:]) if detail else ""))
        if not cond:
            fails.append(name)

    tmp = tempfile.mkdtemp(prefix="train-tap-")
    out = spawn("switches", os.path.join(tmp, "sw"), ND_DIFF_OPTIM="forloop", ND_DIFF_AUTOCAST="0",
                ND_DIFF_DETERMINISTIC="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    facts = json.loads(([ln[6:] for ln in out.splitlines() if ln.startswith("FACTS ")] or ["{}"])[0])
    check("optimizer switch: foreach and fused off", facts.get("foreach") is False and facts.get("fused") is False,
          out)
    check("autocast switch: autocast regions disabled", facts.get("autocast") is False, out)
    check("deterministic switch on", facts.get("deterministic") is True, out)
    out = spawn("switches", os.path.join(tmp, "sw0"))
    facts = json.loads(([ln[6:] for ln in out.splitlines() if ln.startswith("FACTS ")] or ["{}"])[0])
    check("no switch: autocast stays on", facts.get("autocast") is True, out)

    runs = {}
    for tag, env in (("A", {"ND_TEST_FAULT": "bwd"}), ("A2", {"ND_TEST_FAULT": "bwd"}), ("REF", {}), ("C", {})):
        d = os.path.join(tmp, tag)
        o = spawn("train", d, ND_DIFF_TELEMETRY="1", **env)
        runs[tag] = os.path.join(d, "telemetry.jsonl")
        check("%s: trains with telemetry on" % tag, "CHILD_DONE" in o and os.path.isfile(runs[tag]), o)
    recs = [json.loads(ln) for ln in open(runs["REF"])]
    kinds = [(r["step"], r["kind"]) for r in recs]
    check("telemetry: act, grad, param for each of 5 steps, step 0's activations included",
          kinds == [(t, k) for t in range(5) for k in ("act", "grad", "param")], kinds[:6])
    check("telemetry: named parameters and modules", "layers.1.fc.weight" in recs[1]["v"] and
          "layers.1.fc" in recs[0]["v"] and len(recs[1]["v"]["layers.1.fc.weight"]) == 6, list(recs[0]["v"])[:6])

    def compare(*args):
        r = subprocess.run([sys.executable, os.path.join(SCRIPTS, "telemetry_compare.py")] + list(args),
                           capture_output=True, text=True)
        return ([ln for ln in r.stdout.splitlines() if ln.startswith("TELEMETRY_RESULT=")] or [r.stdout + r.stderr])[-1]
    line = compare("--a", runs["REF"], "--a2", runs["C"], "--ref", runs["C"])
    check("two clean runs -> NONE_ABOVE", line.startswith("TELEMETRY_RESULT=NONE_ABOVE"), line)
    line = compare("--a", runs["A"], "--a2", runs["A2"], "--ref", runs["REF"])
    check("planted wgrad bias in layer 1 -> FIRST step 0 bwd, layer 1",
          line.startswith("TELEMETRY_RESULT=FIRST step=0 phase=bwd") and " layers=1 " in line, line)

    print("TRAIN_TAP_TEST=%s %d %d" % ("FAIL" if fails else "PASS", n[0], len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        sys.exit(main())
