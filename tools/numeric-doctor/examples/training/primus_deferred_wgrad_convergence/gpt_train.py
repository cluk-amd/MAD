"""One rank of a Megatron-LM GPT pretraining run (started by torchrun from train.sh).

Runs the image's own Megatron-LM `pretrain_gpt.py` unchanged, as __main__; every argument goes to it. Three
conveniences, none of which touches the training itself:

* Megatron compiles its C++ dataset helper into its own source folder on first use. The image's folder is not
  writable for the host user the container runs as, so the helper is built once into a cache folder
  (MEGATRON_HELPERS_DIR, default $HOME/.cache/megatron-helpers) and loaded from there.
* Megatron's legacy fused kernels (masked softmax etc.) are CUDA-only (they call nvcc) and unused by the
  TransformerEngine model: they are not built, as Primus does on ROCm.
* A `--no-<flag>` argument removes an earlier `--<flag>` switch from the command line, so a variant of a run is
  the same command plus one argument. A `--no-<flag>` with no `--<flag>` before it goes to Megatron as is
  (Megatron has a few `--no-...` options of its own).
"""
import fcntl
import importlib.util
import os
import runpy
import subprocess
import sys
import sysconfig

MDIR = os.environ.get("MEGATRON_DIR", "/workspace/Primus/third_party/Megatron-LM")
if not os.path.isfile(os.path.join(MDIR, "pretrain_gpt.py")):
    sys.exit(f"gpt_train.py: no pretrain_gpt.py in MEGATRON_DIR ({MDIR!r})")
sys.path.insert(0, MDIR)


def cancel_flags(argv):
    """Drop every `--x` that a later `--no-x` cancels, and that `--no-x`."""
    out = []
    for a in argv:
        if a.startswith("--no-") and "=" not in a and ("--" + a[5:]) in out:
            out = [b for b in out if b != "--" + a[5:]]
            continue
        out.append(a)
    return out


def load_helpers():
    """Build megatron/core/datasets/helpers.cpp into a writable folder (once, under a lock) and register it as
    megatron.core.datasets.helpers_cpp."""
    src = os.path.join(MDIR, "megatron", "core", "datasets", "helpers.cpp")
    d = os.environ.get("MEGATRON_HELPERS_DIR") or os.path.join(os.path.expanduser("~"), ".cache", "megatron-helpers")
    os.makedirs(d, exist_ok=True)
    so = os.path.join(d, "helpers_cpp" + sysconfig.get_config_var("EXT_SUFFIX"))
    with open(os.path.join(d, ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            import pybind11
            cmd = ["g++", "-O3", "-Wall", "-shared", "-std=c++11", "-fPIC", "-I" + sysconfig.get_paths()["include"],
                   "-I" + pybind11.get_include(), src, "-o", so + ".tmp"]
            subprocess.run(cmd, check=True)
            os.replace(so + ".tmp", so)
    spec = importlib.util.spec_from_file_location("megatron.core.datasets.helpers_cpp", so)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["megatron.core.datasets.helpers_cpp"] = mod


load_helpers()
import megatron.core.datasets.utils as _du  # noqa: E402
import megatron.legacy.fused_kernels as _fk  # noqa: E402

_du.compile_helpers = lambda: None
_fk.load = lambda args: None

sys.argv = [os.path.join(MDIR, "pretrain_gpt.py")] + cancel_flags(sys.argv[1:])
runpy.run_path(sys.argv[0], run_name="__main__")
