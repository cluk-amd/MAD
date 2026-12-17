# The convergence lane: steps 1-2 and the short finish, one file

Read instead of `step1-ask.md` when the request is a **convergence gap** -- no NaN, no spike, the run converges
worse than a reference -- and the run fits one node (each arm <= 8 GPUs). It replaces `step1-ask.md`, `env.md`,
`step1-priors.md` and `step1-converge.md` for that case. Read the full file instead, and only it, when you meet:
an `image:` reference (`step1-converge.md`), a multi-node run or a launcher that is not a container around one
command (`step1-ask.md`), `<PRIORS>` other than none (`step1-priors.md`), a runtime failure (`env-runtime.md`), or
any seeds-wave result other than the two below (`step2-converge.md`). Ask the user only `<RUN_SCRIPT>` and
`<REFERENCE>` (what it converges worse than) if the request lacks them; every other setting is its default.

## 1. Set up (three calls)

`<ARTIFACT_DIR>` = `<REPO_ROOT>/artifacts/<RUN_TAG>`; `LG="python3 <REPO_ROOT>/scripts/ledger.py <ARTIFACT_DIR>/ledger.md"`.
One call: `$LG start step1`, then one `$LG note step1 ...` per fact -- `SKILL_COMMIT`, `RUN_SCRIPT`,
`REFERENCE`, `PRIORS=none`, and the defaults in one line: `settings (default): seeds wave k=3, steps 7-8 yes,
default budgets`.

**Unwrap the run script** (it starts its own container; `nd` cannot run a container in a container) -- read it
and its README once:
* the **image** it runs (with its digest) -> `IMAGE=`; every `-e K=V` / `--env K=V` -> `EXTRA_ENV="K=V ..."`
  (not `USER`, `LOGNAME`, `HOME`, `HIP_VISIBLE_DEVICES`, `TORCHINDUCTOR_CACHE_DIR`: nd sets those); a cache or
  model dir it mounts -> `$ND_ART/<dir>`; docker flags nd sets (`--device`, `--group-add`, `--ipc=host`,
  `--network=host`, `--shm-size`, `--security-opt`) are dropped, any other -> `DOCKER_ARGS`;
* the **command** inside the container for the bad configuration (A) and, for a `config:` reference, what the
  good one changes: an environment value (-> `SETS='VAR=VALUE'`) or script arguments (-> `REF_ARGS='...'` with
  `REF_PLAIN=1`); paths as `$ND_REPO/...`, the seed as `--seed $ND_SEED` (`$ND_SEED1` if 0 is rejected);
* its **preparation** (a model download, a warm-up): one job before the wave.
* `<HORIZON>`: the run's own length (its default steps) unless the user's logs show an earlier gap.

```bash
<REPO_ROOT>/scripts/nd profile <site> --art <ARTIFACT_DIR> IMAGE=<image@digest> [EXTRA_ENV="..."] [DOCKER_ARGS="..."]
export ND_ENV=<ARTIFACT_DIR>/env.sh   # prefix every later nd call with it: exports do not persist between calls
python3 <REPO_ROOT>/scripts/source_suspects.py <RUN_SCRIPT> --json <ARTIFACT_DIR>/source_suspects.json
nd submit --name prep --gpus 1 -- exec.sh -- '<preparation, if any>; python3 -m gpu_check --torch'
```

Ledger the profile line, the unwrapped command, and the device line of `gpu_check` (`nd wait prep --max 240`).

**Source suspects.** `SOURCE_SUSPECT <file>:<line> kind=... cond=<guard> | <line>` lists the lines of the run's
own code that change numbers outside the libraries. Read each hit's function (a window, not the file): a line
that runs differently in A and in REF (its guard: a flag A sets, a default, the backend A uses) and changes a
value the model trains on is a **suspect** -- ledger it (file:line, what it does). Each suspect gets an arm that
turns it off: `ARGS_ARMS='<name>=<the flag that disables it>'`, or, with no flag, a patched copy of the script's
directory under `<ARTIFACT_DIR>/suspects/<name>/` with that line disabled and `CMD_ARMS='<name>=<A's command on
the copy>'`. At most 3. `$LG end step1`.

## 2. The seeds wave (one job)

```bash
$LG start step2
CMD='<A command>' SEEDS=3 ARMS='A REF' GPUS_PER_RUN=<GPUs one run uses: 8 for a torchrun of 8> \
  [SETS='VAR=VALUE'] [REF_ARGS='...' REF_PLAIN=1] [MIN_EFFECT='gnorm=<the reported gap / 2>' when it is under 10% gnorm / 1% loss] \
  [ARGS_ARMS='<name>=<args>'] [CMD_ARMS='<name>=<command>'] [CURVES=log LOGRE='loss=<regex (step, value)>'] \
  ND_ENV=<ARTIFACT_DIR>/env.sh nd submit --name converge --gpus 8 --exclusive --step step2 --wait 200 -- diff_wave.sh
ND_ENV=<ARTIFACT_DIR>/env.sh nd wait converge --max 240     # repeat until DONE
# last line: CONVERGE_WAVE_RESULT=<verdict> switch=<s|-> dir=<ARTIFACT_DIR>/diff/<job> [same_seed=...]
```

`CURVES=log` when the trainer prints its loss but never calls `clip_grad_norm_` or a scalar `backward()` the tap
sees (Megatron, a custom loop); `LOGRE` a regex with groups (step, value), one per metric line. Leave `PAIRED`
unset: a `NOISE_TOO_HIGH` is re-judged in the other pairing mode by the wave itself (`CONVERGE_REJUDGED`) -- no
hand re-judging, no second wave for it. Ledger the result line and `grep CONVERGE_ <dir>/curve.txt`. `$LG end step2`.

| result | next |
|---|---|
| `DIVERGE switch=<suspect>` (its `CONVERGE_ARM name=<suspect>` not `DIVERGE`, `vs_a=DIVERGE`) | the cause is that line: the short finish below |
| `DIVERGE switch=<a catalogue switch>` with a `config:` REF that is one environment value | the cause is that setting: the short finish with `--component model_config --verdict none --fix-kind config_change --change VAR=VALUE` -- unless the switch names a library kernel path (BLAS, attention, TF32, TE): then `step2-converge.md` *Locate* |
| anything else (`SAME`, `NOISE_TOO_HIGH`, `DIVERGE switch=NONE_SINGLE` / `-`, `CONVERGE_NONDETERMINISTIC`, `NO_OUTPUTS`) | read `step2-converge.md` and go on from its table |

## The short finish (one call, steps 3-9)

Say why the line is wrong (against the library's own behaviour, the formula it replaces, the docstring's
premise) -- from the function you read -- then:

```bash
python3 <REPO_ROOT>/scripts/converge_finish.py <ARTIFACT_DIR> --wave <wave dir> --arm flip_<name> \
  --source <file.py:function> [--config key=value] [--env VAR=VALUE] \
  --component <model_code|model_config|data> --verdict <MODEL_WRONG_VALUE|none> --mechanism '<one line>' \
  --defence '<none | the guard and why it missed>' --fix-kind <source_patch|config_change> \
  --change <file.py:function | key=value> [--alt <the flag / value that avoids it>] [--condition '<..>']
# CONVERGE_FINISH=DONE card=OK escalate=no report=<ARTIFACT_DIR>/report.md
```

`--config` / `--env`: A's setting under which the faulty code runs (`splitk_dither=on`), never the fix's value -- that
goes in `--change` / `--alt`. `--component` / `--verdict`: a line of the run's code computes wrong (a hook, a formula, a patched function, a
hand-written schedule or update) -> `model_code` + `MODEL_WRONG_VALUE`; the code is right and a value is wrong (an
lr, eps, batch size in a config or the launcher) -> `model_config` + `none`; which samples a rank reads (sampler,
shard arithmetic, duplication) -> `data` + `none`. `REFUSED`: the full path (`step2-converge.md`). `card=` not
OK: fix the named field in result.json, re-run `result_card.py check`. The run ends there: final message = the
report's verdict line, its path, and any defect you hit in the skill or scripts.
