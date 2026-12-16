# Step 1, a convergence gap: no NaN, no spike -- the run converges worse than a reference

Read when the user describes a training run that **converges differently**, not one that breaks: the loss settles
above a reference ("higher than on H100", "than with the old image / last month's build"), the grad norm creeps up
over hundreds of steps, eval accuracy ends a few points low, "the model does not converge on MI355X". No step
shows a NaN or crosses a threshold, so step 1's `<NAN_SIGNAL>` does not exist yet: this file and
`step2-converge.md` make it. **Not** for a NaN or a spike (`step4-explode.md`), nor for tuning a model that
converges the same everywhere ("make it converge faster", "which learning rate?"): say that is out of scope -- the
skill finds where two configurations compute differently, not better hyperparameters.

## The one extra question: the reference

Question 1 (`<RUN_SCRIPT>`) as always, then this one -- the only convergence question, asked in the same message
when the request does not already answer it:

```markdown
What does it converge worse than? A good run's log or TensorBoard dir, a known-good image or config --
or none (I build a conservative reference configuration of the same run).
```

`<REFERENCE>` = the answer: `log:<paths>` (one or more good runs' logs; the bad runs' logs too, if the user has
them), `image:<image>` / `config:<file or flags>` (a good setup to run), or `none` (the seeds wave's REF arm:
every switch on its safe side, plus an fp32 extra -- `step2-converge.md`). Ledger it.

## What differs: `run_diff.py` (login node, no GPU, seconds)

Every difference between the good and the bad run is a candidate cause, and the cheapest one to find. The manifest also says which training switches apply (`step2-converge.md`: TransformerEngine installed, flash-attention, world size). Compare
whatever exists, merged per side:

```bash
python3 <REPO_ROOT>/scripts/run_diff.py --good <good log / config / manifest ...> --bad <bad ...> \
  --json <ARTIFACT_DIR>/run_diff.json
# RUN_DIFF_ITEM kind=<versions|env|world|torch|config> key=<k> good=<v|-> bad=<v|-> suspect=<yes|no>
# RUN_DIFF differs=<n> suspects=<n> versions=<n> env=<n> world=<n> torch=<n> config=<n>
```

**A good image** (`<REFERENCE>` = `image:`): collect a manifest in each image -- installed packages, ROCm and its
libraries, torch's TF32 / deterministic flags, the numeric stack's environment, the GPU. One small job per image:

```bash
nd profile <site> --art <ARTIFACT_DIR>/good IMAGE=<good image>      # <ARTIFACT_DIR>/good/env.sh
for e in <ARTIFACT_DIR>/env.sh <ARTIFACT_DIR>/good/env.sh; do
  ND_ENV=$e nd submit --name collect --gpus 1 -- exec.sh -- \
    'python3 $ND_REPO/scripts/run_diff.py --collect --out $ND_ART/manifest.json'
done      # then run_diff.py --good <ARTIFACT_DIR>/good/manifest.json --bad <ARTIFACT_DIR>/manifest.json
```

Run the collect with the run script's environment (its `EXTRA_ENV`, the flags it exports), or the env rows say
only what the image sets. Ledger the summary line and each `suspect=yes` row (<= 10; the rest stay in the json).
Read the suspects: a changed `NVTE_*` / `NCCL_PROTO` / TF32 / optimizer `eps` / grad-accumulation / parallel
layout row is often the answer, and each is one arm of the seeds wave (`ARMS` / `SETS`). A config-only difference
(LR schedule, batch size, accumulation) is a **config bug**, not a numeric one: confirm it with one arm and report
it -- no capture.

## Where the gap opens: the horizon

The seeds wave runs every arm k times, so its length decides the cost. From the user's logs (one good, one bad):

```bash
python3 <REPO_ROOT>/scripts/curve_compare.py --a <bad log> --ref <good log>
# CONVERGE_RESULT=NEED_SEEDS metric=loss first_gap=<step> end_gap=<rel> ...
```

`first_gap` = the step from which the gap stays >= 1% (10% for the grad norm): horizon `<HORIZON>` = about 2 x
`first_gap`, at least 200 steps (the windows need data), never more than the logged run. `first_gap=-` on every
metric: the logs show no gap past the noise floor -- tell the user, and run the wave over their run's full
length only if they still want it. A log the built-in patterns (torchtitan, Megatron / Primus, HF Trainer) do not
read: `--re loss='<regex with groups (step, value)>'`. No logs at all: `<HORIZON>` = the shortest run the user says
shows the gap. Ledger `<HORIZON>` and how derived.

## The GPU check

The seeds wave is the first GPU job, and nothing on this path runs the capture preflight: run `gpu_check.py --torch`
once beside it (`step1-ask.md` *Verify `<ENV>` once*), so the report has the device line.

## Defaults and cost

Seeds k = 3 per arm (decision 2026-12-16; 3 + 3 runs see a 3% drift ~85% of the time and never call a 1.5% one
SAME, `curve_compare.py`). The run script must take a seed: the wave sets `ND_SEED=<i>` and `CMD` passes it
(`--seed $ND_SEED`, or the trainer's config key). The estimate for question 6: (arms x k) runs of `<HORIZON>`
steps, as many side by side as the node holds (`GPUS_PER_RUN` each); state it before the wave -- above 8
node-hours, ask (question 6).

Then step 2 is the seeds wave: `step2-converge.md`.
