# Steps 7-8 as a toolbox: root-cause and fix the step-6 reproducer with your own judgment

Experimental (A/B against `step7-rootcause.md` + `step8-fix.md`; selected by the request, never by default). Read
instead of every `step7-*` and `step8-*` file; a part of one only where a tool below points to it. You hold step 6's
reproducer (`repro-<G>/` + tarball, or `repro-native/`), its verdict, `<NAN_KIND>` / `<NAN_ORIGIN>`
(`step7-rootcause.md` *Entry* item 3 -- classify from `<LEDGER>`, don't re-measure) and `<LEDGER>`.

No fixed procedure: work as an experienced engineer would. Form hypotheses from what the reproducer and the ledger
show (the op, its shape and dtype, the kernel the 5b ladder named in `kernel.*.txt`, the rate, contention, what made
it clean), test them directly -- short scripts you write against the capsule (`capsule_operands.load`), batched into
one job --, read public library source at the image's versions, validate once. Use a tool below when its trigger is
an observed fact in front of you, not by default. A tool that does not fit says so in under two minutes: take the
answer and move on.

## The contract (fixed: what must be true at the end)

1. **Reproducer**: done (step 6). Every experiment runs it, or a variant of it, beside a stock arm.
2. **Root cause**: which component / kernel / code computes wrong, the mechanism, the trigger (why at this rate and
   load), and the evidence -- an intervention on the mechanism makes the reproducer clean at power, and wrong again
   when undone; a reading alone is a hypothesis. **Depth**: a generated kernel (Tensile / hipBLASLt solution,
   Inductor / Triton kernel, a `.co`) also names the generator code that emits the faulty sequence
   (`file:Class.function`, read in its public source at the image's tag) when a tool or the search below reaches it
   within the budget; else name the kernel, its conditions, and what is still open. **Defence**: the code's guard
   for this condition (or none) and why it did not apply (`step7-rootcause.md` *Why was it not prevented?*, items
   1-3 only, when you write this part).
3. **Known issues -- once, as soon as a library / compiler / kernel component is implicated** (web available): one
   round of 2-3 calls on its tracker and source for the symptom (`<library> <arch> <op or kernel> wrong <condition>`).
   A hit is a hypothesis: confirm it on the reproducer. Ledger the calls and what they gave.
4. **Fixes, validated as an A/B with counts**: the reproducer stock vs fixed, AND the model stock vs fixed (by
   `<NAN_SIGNAL>`). Look for all three kinds and ship every one that exists, recommended first: the **real fix** (the
   change to the faulty code; for open source always written, labelled `not validated here` at worst), a **targeted
   workaround** (only the affected calls), a **broad workaround** (the component off). Label by whether the faulty
   code still runs: a setting that routes around it is a workaround, even the library's own. Never a symptom mask
   (`nan_to_num`, clamping the output, skipping the step). The cost of each workaround (step time vs stock).
5. **Report + card**: step 9 as the ladder does it (`step9-report.md`).

Evidence rules: "clean" needs >= 3 expected hits at the reproducer's rate (`power.py <rate> --clean 0/<runs>`);
fewer is `UNDERPOWERED`, never an exclusion. A reference is computed where the bug cannot reach it (CPU fp64, or the
suspect component off at process start), once, at the size it needs. An intervention must keep the code path:
log which implementation each arm ran (`HIPBLASLT_LOG_MASK=32`, `LoadKernel` lines, a probe print) -- a change that
moved the call proves nothing. Run on the node 5b reproduced on (`nd submit --prefer-node <host>`), always with a
stock arm: a clean stock arm means "not this node". Stay within `<RC_BUDGET>` + `<FIX_BUDGET>` (defaults as in
`step7-rootcause.md` *Entry* item 2). Ledger decisions in one line each: `$LG note 'step7[<G>]' "<what it means>"`
(root cause) and `$LG note 'step8[<G>]' ...` (fix); `$LG start` / `end` once per step around the work, so the time
table holds -- no `iter-<k>.md`, no `hypotheses.md`, no per-iteration verdicts. Write `rootcause/ROOT_CAUSE.md` (where,
mechanism, trigger, evidence, defence) and the fix package once each, at the end of its step.

## Tools and their triggers

| trigger (an observed fact) | tool | what it answers | cost |
|---|---|---|---|
| a GEMM in a closed library (hipBLASLt / rocBLAS) is the op | **pin a solution on the replay** (`replay_nan_op.py <capsule> --solution-index <i>` / `--no-hipblaslt`; `step7-case-gemm.md` *Deterministic GEMM*, or its *Solution sweep* for a module capsule) | whether the solution is the fault, which siblings are clean (a pin = a targeted workaround) | 1-20 min |
| the reproducer is non-deterministic (`0 < n < N`, contention-gated) and the kernel is a code object | **mutation / patch sweep** (`step7-recipe-sweep.md`: *Tiers*, growth mutators incl. `back_jump`) | the one site whose wait / barrier makes the kernel CLEAN -- the exact instruction, and a patched object (the real fix for a generated kernel) | 15-40 min |
| wrong only beside other GPU work, or results differ with the same inputs | **contended replay** (`replay_nan_op.py <capsule> --iters <N> --contend-auto`, or `--contend-with '<the model>'`; `contention-replay.md`) | a race (`bad=k/N` contended, clean alone) vs a value fault | 1 min |
| a compiled / Triton / Inductor kernel is wrong | **the compiled case** (`step7-case-compiled.md`: the kernel's source from the capsule, a fixing variant, `kernel_diff.py` on a module capsule) | the `tl.*` op or instruction class at fault, and the setting or override that fixes it | 5-20 min |
| you need to know *how* the output is wrong (where, which rows, what value) | **failure signature** / **twins** (`failure_signature.py`; `twins.check(...)` on the capsule's operands) | NaN / Inf / saturation / stale / garbage, which rows or tiles: maps the fault | seconds |
| a guard may exist in source but not in the binary this GPU loads | **binary check** (`gpu_objects.py <.so / .co> --kernel <re> --grep '<guard>'`, no `--arch`) | the guard per arch; `ARCH_DIFF` = per-arch compiled code | 1 min |
| the bug may be a regression, or arch-specific | **differential replay** (the same package's `run.sh` with `IMAGE=<another image>`, or `ND_ENV=` another site's profile) | which version / arch is clean: localises the bug to what differs | 1 job per axis |
| an env variable is a fix candidate | **env A/B on the reproducer** (`env_workaround_validate.sh <capsule> "VAR=V ..." [iters]` via `exec.sh`; never `--restore-env`) | stock vs each arm, each in its own process, env printed | 1-5 min |
| a model / numerics verdict (`FP32_OVERFLOW?`, `NATIVE_MATH`): the op computes faithfully | **the model's code and config** (`step7-case-model.md`, *Step 8* there for the fix) | why the model hands the op those values | -- |
| a COLLECTIVE reproducer, or the model is multi-rank | `step7-case-collective.md`, `step8-multirank.md` (model A/B with `model_ab.sh`) | the rank / communicator at fault; the multi-rank A/B | -- |

## Validating and packaging the fixes (one pass)

* **One model A/B for every candidate**: stock plus one arm per candidate that passed the reproducer, in ONE wave
  (`wave.sh` spec; every fix trial prints what it loaded: `echo "[fix] <id> $VAR"` first, the Inductor `[fix]`
  line, aiter `LoadKernel ... overlay`). Both counts in the report (7/10 vs 0/10 concludes; 1/10 vs 0/10: raise N).
* **The package**: `fix/` with one subdir per fix and `fix/README.md` opening with the table (id, kind, change,
  reaches, reproducer, model, cost, status), recommended first; `validate.sh` generated, never hand-copied:
  `make_fix_validate.py --fix <ARTIFACT_DIR>/fix --repro <ARTIFACT_DIR>/repro-<G> --cmd '<the arms>' --expect-hits <N>
  --arms <R1,T1,...>`, packed with `make_repro_readme.py --repro <ARTIFACT_DIR>/fix --repack --ledger <LEDGER> --step
  'step8[<G>]'`, then run as shipped in the same submit as the model A/B (`package_run.sh`; `step8-fix.md` *4.
  Decide*, the `verifyfix` command, for its arguments only). Ledger `VALIDATE_RESULT=` and one `FIX=<id> <kind>
  <status>` line per fix. Work files go to `fix_work/`, never `fix/`.
* A patched code object (an overlay from the patch sweep or a hipBLASLt / aiter `.co`): `step8-binary.md`; a
  torch.compile model or an Inductor override: `step8-compiled.md`.

Then step 9 (`step9-report.md`), unchanged.
