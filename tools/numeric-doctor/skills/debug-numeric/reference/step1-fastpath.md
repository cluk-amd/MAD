# Step 1F: the fast path -- one bounded hypothesis round before the capture

Experimental (A/B against the plain ladder; selected by the request, never by default). Runs after step 1 (the
answers, `<ENV>`, the ledger) and before step 2 / 4. One round of your own hypotheses, tested directly in ONE GPU
job: a hit becomes the reproducer through the ladder's native path and the ladder goes on from step 6; anything
else falls through to the capture, unchanged. Tag `step1f`: `$LG start step1f` ... `$LG end step1f`.

Why: when the cause can be read or tested directly (a config value, the run's own code, a library variable, a
compiler lowering, an uninitialised buffer, a kernel you can call alone), a short script finds it in minutes where
the capture-to-reproducer job takes 15-60; when it cannot (a closed-library kernel reached through the model, a
race that needs the model's load), the capture is the right tool and this round costs one job.

## The round (budget: 20 min wall, one GPU job plus at most one re-run)

1. **Read, no GPU.** The run script, the model code and its configuration, the README, and
   `python3 <REPO_ROOT>/scripts/source_suspects.py <RUN_SCRIPT>` (it misses config values: read those yourself).
   Look for what is unusual: a dtype or scaling setting, an `eps` / clamp / softcap, a fast path or backend
   variable, a custom or compiled kernel, a buffer allocated without initialisation, the parallel layout.
2. **At most 3 hypotheses**, ledgered before the job: `$LG note step1f "H<n>: <component> -- <what computes wrong,
   under which condition> -- test: <the direct test> -- fixed by: <the switch or change>"`. None worth testing (no
   suspect beyond "some kernel in the model"): ledger it, `$LG end step1f`, fall through.
3. **One job** (`nd submit ... -- exec.sh -- '<cmd>'`, `--step step1f`), everything at once, each on its own GPU:
   * per hypothesis, a **candidate** `<ARTIFACT_DIR>/native/repro_<k>.py` under the 5N contract
     (`step5n-native.md` *N3*, the bullet list only: same shapes / dtypes / flags as the model, `--iters`, `HIT ...
     fp64_ref=...` lines, last line `NATIVE_RESULT=<hits>/<iters>`, `--dry-run-hit` first), run with
     `native_run.sh` -- stock, and again with the hypothesis's fixing switch;
   * the **model** stock and with each hypothesis's switch, a few trials each (`wave.sh` spec, `<NAN_SIGNAL>`
     counted per trial; `step4-run.md` *A wave on its own*) -- this is also the model's rate (step 2).
4. **Decide** (ledger one line per hypothesis, then `$LG end step1f`):

| result | meaning | next |
|---|---|---|
| a candidate hits stock, is clean with its switch at power (`power.py`), AND the model fails stock and not with that switch | **HIT**: a native reproducer with a causal arm | N6 verdict on its `HIT` lines (`step5n-native.md` *N6*), then **step 6 native** (`step6-native.md`: package, extracted-copy check, 2 other nodes), then steps 7-9 as the ladder. Skip steps 2-5. |
| the model's switch closes it but no candidate hits | the component is right, the reproducer is not | fall through to the capture (step 2 / 4); the switch and the clean candidates go into step 7's `hypotheses.md` |
| a candidate hits but its switch does not close the model, or nothing hits | not the cause, or not alone | fall through to the capture; candidates ledgered as ruled out |
| the round over budget | -- | fall through; never extend it |

**Never a hit from reading alone**, and never from the model's A/B alone: the reproducer must fail without the model.
A hit whose suspect is a closed-library kernel (hipBLASLt / rocBLAS / an AITER or CK `.co`) is still a hit -- step 7
root-causes it from the native reproducer (`step7-recipe-sweep.md` *A native reproducer*), not from the model.

After a hit, the ladder holds as written: step 7's root-cause depth and defence, step 8's three kinds of fix with the
model A/B and `validate.sh`, step 9's report and card. The fast path changes only how the reproducer was found
(`bug.reproduced_by`: `native`).
