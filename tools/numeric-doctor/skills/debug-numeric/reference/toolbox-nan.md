# numeric-doctor as a toolbox for a NaN or a wrong value: your own judgment, a tool when it is decisive

Experimental (A/B against the ladder; selected by the request, never by default). A NaN, an Inf, a loss or
gradient spike, or a wrong finite value. No fixed procedure: work as an experienced engineer would. Read the
request, the run script, the model code and its configuration; form hypotheses from what is unusual (a dtype or
scaling setting, a fast path, a library variable, a custom kernel, the parallel layout); test them directly --
short scripts you write, and switch A/Bs on the model -- in your first GPU job, together with a measurement of how
often the model fails (`<NAN_SIGNAL>` per trial); read public library source; validate once. The tools below answer
questions that are slow or impossible to answer by hand. Use one when its trigger is an observed fact in front of
you -- not by default, not "to be thorough". A tool that does not fit says so in under two minutes: take the answer
and move on.

## The contract (fixed: what must be true at the end)

1. **Reproducer**: the smallest standalone package that fails without the full model -- a replayed capsule, or a
   script you wrote -- with its failure rate (k/N) stock and with the fix, and one command to run it.
2. **Root cause**: which component / kernel / code computes wrong (or, a faithful op handed bad values: which model
   code or setting hands them), the mechanism, the trigger, and the evidence -- an intervention on the mechanism
   makes the reproducer clean at power and wrong again when undone; "it changed so it must be it" is not evidence.
   **Depth**: a generated kernel also names the generator code that emits the faulty sequence, or what is still open
   (`step78-toolbox.md` *The contract* item 2).
3. **Known issues -- once, as soon as a library / compiler / kernel component is implicated** (web available): one
   round of 2-3 calls on its tracker and source for the symptom. A hit is a hypothesis: confirm it on the
   reproducer. Ledger the calls and what they gave.
4. **Fixes, validated as an A/B with counts**: the reproducer stock vs fixed, AND the model stock vs fixed by
   `<NAN_SIGNAL>`; every kind that exists (real fix, targeted workaround, broad workaround), labelled, recommended
   first, each workaround's cost; never a symptom mask (`step78-toolbox.md` *The contract* item 4).
5. **Report + card**: `<ARTIFACT_DIR>/report.md`, `result.json` (`python3 scripts/result_card.py check
   <ARTIFACT_DIR>` = `RESULT_CARD_CHECK=OK`; spellings in `step9-report.md` *Result card* -- read only that table).

Evidence rules: as `step78-toolbox.md` *Evidence rules* -- a clean arm needs >= 3 expected hits at the failing rate
(`power.py`), a reference is computed where the bug cannot reach it, an intervention must keep the code path, every
arm beside a stock arm. A rare or non-deterministic NaN (k/N well below 1, or different steps per trial): never
trust one run either way. Stay within the compute budget. Ledger decisions in one line each: `python3
scripts/ledger.py <ARTIFACT_DIR>/ledger.md note <tag> "<what it means>"`, `<tag>` a word of your own (`repro`,
`rootcause`, `fix`, ...), never `step<N>` -- ledger.py times `step<N>` tags as the ladder's visits and warns when
none is open (a `--step <tag>` job ledgers its own result line) -- only decisions: no start / done lines, no
per-step verdicts. Edit a file only to make a test or a fix.

## Running things (always available)

As `toolbox.md` *Running things*: `scripts/nd profile <site> --art <ARTIFACT_DIR> IMAGE=<image@digest>`, a warm
session for many experiments (`scripts/nd session start`, `scripts/nd x [--fan ...]`), or `nd submit` / `nd wait`
jobs. A model wave of several arms (stock and switches, `<NAN_SIGNAL>` counted per trial): one `wave.sh` spec
(`step4-run.md` *A wave on its own*, and the spec format at its top), each line `<gpu>|<arm>|<env>|<command>`.

## Tools and their triggers -- finding the failure

| trigger (an observed fact) | tool | what it answers | cost |
|---|---|---|---|
| a line or setting of the run's own code may be the cause | **source scan** (`source_suspects.py <run script>`) | the lines that change numbers outside libraries, with their guards | seconds |
| a switch (variable, argument, backend, dtype) is the suspect | **a model wave** with that arm beside stock (`wave.sh` spec) | does the NaN follow the switch (counts per arm) -- a direct test, not a root cause | 5-15 min |
| the NaN cannot be placed by reading the code or a switch A/B: it comes from inside a library or compiled kernel, it is rare or non-deterministic, or many ops could produce it | **capture-to-reproducer job** (`scripts/jobs/capture_to_repro.sh`; a `capture.spec` beside the run script is the validated setup -- `step4-run.md` for the spec and the submit, `step5-read.md` to read the result, `step6-finish.md` items 1-4 for the package) | the first op that produced the NaN in the live model, replayed without the model: a verdict (`KERNEL_BUG*` = the op is wrong; `FP32_OVERFLOW?` = faithful op, bad inputs), the kernel (`kernel.*.txt`), and a packaged reproducer (contract item 1) | 10-60 min |
| a multi-rank job (torchrun, FSDP / TP / EP / PP), vLLM / SGLang, or torch.compile over most of the step | read before the capture: `step4-distributed.md`, `step4-compiled.md` | how the capture reaches that setup | -- |
| a magnitude spike or a wrong finite value, no NaN | `step4-explode.md` | the signal the capture arms on | -- |
| the capture gives no capsule, or its largest group does not reproduce, or cannot reach the run | **native fallback** (`step5n-native.md`; `step6-native.md` for its package) | a standalone script that fails without the capture | 15-30 min |
| a module or op is suspected of computing wrong in a run with no NaN signal to capture on | **module probe** (`diff_wave.sh` `PROBE=<regex>`, header of `scripts/jobs/diff_wave.sh`) | each captured module replayed against float64: `MODULE_PROBE_RESULT=WRONG module=..` | 1-3 min |

## Tools and their triggers -- root cause and fix, once you hold a reproducer

`step78-toolbox.md` from *Tools and their triggers* on (the table, then *Validating and packaging the fixes*): the
same tools on your reproducer, whichever tool made it.

## Finishing

* A kernel / library computes wrong and you validated with the capture's reproducer: step 9's report and card
  (`step9-report.md`), or -- with your own scripts -- write `report.md` yourself (root cause and evidence, fix and its
  A/B counts, how to run the reproducer; no other write-ups) and fill `result.json` from `result_card.py draft
  <ARTIFACT_DIR>`, then `check`. Field spellings: step9-report.md's *Result card* table only.
* A line / setting of the run's code is the cause: the same, with the model wave as the fix's A/B and the smallest
  script that shows the bad values as the reproducer.
