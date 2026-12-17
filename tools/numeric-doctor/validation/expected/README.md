# Expected results of the examples

One result card per example under `examples/`: what a correct debug-numeric run finds -- the bug
(verdict, kernel, shape), the root cause and the fix -- in the `result.json` format of
`scripts/result_card.py`. Compare a new run against it:

    python3 scripts/compare_results.py validation/expected/<example>.json artifacts/<run>

`RESULT_COMPARE=SAME` is a pass. `REFINED` names the narrower side: the expected card narrower = the
run found the right thing but a less minimal answer (e.g. deepseek_mla_decode_wrong shipping
`vmcnt0@0x2848` where the card has the minimal `vmcnt(18)@0x2848`); the run narrower = a better answer than this card --
update the card. `DIFFERENT` is a failure to explain. Rates, hosts, call sites and the mechanism's
wording are printed as notes and never judged.

These are the answers: they live outside `examples/` on purpose. The skill never reads this
directory, and a `PRIORS=none` run must not be pointed at it (step1-ask.md Q7). Built 2026-11-20
from two validation rounds per example (each card's `evidence`), skill 15442b0.

`deepseek_mla_decode_wrong.json` (no NaN: wrong finite values) was added from two blind `PRIORS=none`
runs, skill d9801c0. Its `fix.alternatives` are accepted answers: a run that ships one of them compares
`REFINED` (`vmcnt0@0x2848` where the card has the minimal `vmcnt(18)@0x2848`). `location.source` stays
`mla.py:mla_decode_fwd`; `asm_mla_decode_fwd.py:compile` (the Python that emits the kernel, 2026-12-09)
is a `source_alternatives` entry and compares `REFINED`. An alternative may be
another kind of fix, so a run that ships one compares `REFINED` on `fix.status` / `fix.kind` too (2026-12-01:
a validated Triton real fix where the card recommends an Inductor override). Env values are compared as
numbers, `<atol>_<rtol>` pairs element by element (`0.1_0.1` == `1e-1_1e-1`).

`qwen3_moe_gradient_nan_nohint.json` was updated from blind run 11 (2026-11-27, skill 1922d3a, `PRIORS=none`): the run
went past the earlier card's mechanism to the chunk value hipBLASLt's origami computes (`WGMXCCCHUNK` = tiles/8, not a
multiple of the 8 XCDs), so `root_cause.location.source` names `origami.cpp` and `ContractionSolution.cpp`, and the fix is
the targeted `TENSILE_FIXED_WGMXCCCHUNK=0`. The earlier card's `TENSILE_FIXED_WGMXCC=1` (the remap off) and the other
stream-K knobs are accepted alternatives: older runs compare `REFINED`.
Updated again from blind run 14 (2026-11-27, skill b645210, `PRIORS=none`, partly blind: step 7 kept a generic narrowing
paragraph written from run 11): solution 13817's code object holds the classic wgmXCC remap, which reads the field the host
packs the chunk into (`internalArgs1[31:22]`, `ContractionSolution::kernelArgs`) as its XCC group size -- the chunked
transform that would read it as a chunk is not in that kernel. So `root_cause.location.source` names `calculateAutoWGM` and
`kernelArgs`, the real fix is a capability gate on the packing, and run 11's origami location is an accepted alternative
(`location.source_alternatives`, a list of accepted sets; a run matching one compares `REFINED`). A run that names Tensile's
kernel generator (`StreamK.py`) as the source compares DIFFERENT on `root_cause`.
`calculateInternalArgs` alone (the `kernelArgs` helper that packs `internalArgs1`) was added as an alternative after
blind run 15 (2026-12-05) located the packing there. The validation run of 2026-12-09 (`PRIORS=none`, HEAD `2d25cfa`) named the
generator and the naming function instead of the host packer: `Naming.py:getKeyNoInternalArgs` and
`WorkGroupMappingAlgos.py:wgmXCC`, the same kernel, mechanism and fix. That pair is the card's last `source_alternatives` entry
(one fault, several layers: see `step9-report.md`, field `root_cause.location.source`).

## Reading the fix level

`compare_results.py` judges three levels (bug, root cause, fix); the overall result is the worst one, and the fix level
compares only the run's **primary** change set with the card's `fix.status` / `fix.alternatives`. A run recommends one
valid fix among several and the choice varies between runs of the same example, so a `DIFFERENT` that is on the `fix`
level alone needs reading before it is called a regression: open the run's `fix/` and see whether it validated.

A card edit is always proposed to the user and never applied by a validation run.

`te_mxfp4_convergence.json` (2026-12-16) is the first **convergence** card: no NaN, a run that converges worse
than its bf16 counterpart. It carries a `convergence` block -- the seeds wave's verdict and switch
(`step2-converge.md`), *Locate*'s result and the module check's (`step4-lockstep.md`) -- of which `switch` is
judged with the bug (a run naming another switch compares DIFFERENT) and the rest are notes; `reproduced_by` is
`modcheck` (the module reproducer). It was written from a tool-level validation -- every step run by hand as the
step files say, not yet a skill session (its `evidence`); replace it from the first validation round. The upstream
report (ROCm/TransformerEngine#665) names the wgrad operand only; the card's mechanism includes the forward,
which the module check found wrong too (the recipe also sets the weights' row-wise shuffle the kernel ignores).

`qwen_ft_convergence_a.json` .. `qwen_ft_convergence_g.json` (2026-12-16) are the planted convergence cases of
`tests/converge` (Qwen2.5-0.5B-Instruct fine-tunes, one GPU or FSDP2 on 8) packaged as blind examples: the fault is
part of the training script's ordinary code path, chosen by a default the README compares with the last release's
setting. Their evidence is tool-level (the waves of `tests/converge`, each step run by hand, plus the example's own
smoke run) -- replace it from the first skill session. The faults live in the example's script, so
`root_cause.location.source` names the script's function and `component` is `model_code` / `model_config` / `data`;
where a library looks guilty (hipBLASLt, a collective, foreach AdamW) the switch that removes the fault is a
workaround (`fix.alternatives`, REFINED), and a run that stops at the library compares DIFFERENT on `root_cause`.
`bug.verdict` and `convergence.switch` are left open where no kernel is wrong or the seeds wave names no switch.
Blind staging: `tests/converge/blind_scrubs_additions.py` (entries for `scrubs.py`; or exclude `tests/converge/`).

`packed_lm_convergence.json` (2026-12-17) is a real-bug convergence card (ROCm/triton#953), written when the example
was built from the issue's repro and the example's own seeds -- not from a skill session: its `convergence` block
names only the expected wave verdict and metric; `switch`, `locate` and `modcheck` stay open until the first
validation run. The trigger is the script's own `kernel_options` plus the dynamic-shape recompile its
sequence-length warmup causes; the cause is the gfx950 Triton code generation, so `component` is `triton` and the
config line is a `source_alternatives` entry. Blind staging: `tests/converge/blind_scrubs_additions.py`.

`hyperspectral_landcover_convergence.json` (2026-12-17) is a held-out real-bug convergence card (pytorch/pytorch#199037,
the ROCm layer_norm chunked launch whose 32-bit pointer advance wraps past 67,108,863 rows), written when the example was
built (op probe, the example's run.sh over 3 seeds, the micro-batch and chunked-LayerNorm workarounds) -- not from a skill
session: `convergence.switch` and `locate` stay open. The trigger is the workload's own size (every pixel of 6 scenes of
4096^2 is a row); the reference is a newer image whose PyTorch has the fix, so a run that blames "the image" or another
library compares DIFFERENT on `root_cause`. Blind staging: `tests/converge/blind_scrubs_additions.py`.

`kg_link_prediction_convergence.json` (2026-12-17) is a held-out real-bug convergence card (pytorch/pytorch#199483, the
ROCm sparse COO coalesce kernel that leaves the columns past the first 256 unwritten), written when the example was
built (op probe over seven images, the example's run.sh over 3 seeds, the split-table and dense-gradient workarounds) --
not from a skill session: `convergence.switch` and `locate` stay open. The trigger is the workload's own 512-wide sparse
entity table coalesced by SparseAdam; the reference is the PyTorch 2.8 image (before the regression). Blind staging:
`tests/converge/blind_scrubs_additions.py`.
