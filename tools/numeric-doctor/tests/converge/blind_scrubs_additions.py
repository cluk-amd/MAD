"""Blind-scrub entries for the convergence validation examples examples/training/qwen_ft_convergence_<x> (and
next_item_recommender_convergence), to merge into
the blind-scrubs `scrubs.py` (nan-doctor repo, .claude/skills/internal/blind-scrubs/): the same dict format as its
SCRUBS / LEAKS. Paths are relative to the staged copy of tools/numeric-doctor.

The examples' training scripts are copies of tests/converge/train_qwen.py / train_qwen_fsdp.py, whose docstrings and
code name every case, and tests/converge/tiny_faults.py holds one of them as a test fault: every example stubs those
three files in the copy (`tree_regex` below). Simpler and safer: stage the copy with `--exclude tests/converge/`
(nd-blind-debug's rsync), which makes the three stubs no-ops (`GONE`). The doc / comment passages below are the
validation sentences that state one example's answer; generic method text (step7-case-convergence's rows) stays.
"""

# the training-script sources of the examples, in tests/converge: stubbed in every example's copy
_STUBS = [
    ('tests/converge/train_qwen.py',
     r'\A"""Test only \(tests/converge F / P1\).*\Z',
     '"""Test only: the single-GPU training run of the convergence tests (not shipped in this copy)."""\n'),
    ('tests/converge/train_qwen_fsdp.py',
     r'\A"""Test only \(tests/converge W2\).*\Z',
     '"""Test only: the FSDP2 training run of the convergence tests (not shipped in this copy)."""\n'),
    ('tests/converge/tiny_faults.py',
     r'\A"""Test only: module classes with a planted fault.*\Z',
     '"""Test only: test faults for test_train_tap.py (not shipped in this copy)."""\n'),
    # this file itself (until its entries are merged into scrubs.py and it is removed)
    ('tests/converge/blind_scrubs_additions.py',
     r'\A"""Blind-scrub entries for the convergence validation examples.*\Z',
     '"""(not shipped in this copy)"""\n'),
]
_STUB_LEAKS = ['ND_PLANT=foreach_adam', 'ND_PLANT=wgrad_bias', 'ND_PLANT=mm_bias', 'ND_PLANT=rs_bias',
               '--norm-impl fast', '--lr-sched fast', '--grad-sync fast', '--data-shard bug',
               'install_foreach_adam_fault(scale']

SCRUBS = {
    # P4: the warmup factor never capped
    'qwen_ft_convergence_a': {'tree_regex': list(_STUBS)},
    # P1: a fixed-sign gradient term on layers 10, 12, 14's Linear weights, under hipBLASLt only
    'qwen_ft_convergence_b': {
        'tree_regex': list(_STUBS),
        'tree': [('skills/debug-numeric/reference/step2-converge.md',
                  '`NONE_ABOVE`; a gradient bias planted in layers {10,12,14}, {3,20}, {7} and a weak one in {12} '
                  '(invisible to the\nseeds wave) each `FIRST step=0 phase=bwd` with exactly the planted layers.',
                  '`NONE_ABOVE`; planted gradient biases in a few layers (one invisible to the\nseeds wave) each '
                  '`FIRST step=0 phase=bwd` with exactly the planted layers.'),
                 ('scripts/telemetry_compare.py',
                  '# FLOOR / P / PERSIST chosen on that clean pair and a planted wgrad bias (layers 10, 12, 14) of the '
                  'same run: every',
                  '# FLOOR / P / PERSIST chosen on that clean pair and a planted wgrad bias of the same run: every'),
                 ('scripts/telemetry_compare.py',
                  '# and planted FIRST step 0 bwd 10,12,14; PERSIST = 2',
                  '# and planted FIRST step 0 bwd (its layers); PERSIST = 2')]},
    # P5: RMSNorm (1 + w)
    'qwen_ft_convergence_c': {
        'tree_regex': list(_STUBS),
        'tree': [('skills/debug-numeric/reference/step7-case-convergence.md',
                  'a wrong convention (RMSNorm `(1 + w)` vs `w`, a rotary layout, a softmax scale)',
                  'a wrong convention (a norm, a rotary layout, a softmax scale)')]},
    # mm_bias: one GEMM shape (down_proj's weight gradient) biased under hipBLASLt
    'qwen_ft_convergence_d': {
        'tree_regex': list(_STUBS) + [
            ('skills/debug-numeric/reference/step4-lockstep.md',
             r'A GEMM bias planted on one shape \(down_proj.s weight gradient, 0\.1 x its rms, fixed signs, hipBLASLt '
             r'only -- below\nthe capture.s per-call floor\): the seeds wave `NOISE_TOO_HIGH` at 600 steps; '
             r'free-running \*Locate\* `CLASS\ndown_proj\.weight phase=bwd`; lockstep `CLASS \.\.\. step=1 phase=bwd` '
             r'and `MODCHECK_RESULT=WRONG\nmodel\.layers\.0\.mlp\.down_proj result=grad\.weight rel=0\.0999 ratio=60 '
             r'consistency=0\.999`; the replay `WRONG` rel 0\.100\nwith hipBLASLt, `CLEAN` with rocBLAS\. ',
             'A GEMM bias planted on one shape (below the capture\'s per-call floor): the seeds wave `NOISE_TOO_HIGH`; '
             'free-running\n*Locate* `CLASS ... phase=bwd`; lockstep `CLASS` and `MODCHECK_RESULT=WRONG` on that '
             'GEMM\'s module; the replay\n`WRONG` with the planted library, `CLEAN` with the other. ')],
        'tree': [('scripts/telemetry_compare.py',
                  '(an optimizer fault leaves the gradients at ~1 x; the down_proj GEMM bias in lockstep: 1.96 x)',
                  '(an optimizer fault leaves the gradients at ~1 x; a planted GEMM bias in lockstep: 1.96 x)'),
                 ('scripts/telemetry_compare.py',
                  '# a median over >= 4 tensors is steadier than one tensor: a quarter of the floor (2026-12-16 '
                  'lockstep, a\n            # GEMM bias on down_proj\'s weight gradient: the group 6-7 x the rest, '
                  'its median at 0.99 x the floor)',
                  '# a median over >= 4 tensors is steadier than one tensor: a quarter of the floor (2026-12-16 '
                  'lockstep, a\n            # planted GEMM bias: the group 6-7 x the rest, its median at 0.99 x the '
                  'floor)')]},
    # P3: the multi-tensor AdamW update x1.3
    'qwen_ft_convergence_e': {
        'tree_regex': list(_STUBS),
        'tree': [('skills/debug-numeric/reference/step7-case-convergence.md',
                  '(2026-12-16: a 1.3x optimizer\nupdate read as',
                  '(2026-12-16: an optimizer\nfault read as'),
                 ('scripts/telemetry_compare.py',
                  'hid a 1.3x optimizer update (P3: median 1.1e-3 at step 40)',
                  'hid a planted optimizer fault (median 1.1e-3 at step 40)'),
                 ('tests/converge/test_train_tap.py',
                  '"optimizer check: the 1.3x foreach update -> WRONG optim:<param> update"',
                  '"optimizer check: a wrong update -> WRONG optim:<param> update"')]},
    # D3: the tied embedding's gradient x world size on every rank
    'qwen_ft_convergence_f': {
        'tree_regex': list(_STUBS),
        'tree': [('skills/debug-numeric/reference/step2-converge.md',
                  '; the same\nwrong gradient on every replica -> `FIRST ... embed_tokens.weight@shard` on all 8 ranks;',
                  '; the same\nwrong gradient on every replica -> `FIRST` on that tensor on all 8 ranks;')]},
    # real bug ROCm/hipBLASLt#2299: stores to D past 2 GiB dropped (the scores GEMM of the catalogue softmax). Nothing in
    # the tree names it; only this file (stubbed) and the expected card (not staged)
    'next_item_recommender_convergence': {'tree_regex': list(_STUBS)},
    # D1: every rank reads the same data shard
    'qwen_ft_convergence_g': {
        'tree_regex': list(_STUBS),
        'tree': [('skills/debug-numeric/reference/step2-converge.md',
                  'Validated 2026-12-16 (FSDP2, 8 ranks):\nduplicated shards -> `shared=0..7`;',
                  'Validated 2026-12-16 (FSDP2, 8 ranks):\na planted data fault -> `TELEMETRY_DATA`;')]},
    # examples/training/packed_lm_convergence (a real bug, not tests/converge): no passage of the tool tree states
    # its answer (2026-12-17 grep: the generic flex_attention lines of op_nan_capture.py / step4-distributed.md
    # stay); the card (validation/expected/) is outside the staged copy. Keep `tree` empty until a doc names it.
    'packed_lm_convergence': {'tree': []},
    # examples/training/hyperspectral_landcover_convergence (a real bug): no passage of the tool tree states its answer
    # (2026-12-17 grep of the leak strings below: no hit outside validation/); the card is outside the staged copy.
    'hyperspectral_landcover_convergence': {'tree': []},
    # examples/training/kg_link_prediction_convergence (a real bug): likewise no passage of the tool tree states its
    # answer (2026-12-17 grep of the leak strings below: no hit outside validation/).
    'kg_link_prediction_convergence': {'tree': []},
    # examples/training/{streaming_doc_lm,regime_surrogate_moe,code_decoder}_convergence (real bugs, held-out batch 2):
    # no passage of the tool tree states their answers (2026-12-17 grep of the leak strings below outside validation/,
    # artifacts/, tests/: only generic hits -- replay_nan_op.py's flash-attn vs SDPA mask-alignment docstring,
    # math_refs.py / twins.py's forward reference of aiter's fused add + RMSNorm, a hex address in kernel_patch.py);
    # the cards are outside the staged copy.
    'streaming_doc_lm_convergence': {'tree': []},
    'regime_surrogate_moe_convergence': {'tree': []},
    'code_decoder_convergence': {'tree': []},
    # examples/training/{next_block_choice,code_bag_mil}_convergence (real bugs, held-out batch 3): no passage of the
    # tool tree states their answers (2026-12-18 grep of the leak strings below outside validation/, artifacts/,
    # tests/: no hit); the cards are outside the staged copy.
    'next_block_choice_convergence': {'tree': []},
    'code_bag_mil_convergence': {'tree': []},
}

LEAKS = {
    'qwen_ft_convergence_a': list(_STUB_LEAKS) + ['warmup factor uncapped', 'never capped at 1'],
    'qwen_ft_convergence_b': list(_STUB_LEAKS) + ['planted in layers {10,12,14}', 'wgrad bias (layers 10, 12, 14)',
                                                  'FIRST step 0 bwd 10,12,14'],
    'qwen_ft_convergence_c': list(_STUB_LEAKS) + ['RMSNorm `(1 + w)`', 'RMSNorm (1+w)'],
    'qwen_ft_convergence_d': list(_STUB_LEAKS) + ["down_proj's weight gradient, 0.1 x its rms",
                                                  'the down_proj GEMM bias', "GEMM bias on down_proj's"],
    'qwen_ft_convergence_e': list(_STUB_LEAKS) + ['1.3x optimizer', '1.3x foreach'],
    'qwen_ft_convergence_f': list(_STUB_LEAKS) + ['embed_tokens.weight@shard` on all 8 ranks',
                                                  "embedding / output weight's gradient x"],
    'qwen_ft_convergence_g': list(_STUB_LEAKS) + ['duplicated shards -> `shared=0..7`', "every rank reads rank 0's"],
    'packed_lm_convergence': ['triton#953', 'triton/issues/953', 'AMDGCN_SCALARIZE_PACKED_FOPS', '206825', '232016',
                              '233970', 'triton#12496', 'torchtitan#3896', 'op_sel:[0,1]', 'v_pk_mul_f32',
                              'packed_lm_convergence.json'],
    'hyperspectral_landcover_convergence': ['pytorch#199037', 'issues/199037', 'pytorch#199438', 'pull/199438', '34a9e99',
                                            'launch_vectorized_layer_norm_kernel', 'vectorized_layer_norm_kernel',
                                            'chunk offset overflow', '67,108,863', '67108863', 'N * blocks.x',
                                            'hyperspectral_landcover_convergence.json'],
    'kg_link_prediction_convergence': ['pytorch#199483', 'issues/199483', 'pytorch#199484', 'pull/199484', 'c5000d8',
                                       '158281', 'coalesceValuesKernel', 'SparseCUDAApplyUtils', 'feature tile offset',
                                       'blockIdx.z * nsegments', 'kg_link_prediction_convergence.json'],
    'streaming_doc_lm_convergence': ['pytorch#203417', 'issues/203417', 'pytorch#202673', 'issues/202673', '201930',
                                     'aotriton#268', 'aotriton/pull/268', 'principal_diagonal_choice', 'calculate_swa',
                                     'mha_all_aot', 'aligns top-left', 'anchored at the top-left',
                                     'streaming_doc_lm_convergence.json'],
    'regime_surrogate_moe_convergence': ['triton#13059', 'issues/13059', 'triton#13062', 'pull/13062', '75b01d7',
                                         'getTotalLoopTripCount', 'RangeAnalysis.cpp', 'kDefaultMaxTripCount',
                                         'trip-count product', 'regime_surrogate_moe_convergence.json'],
    'code_decoder_convergence': ['aiter#8138', 'aiter/issues/8138', '_RMSNorm2dFwdWithAdd', 'residual_in gradient',
                                 'residual-input gradient', 'drops the residual', 'code_decoder_convergence.json'],
    'next_block_choice_convergence': ['triton#12348', 'issues/12348', 'OptimizeThreadLocality', 'ThreadLocality',
                                      "loop's update op", 'reduction combiner', 'next_block_choice_convergence.json'],
    'code_bag_mil_convergence': ['triton#12945', 'issues/12945', 'triton#12948', 'pull/12948', '116ce1a',
                                 'atomicIntraWaveReduce', 'AtomicRMWOpsEmitter', 'intra-wave reduction',
                                 'umax / umin', 'code_bag_mil_convergence.json'],
    'next_item_recommender_convergence': ['hipBLASLt#2299', 'issues/2299', 'BufferOOB', 'allocPostLoopSrd',
                                          'solution 440767', 'drops stores', 'past 2 GiB',
                                          'num_records = 0x80000000'],
}
