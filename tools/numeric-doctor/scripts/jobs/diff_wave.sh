#!/bin/bash
#SBATCH --job-name=nd-diff-wave
#SBATCH --nodes=1
#SBATCH --time=01:00:00
# debug-numeric differential mode (`step2-diff.md`): the same model command under the user's configuration (A),
# A again (A2: the noise floor), the conservative reference (REF) and A with one switch flipped per switch
# (flip_<s>: the bisection), side by side on one node -- then scripts/output_diff.py compares what each run
# returned (scripts/diff_tap records it, no model edit).
#
#   CMD='<the model, once, as nd run takes it: e.g. python3 $ND_REPO/examples/.../serve.py --seed 0>' \
#   [FRAMEWORK=auto|vllm|sglang|torch] [ONLY=a,b] [DROP=a,b] [EXTRA=fp32] [SETS='VAR=VALUE ...'] \
#   [GPUS_PER_RUN=1] [ARMS='A A2 REF ...'] [DTYPE=bfloat16] [TAP=gen,step|fwd] [FUNC=[module:]name] \
#   [SEEDS=3 [PAIRED=1] [CURVES=tap|log] [LOGRE='loss=<regex>']] [REF_ARGS='--precision bf16' [REF_PLAIN=1]] \
#   [ARGS_ARMS='<name>=<args>;...'] [CMD_ARMS='<name>=<command>;...'] [ENV_ARMS='<name>=<VAR=V ...>;...'] \
#     ND_ENV=<ARTIFACT_DIR>/env.sh scripts/nd submit --name diff --gpus 8 --exclusive -- diff_wave.sh
#
# The inputs must be the same in every run (fixed seed, fixed data order): output_diff says INPUTS_DIFFER
# otherwise. Arms run GPUS_PER_RUN GPUs each, as many at once as the node holds; the rest queue.
# Writes <ART>/diff/<job>/: <arm>/outputs.jsonl, <arm>.log, diff.json, diff.txt. Last line:
#   DIFF_WAVE_RESULT=<AGREE|DIVERGE|NONDETERMINISTIC|INPUTS_DIFFER|NO_OUTPUTS> switch=<s|-> dir=<dir>
#
# Convergence (SEEDS=<k>, step2-converge.md): every arm runs k times, `<arm>.s<i>` with ND_SEED=<i> in its environment
# (CMD passes it to the model's seed: `--seed $ND_SEED`, or $ND_SEED1 = ND_SEED + 1 for a trainer that rejects 0 --
# Megatron; expanded in the runtime like $ND_REPO); no A2 (the seeds are
# the noise). scripts/curve_compare.py then compares A's runs with REF's (Welch; PAIRED=1: seed i of A vs seed i of
# REF), each flip_<s> against REF, from the tap's outputs.jsonl -- or from each run's log (CURVES=log; LOGRE = one
# NAME=REGEX per line, groups (step, value); unset: the built-in torchtitan / Megatron / HF patterns). Last line
#   CONVERGE_WAVE_RESULT=<DIVERGE|SAME|NOISE_TOO_HIGH|NONFINITE|NEED_SEEDS|NO_OVERLAP|NO_OUTPUTS> switch=<s|-> dir=<dir>
#     [same_seed=A:<identical|differs@t>,REF:<..>]
# Same-seed repeat (DETCHECK=1, the default with SEEDS): A and REF run seed 0 once more (`<arm>.d0`); two runs of
# one seed are bit-identical in a deterministic configuration -- A's differing while REF's do not is
# `CONVERGE_NONDETERMINISTIC`: a race / contention / atomics suspect (step2-converge.md). DETCHECK=0: off.
# REF from another wave (REF_FROM=<that wave's dir>, an image reference): REF's runs are read from there -- a wave
# in the good image with ARMS=REF REF_PLAIN=1 (it ends CONVERGE_WAVE_RESULT=RECORDED), then this one in A's image.
#
# Telemetry (TELEMETRY=<every N optimizer steps>, step2-converge.md *Locate*): every arm records per-tensor telemetry
# (scripts/diff_tap/nd_train_tap.py); run it with ARMS='A A2 REF' and ONE seed (the same batches in every arm), a
# short horizon. scripts/telemetry_compare.py names the first tensor and phase that leave REF: a
# `TELEMETRY_RESULT=FIRST|GLOBAL|NONE_ABOVE ...` line before the last line.
#
# Several ranks per arm (GPUS_PER_RUN=8, CMD = torchrun ...): every rank writes its own telemetry; the comparison runs per
# rank (TELEMETRY_RESULT[rank k]), plus each arm's data sharing / replica agreement (telemetry_compare.py --replicas);
# COLLCHECK=1 checks every collective in the window from the ranks' records (collcheck_compare.py: COLLCHECK_RESULT).
#
# Lockstep (LOCKSTEP=1 [LOCKSTEP_FROM=1 LOCKSTEP_STEPS=3] [MODCHECK=<regex> MODCHECK_MAX=2] [OPTCHECK=1], with TELEMETRY and
# ARMS='A A2 REF', step4-lockstep.md): REF saves the state each window step starts from, A and A2 load it --
# telemetry judged on the window only; MODCHECK: the matching modules' calls recomputed in float64
# (scripts/diff_tap/nd_lockstep.py), A vs REF by scripts/modcheck_compare.py (`MODCHECK_RESULT=` line), each
# arm's <arm>/modcheck_<module>.pt the reproducer (scripts/modcheck_replay.py). The state files are removed at the
# end (LOCKSTEP_KEEP=1 keeps them).
#
# Localisation (MODULES=<request / step indices>): only A and REF run (ARMS to change), each with per-module
# recording for those requests (ND_DIFF_MODULES) and LOCATE_ENV added to both (e.g. ND_VLLM_COMPILE=0
# ND_VLLM_CUDAGRAPH_MODE=NONE: module forwards must run in Python); last line
#   DIFF_LOCATE_RESULT=<FOUND module=<m>|NO_JUMP|NONE_ABOVE|NO_OVERLAP> dir=<dir>
set -u
# shellcheck disable=SC1091
source "${ND_REPO_HOST:?run through nd submit, or export ND_REPO_HOST}/scripts/env/lib.sh"
nd_job_init
: "${CMD:?CMD=<the model command, once>}"
GPR=${GPUS_PER_RUN:-1}
OUT=${OUT:-${ND_ART_HOST:-$PWD}/diff/${SLURM_JOB_ID:-$$}}
mkdir -p "$OUT" && chmod 777 "$OUT"
[ "${LOCKSTEP:-0}" = 1 ] && { mkdir -p "$OUT/lockstep" && chmod 777 "$OUT/lockstep"; }
PY=$(command -v python3 || command -v python) || nd_die "no python3 on this host (output_diff.py needs one, no torch)"
FW=${FRAMEWORK:-auto}
if [ "$FW" = auto ]; then
  FW=$("$PY" "$ND_REPO_HOST/scripts/configs.py" detect --root "$ND_REPO_HOST" $CMD | sed -n 's/^FRAMEWORK=//p')
fi
case $FW in vllm|sglang|torch) ;; *) nd_die "framework '$FW': set FRAMEWORK=vllm|sglang|torch" ;; esac
setargs=(); for s in ${SETS:-}; do setargs+=(--set "$s"); done
mapfile -t ARMLINES < <("$PY" "$ND_REPO_HOST/scripts/configs.py" arms --framework "$FW" --only "${ONLY:-}" \
                          --drop "${DROP:-}" --extra "${EXTRA:-}" "${setargs[@]+"${setargs[@]}"}")
if [ -n "${MODULES:-}" ]; then ARMS=${ARMS:-"A REF"}; fi
if [ -n "${ARMS:-}" ]; then
  keep=(); for l in "${ARMLINES[@]}"; do for a in $ARMS; do [ "${l%%|*}" = "$a" ] && keep+=("$l"); done; done
  ARMLINES=("${keep[@]}")
fi
# script-argument bisection arms (ARGS_ARMS='<name>=<args>;<name2>=<args2>'): flip_<name> = A's command + <args>,
# judged like a switch's arm (curve_compare names the one that closes the gap) -- options of the trainer itself
# (a --use-* / --no-* flag of the trainer), which no environment switch reaches
declare -A ARGARM=() CMDARM=()
if [ -n "${ARGS_ARMS:-}" ]; then
  IFS=';' read -r -a _aa <<< "$ARGS_ARMS"
  for x in "${_aa[@]}"; do
    [ -n "$x" ] || continue
    ARGARM[flip_${x%%=*}]=${x#*=}; ARMLINES+=("flip_${x%%=*}|")
  done
fi
# source-suspect arms (CMD_ARMS='<name>=<command>;...'): flip_<name> runs <command> instead of A's -- a patched copy
# of the trainer with one suspect line disabled (step1-converge.md *Read the run's own code*), judged the same way
if [ -n "${CMD_ARMS:-}" ]; then
  IFS=';' read -r -a _ca <<< "$CMD_ARMS"
  for x in "${_ca[@]}"; do
    [ -n "$x" ] || continue
    CMDARM[flip_${x%%=*}]=${x#*=}; ARMLINES+=("flip_${x%%=*}|")
  done
fi
# environment arms (ENV_ARMS='<name>=<VAR=VALUE ...>;...'): flip_<name> = A with those variables set -- step 8's fix
# candidates (a library variable, a workaround) side by side in ONE wave instead of one wave each (2026-12-17: four
# sequential fix waves, 37 min)
if [ -n "${ENV_ARMS:-}" ]; then
  IFS=';' read -r -a _ea <<< "$ENV_ARMS"
  for x in "${_ea[@]}"; do
    [ -n "$x" ] || continue
    ARMLINES+=("flip_${x%%=*}|${x#*=}")
  done
fi
# a reference that is a script argument (step1-converge.md `config:`, e.g. --precision bf16): REF_ARGS is appended to
# REF's command; REF_PLAIN=1 drops the catalogue's switches from REF (REF = A + REF_ARGS, nothing else)
if [ "${REF_PLAIN:-0}" = 1 ]; then
  for i in "${!ARMLINES[@]}"; do [ "${ARMLINES[$i]%%|*}" = REF ] && ARMLINES[$i]="REF|"; done
fi
# a switch an arm sets must not be pinned in CMD: a command-line `VAR=value cmd` wins over the arm's environment,
# and every arm would run the user's value (2026-12-16: NVTE_USE_CAST_TRANSPOSE_TRITON=1 in CMD -> REF and the flip
# arm ran the Triton path too, a meaningless NOISE_TOO_HIGH). Put the user's setting in the profile (EXTRA_ENV).
for l in "${ARMLINES[@]}"; do
  for w in ${l#*|}; do
    v=${w%%=*}
    if [[ " $CMD" =~ [[:space:]\;\&\|]$v= ]]; then
      echo "DIFF_WAVE_RESULT=CMD_PINS_SWITCH switch=- dir=$OUT  ($v is set in CMD, so no arm can change it: move it to"\
        "the profile -- nd profile ... EXTRA_ENV=\"$v=...\" -- or the run script's environment)"
      exit 0
    fi
  done
done
if [ "${SEEDS:-0}" -ge 2 ] 2>/dev/null; then
  case $CMD in *ND_SEED*) ;; *) echo "WARNING: CMD does not use \$ND_SEED: the seed runs differ only by nondeterminism (no data-order noise)";; esac
  seeded=()
  for l in "${ARMLINES[@]}"; do
    [ "${l%%|*}" = A2 ] && continue
    for i in $(seq 0 $((SEEDS - 1))); do seeded+=("${l%%|*}.s$i|${l#*|} ND_SEED=$i ND_SEED1=$((i + 1))"); done
    case ${l%%|*} in A|REF) [ "${DETCHECK:-1}" = 1 ] && seeded+=("${l%%|*}.d0|${l#*|} ND_SEED=0 ND_SEED1=1") ;; esac
  done
  ARMLINES=("${seeded[@]}")
fi
# lockstep: REF writes the states the others load -- it runs first (several-GPU arms run one after the other)
if [ "${LOCKSTEP:-0}" = 1 ]; then
  ref=(); rest=()
  for l in "${ARMLINES[@]}"; do case ${l%%|*} in REF|REF.s*|REF.d*) ref+=("$l") ;; *) rest+=("$l") ;; esac; done
  ARMLINES=("${ref[@]}" "${rest[@]}")
fi
NG=$(nd_ngpus); SLOTS=$((NG / GPR)); [ "$SLOTS" -ge 1 ] || nd_die "GPUS_PER_RUN=$GPR > $NG GPUs on this node"
echo "diff wave: framework=$FW arms=${#ARMLINES[@]} gpus_per_run=$GPR slots=$SLOTS out=$OUT${MODULES:+ modules=$MODULES}"
for l in "${ARMLINES[@]}"; do echo "  arm ${l%%|*}: ${l#*|}"; done
TAP_PP=$(rt_path "$ND_REPO_HOST/scripts/diff_tap"):$(rt_path "$ND_REPO_HOST/scripts")

run_arm() { # run_arm <line> <gpu list>
  local line=$1 gl=$2 arm=${1%%|*} envw=${1#*|} ao w; ao=$OUT/$arm; mkdir -p "$ao" && chmod 777 "$ao"
  local envs=(--env "ND_DIFF_OUT=$(rt_path "$ao")" --env "PYTHONPATH=$TAP_PP" --env PYTHONUNBUFFERED=1)
  [ -n "${TAP:-}" ] && envs+=(--env "ND_DIFF_TAP=$TAP")
  [ -n "${FUNC:-}" ] && envs+=(--env "ND_DIFF_FUNC=$FUNC")
  [ -n "${TELEMETRY:-}" ] && envs+=(--env "ND_DIFF_TELEMETRY=$TELEMETRY")
  [ "${COLLCHECK:-0}" = 1 ] && envs+=(--env ND_DIFF_COLLCHECK=1 --env "ND_DIFF_LOCKSTEP_FROM=${LOCKSTEP_FROM:-1}" \
                                     --env "ND_DIFF_LOCKSTEP_STEPS=${LOCKSTEP_STEPS:-3}")
  if [ "${LOCKSTEP:-0}" = 1 ]; then   # REF writes each window step's starting state, the other arms load it
    envs+=(--env "ND_DIFF_LOCKSTEP=$([ "$arm" = REF ] && echo save || echo load)"
           --env "ND_DIFF_LOCKSTEP_DIR=$(rt_path "$OUT/lockstep")"
           --env "ND_DIFF_LOCKSTEP_FROM=${LOCKSTEP_FROM:-1}" --env "ND_DIFF_LOCKSTEP_STEPS=${LOCKSTEP_STEPS:-3}")
    [ -n "${MODCHECK:-}" ] && envs+=(--env "ND_DIFF_MODCHECK=$MODCHECK" --env "ND_DIFF_MODCHECK_MAX=${MODCHECK_MAX:-2}")
    [ "${OPTCHECK:-0}" = 1 ] && envs+=(--env ND_DIFF_OPTCHECK=1)
  fi
  if [ -n "${MODULES:-}" ]; then
    envs+=(--env "ND_DIFF_MODULES=$MODULES")
    for w in ${LOCATE_ENV:-}; do envs+=(--env "$w"); done
  fi
  # shellcheck disable=SC2086
  for w in $envw; do envs+=(--env "$(eval "printf '%s' $w")"); done
  local cmd=$CMD
  # REF.d0 (the same-seed repeat) is REF too (2026-12-17: it ran A's command, and REF "differed" from itself)
  case $arm in REF|REF.s*|REF.d*) [ -n "${REF_ARGS:-}" ] && cmd="$CMD $REF_ARGS" ;; esac
  local base=${arm%.s*}
  [ -n "${ARGARM[$base]:-}" ] && cmd="$CMD ${ARGARM[$base]}"
  [ -n "${CMDARM[$base]:-}" ] && cmd="${CMDARM[$base]}"
  "$ND" run --gpus "$gl" --name "nd-diff-${SLURM_JOB_ID:-$$}-$arm" "${envs[@]}" -- \
    "echo DIFF_ARM $arm env=[$envw]${REF_ARGS:+ ref_args=[$REF_ARGS]}; $cmd" > "$OUT/$arm.log" 2>&1
  local rc=$? n; n=$(grep -cv '"kind": "meta"' "$ao/outputs.jsonl" 2>/dev/null; true)
  echo "DIFF_ARM_DONE $arm rc=$rc records=${n:-0} tap_errors=$(grep -c 'tap failed\|patching .* failed' "$OUT/$arm.log"; true)"
}

# batches of SLOTS arms, slot s = GPUs s*GPR .. s*GPR+GPR-1 (a fixed loop: the site's sbatch filter rejects
# open-ended waits)
n=${#ARMLINES[@]}
for b in $(seq 0 "$SLOTS" $((n - 1))); do
  for s in $(seq 0 $((SLOTS - 1))); do
    k=$((b + s)); [ "$k" -lt "$n" ] || break
    run_arm "${ARMLINES[$k]}" "$(seq -s, $((s * GPR)) $((s * GPR + GPR - 1)))" &
  done
  wait
done

if [ -n "${MODULES:-}" ]; then
  a=${ARMS%% *}; r=${ARMS##* }
  "$PY" "$ND_REPO_HOST/scripts/output_diff.py" --modules "$OUT/$a/modules.jsonl" --modules-ref "$OUT/$r/modules.jsonl" \
    ${DTYPE:+--dtype "$DTYPE"} ${MODULE_THR:+--module-thr "$MODULE_THR"} | tee "$OUT/locate.txt"
  v=$(sed -n 's/^ND_DIFF_LOCATE verdict=\([A-Z_]*\).*/\1/p' "$OUT/locate.txt")
  m=$(sed -n 's/^ND_DIFF_LOCATE .* module=\([^ ]*\).*/\1/p' "$OUT/locate.txt")
  echo "DIFF_LOCATE_RESULT=${v:-ERROR}${m:+ module=$m} dir=$OUT"
  exit 0
fi

if [ "${SEEDS:-0}" -ge 2 ] 2>/dev/null; then
  cf() { # cf <arm dir prefix> <run>: one run's curve file
    if [ "${CURVES:-tap}" = log ]; then echo "$1/$2.log"; else echo "$1/$2/outputs.jsonl"; fi
  }
  runs() { # runs <arm>: its per-seed curve files, seed order (REF from REF_FROM when set)
    local i f d=$OUT; [ "$1" = REF ] && [ -n "${REF_FROM:-}" ] && d=$REF_FROM
    for i in $(seq 0 $((SEEDS - 1))); do f=$(cf "$d" "$1.s$i"); [ -s "$f" ] && printf '%s\n' "$f"; done
  }
  mapfile -t RA < <(runs A); mapfile -t RR < <(runs REF)
  if [ "${#RA[@]}" -eq 0 ] && [ "${#RR[@]}" -gt 0 ] && [ -z "${REF_FROM:-}" ]; then
    echo "CONVERGE_WAVE_RESULT=RECORDED arms=REF runs=${#RR[@]} dir=$OUT  (no A arm: run A's wave with REF_FROM=$OUT)"; exit 0
  fi
  if [ "${#RA[@]}" -eq 0 ] || [ "${#RR[@]}" -eq 0 ]; then
    echo "CONVERGE_WAVE_RESULT=NO_OUTPUTS switch=- dir=$OUT  (A: ${#RA[@]} runs, REF: ${#RR[@]} with curves -- read"\
      "$OUT/A.s0.log; a trainer that never calls clip_grad_norm_ / a scalar backward: CURVES=log)"; exit 0
  fi
  args=(--a "${RA[@]}" --ref "${RR[@]}" --json "$OUT/curve.json")
  [ "${PAIRED:-0}" = 1 ] && args+=(--paired)
  [ -n "${MIN_EFFECT:-}" ] && args+=(--min-effect "$MIN_EFFECT")   # the user's gap is smaller than 1% loss / 10% gnorm
  for x in A REF; do
    d=$OUT; [ $x = REF ] && [ -n "${REF_FROM:-}" ] && d=$REF_FROM
    [ -s "$(cf "$d" $x.s0)" ] && [ -s "$(cf "$d" $x.d0)" ] && args+=(--same-seed "$x=$(cf "$d" $x.s0),$(cf "$d" $x.d0)")
  done
  while IFS= read -r r; do [ -n "$r" ] && args+=(--re "$r"); done <<< "${LOGRE:-}"
  for l in "${ARMLINES[@]}"; do
    a=${l%%|*}; a=${a%.s*}
    case $a in flip_*) case " ${done_arms:-} " in *" $a "*) ;; *)
      done_arms="${done_arms:-} $a"; mapfile -t RX < <(runs "$a")
      [ "${#RX[@]}" -gt 0 ] && args+=(--arm "${a#flip_}=$(IFS=,; echo "${RX[*]}")") ;; esac ;; esac
  done
  "$PY" "$ND_REPO_HOST/scripts/curve_compare.py" "${args[@]}" | tee "$OUT/curve.txt"
  v=$(sed -n 's/^CONVERGE_RESULT=\([A-Z_]*\).*/\1/p' "$OUT/curve.txt")
  # NOISE_TOO_HIGH in one pairing mode: judge the same runs in the other, instead of a second wave (2026-12-17: one
  # run resubmitted the wave to pair it; another ran paired, NOISE_TOO_HIGH, where unpaired said DIVERGE p=6e-6).
  # Paired needs seed i of every arm on the same batches and a deterministic A; a decisive answer replaces it
  if [ "$v" = NOISE_TOO_HIGH ] && [ "${#RA[@]}" -ge 3 ]; then
    if [ "${PAIRED:-0}" = 1 ]; then other=(); mode=unpaired
    elif [ "${#RA[@]}" = "${#RR[@]}" ] && ! grep -q '^CONVERGE_SAME_SEED arm=A differs' "$OUT/curve.txt"; then other=(--paired); mode=paired
    else mode=""; fi
    if [ -n "$mode" ]; then
      a2=(); for x in "${args[@]}"; do [ "$x" = --paired ] || a2+=("$x"); done
      "$PY" "$ND_REPO_HOST/scripts/curve_compare.py" "${a2[@]}" "${other[@]}" > "$OUT/curve.$mode.txt"
      vo=$(sed -n 's/^CONVERGE_RESULT=\([A-Z_]*\).*/\1/p' "$OUT/curve.$mode.txt")
      echo "CONVERGE_REJUDGED $mode=$vo (the same runs; curve.$mode.txt)"
      case $vo in DIVERGE|SAME) cp "$OUT/curve.txt" "$OUT/curve.first.txt"; cp "$OUT/curve.$mode.txt" "$OUT/curve.txt"
        grep '^CONVERGE_' "$OUT/curve.txt"; v=$vo ;; esac
    fi
  fi
  sw=$(sed -n 's/^CONVERGE_SWITCH=\([^ ]*\).*/\1/p' "$OUT/curve.txt")
  ssa=$(sed -n 's/^CONVERGE_SAME_SEED arm=A \([a-z_]*\)\( step=\([0-9]*\)\)\{0,1\}.*/\1@\3/p' "$OUT/curve.txt")
  ssr=$(sed -n 's/^CONVERGE_SAME_SEED arm=REF \([a-z_]*\)\( step=\([0-9]*\)\)\{0,1\}.*/\1@\3/p' "$OUT/curve.txt")
  ss=""; [ -n "$ssa$ssr" ] && ss=" same_seed=A:${ssa%@},REF:${ssr%@}"
  case "$ssa|$ssr" in differs*"|identical"*)
    echo "CONVERGE_NONDETERMINISTIC A's two seed-0 runs differ from step ${ssa#*@}, REF's are bit-identical: A's"\
      "configuration computes differently run to run -- a race, contention, atomics (step2-converge.md: Locate with"\
      "A A2 REF, then step4-lockstep.md's contended replay)" ;;
  esac
  echo "CONVERGE_WAVE_RESULT=${v:-ERROR} switch=${sw:--} dir=$OUT$ss"
  exit 0
fi

case " ${ARMS:-A REF} " in *" A "*) ;; *) echo "DIFF_WAVE_RESULT=RAN switch=- dir=$OUT  (no A arm)"; exit 0 ;; esac
case " ${ARMS:-A REF} " in *" REF "*) ;; *) echo "DIFF_WAVE_RESULT=RAN switch=- dir=$OUT  (no REF arm: nothing to compare -- check mode reads each arm's log)"; exit 0 ;; esac
args=(--a "$OUT/A/outputs.jsonl" --ref "$OUT/REF/outputs.jsonl" --json "$OUT/diff.json")
[ -s "$OUT/A2/outputs.jsonl" ] && args+=(--a2 "$OUT/A2/outputs.jsonl")
for l in "${ARMLINES[@]}"; do
  a=${l%%|*}; case $a in flip_*) [ -s "$OUT/$a/outputs.jsonl" ] && args+=(--arm "${a#flip_}=$OUT/$a/outputs.jsonl") ;; esac
done
[ -n "${DTYPE:-}" ] && args+=(--dtype "$DTYPE")
# no outputs (a trainer the tap does not see: Megatron calls torch.autograd.backward, never a scalar Tensor.backward
# or clip_grad_norm_) still has telemetry / module / collective records to compare below -- not an early exit
# (2026-12-17: every Megatron Locate wave stopped here)
nout=""
for f in "$OUT/A/outputs.jsonl" "$OUT/REF/outputs.jsonl"; do
  [ -s "$f" ] || nout="$f"
done
if [ -z "$nout" ]; then
  "$PY" "$ND_REPO_HOST/scripts/output_diff.py" "${args[@]}" | tee "$OUT/diff.txt"
fi
if [ -n "${TELEMETRY:-}" ] && [ -s "$OUT/A/telemetry.jsonl" ] && [ -s "$OUT/REF/telemetry.jsonl" ]; then
  : > "$OUT/telemetry.txt"
  # one comparison per rank (telemetry.jsonl = rank 0, telemetry.r<k>.jsonl): A's rank k against REF's rank k
  for fa in "$OUT"/A/telemetry.jsonl "$OUT"/A/telemetry.r*.jsonl; do
    [ -s "$fa" ] || continue
    f=$(basename -- "$fa"); [ -s "$OUT/REF/$f" ] || continue
    rk=$(sed -n 's/^telemetry\.r\([0-9]*\)\.jsonl$/\1/p' <<<"$f"); rk=${rk:-0}
    targs=(--a "$fa" --ref "$OUT/REF/$f" --json "$OUT/telemetry.r$rk.json")
    [ -s "$OUT/A2/$f" ] && targs+=(--a2 "$OUT/A2/$f")
    [ "${REF_PLAIN:-0}" = 1 ] && targs+=(--same-kernels)
    [ "${LOCKSTEP:-0}" = 1 ] && targs+=(--lockstep --steps "${LOCKSTEP_FROM:-1}-$(( ${LOCKSTEP_FROM:-1} + ${LOCKSTEP_STEPS:-3} - 1 ))")
    "$PY" "$ND_REPO_HOST/scripts/telemetry_compare.py" "${targs[@]}" | sed "s/^TELEMETRY_RESULT=/TELEMETRY_RESULT[rank $rk]=/" >> "$OUT/telemetry.txt"
  done
  # several ranks: also each arm's own data sharing and replica agreement
  for d in "$OUT"/A "$OUT"/REF; do
    n=$(ls "$d"/telemetry*.jsonl 2>/dev/null | wc -l)
    [ "$n" -gt 1 ] && "$PY" "$ND_REPO_HOST/scripts/telemetry_compare.py" --replicas "$d"/telemetry*.jsonl |
      sed "s/^/[$(basename -- "$d")] /" >> "$OUT/telemetry.txt"
  done
  cat "$OUT/telemetry.txt"
fi
for d in "$OUT"/A "$OUT"/REF "$OUT"/A2; do      # the collective check (ND_DIFF_COLLCHECK): per arm, no comparison needed
  ls "$d"/collcheck*.jsonl >/dev/null 2>&1 &&
    "$PY" "$ND_REPO_HOST/scripts/collcheck_compare.py" "$d" | sed "s/^/[$(basename -- "$d")] /" | tee -a "$OUT/collcheck.txt"
done
# module check and optimizer check, per rank (rank k's modules live in modcheck.r<k>.jsonl: a pipeline's last stage
# holds the output layer, 2026-12-17); several ranks: one summary line, the first WRONG rank's
: > "$OUT/modcheck.txt"
for fa in "$OUT"/A/modcheck*.jsonl; do
  [ -s "$fa" ] && [ -s "$OUT/REF/$(basename -- "$fa")" ] || continue
  rk=$(basename -- "$fa" .jsonl); rk=${rk#modcheck}; rk=${rk#.}; rk=${rk:-r0}
  "$PY" "$ND_REPO_HOST/scripts/modcheck_compare.py" --a "$fa" --ref "$OUT/REF/$(basename -- "$fa")" | sed "s/^/[$rk] /" >> "$OUT/modcheck.txt"
done
if [ -s "$OUT/modcheck.txt" ]; then
  nr=$(grep -c '\] MODCHECK_RESULT=' "$OUT/modcheck.txt")
  if [ "$nr" -le 1 ]; then sed -i 's/^\[r0\] //' "$OUT/modcheck.txt"; cat "$OUT/modcheck.txt"
  else
    grep -v '\] MODCHECK module=' "$OUT/modcheck.txt"
    w=$(grep -m1 '\] MODCHECK_RESULT=WRONG' "$OUT/modcheck.txt")
    if [ -n "$w" ]; then echo "MODCHECK_RESULT=${w#*MODCHECK_RESULT=} rank=$(echo "$w" | sed 's/^\[\(r[0-9]*\)\].*/\1/') ranks=$nr"
    else echo "MODCHECK_RESULT=CLEAN ranks=$nr"; fi
  fi
fi
[ "${LOCKSTEP:-0}" = 1 ] && [ "${LOCKSTEP_KEEP:-0}" != 1 ] && rm -f "$OUT"/lockstep/state_*.pt   # GBs per step
# no step outputs, but telemetry / the module check ran (a trainer whose backward the step tap does not see:
# Megatron, 2026-12-17): those lines are the result, not "no outputs"
if [ -n "$nout" ] && { [ -s "$OUT/telemetry.txt" ] || [ -s "$OUT/modcheck.txt" ]; }; then
  echo "DIFF_WAVE_RESULT=RECORDED switch=- dir=$OUT  (no step curves ($nout): read the TELEMETRY_RESULT / MODCHECK_RESULT lines above)"
  exit 0
fi
[ -n "$nout" ] && { echo "DIFF_WAVE_RESULT=NO_OUTPUTS switch=- dir=$OUT  ($nout empty: the tap saw no generate / backward"\
  "-- the records above still compared; a hand-written loop: TAP=fwd, or FUNC=<the function returning the outputs>)"; exit 0; }
v=$(sed -n 's/^ND_DIFF verdict=\([A-Z_]*\).*/\1/p' "$OUT/diff.txt")
sw=$(sed -n 's/^ND_DIFF_SWITCH=\([^ ]*\).*/\1/p' "$OUT/diff.txt")
echo "DIFF_WAVE_RESULT=${v:-ERROR} switch=${sw:--} dir=$OUT"
