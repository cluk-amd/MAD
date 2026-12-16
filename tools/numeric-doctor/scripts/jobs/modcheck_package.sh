#!/bin/bash
#SBATCH --job-name=nd-modcheck-package
#SBATCH --nodes=1
#SBATCH --time=00:30:00
# Package a module-check reproducer (step4-lockstep.md) as a tarball a vendor runs without the model, and verify it
# the way the capture-to-reproducer job verifies its capsule packages: extracted, its own run.sh in an empty
# environment, on this node.
#
#   CAPSULE=<ART>/diff/<job>/A/modcheck_<module>.pt  [SWITCH_ENV='VAR=value ...']  [NAME=repro-mod-<module>]
#   [ITERS=10] ND_ENV=<ARTIFACT_DIR>/env.sh scripts/nd submit --name modpkg --gpus 1 --step 'step6[G1]' -- modcheck_package.sh
#
# The package: capsule/<the .pt>, scripts/modcheck_replay.py, the runtime layer (scripts/nd + env, the profile's
# image and runtime knobs baked in: package_lib.sh), run.sh (replays the module's call ITERS times and compares it
# with the float64 results in the capsule), README.md; with SWITCH_ENV also validate.sh -- run.sh as is (must be
# WRONG) and with SWITCH_ENV added to the environment (the configuration the seeds wave's switch names: must be
# CLEAN). The module's class must import in the image (the model's own image): a class defined in the training
# script (`__main__`) is shipped as model_src/<file>.py when the capsule names its file.
# Ledger: `TARBALL <sha256> <path> size=<n>` (step 6's line), last line
#   MODCHECK_PACKAGE_RESULT=<WRONG|CLEAN|ERROR> validate=<PASS|FAIL|-> tarball=<path>
set -u
# shellcheck disable=SC1091
source "${ND_REPO_HOST:?run through nd submit, or export ND_REPO_HOST}/scripts/env/lib.sh"
nd_job_init
source "$ND_LIB_DIR/package_lib.sh"
ART=${ND_ART_HOST:?no artifact dir: use the investigation env.sh as ND_ENV}
LEDGER=${LEDGER:-$ART/ledger.md}
LG() { [ -f "$LEDGER" ] && python3 "$(nd_tool ledger.py)" "$LEDGER" "$@" >/dev/null; return 0; }
STEP=${STEP:-step6[G1]}
: "${CAPSULE:?CAPSULE=<modcheck_<module>.pt>}"
[ -f "$CAPSULE" ] || CAPSULE=$ART/$CAPSULE
[ -s "$CAPSULE" ] || nd_die "CAPSULE=$CAPSULE: no such file"
cap=$(basename -- "$CAPSULE"); mod=${cap#modcheck_}; mod=${mod%.pt}
NAME=${NAME:-repro-mod-$mod}
P=$ART/$NAME; V=$ART/verify/$NAME.$ND_JOB_TAG; host=$(hostname -s)
rm -rf "$P" && mkdir -p "$P/capsule" "$P/scripts" || nd_die "cannot create $P"
cp -- "$CAPSULE" "$P/capsule/" && cp -- "$ND_REPO_HOST/scripts/modcheck_replay.py" "$P/scripts/"
ship_runtime "$P" || nd_die "ship_runtime failed"
# a module class the image cannot import (defined in the training script): its source file, when the capsule names it
src=$("$ND" run --gpus 0 -- "python3 -c 'import torch,sys; r=torch.load(sys.argv[1], map_location=\"cpu\", weights_only=False); print(\"MODSRC\", r.get(\"module_file\") or \"-\", r.get(\"module_class\") or \"-\")' \$ND_ART/${CAPSULE#"$ART"/}" 2>/dev/null | sed -n 's/^MODSRC //p' | tail -1)
msrc=${src%% *}
if [ -n "$msrc" ] && [ "$msrc" != - ] && [ -f "$msrc" ]; then
  mkdir -p "$P/model_src" && cp -- "$msrc" "$P/model_src/"
fi
bake_runtime
cat >"$P/run.sh" <<EOF
#!/bin/bash
#SBATCH --job-name=modcheck-repro
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH --time=00:30:00
# Reproduce the wrong module call without the model: replay one call of \`$mod\` from capsule/ -- forward under
# the run's autocast, backward with the gradient it received -- ITERS times, and compare every result with the
# float64 recompute stored in the capsule.
#
#   bash run.sh          # on a GPU node
#   sbatch [<site args: account, partition, GPU request>] run.sh    # Slurm, from this directory
#   RUNTIME=apptainer|docker|podman|native  IMAGE=...  GPU=0  ITERS=$((${ITERS:-10}))  EXTRA_ENV='VAR=value ...'
# this site: ${site_cmd:-bash run.sh}
#
# Result: the last line, MODCHECK_REPLAY_RESULT=<WRONG|CLEAN> worst=<result> rel=<..>. See README.md.
set -uo pipefail
if [ -n "\${SLURM_JOB_ID:-}" ]; then HERE=\$SLURM_SUBMIT_DIR; else HERE=\$(dirname -- "\$0"); fi
HERE=\$(cd -- "\$HERE" && pwd -P) || exit 2
[ -f "\$HERE/scripts/modcheck_replay.py" ] || { echo "run.sh must run from (or be submitted from) its own directory"; exit 2; }
$(runtime_lines)
exec "\$HERE/scripts/nd" run --gpus "\${GPU:-0}" -- "PYTHONPATH=\\\$ND_REPO/model_src:\\\${PYTHONPATH:-} python3 \\\$ND_REPO/scripts/modcheck_replay.py \\\$ND_REPO/capsule/$cap --iters \${ITERS:-${ITERS:-10}}"
EOF
chmod +x "$P/run.sh"
if [ -n "${SWITCH_ENV:-}" ]; then
  cat >"$P/validate.sh" <<EOF
#!/bin/bash
# The verdict: run.sh in the run's configuration must be WRONG, and with \`$SWITCH_ENV\` (the configuration the
# investigation's switch names) CLEAN. Last line: VALIDATE_RESULT=<PASS|FAIL> stock=<..> switched=<..>
set -uo pipefail
HERE=\$(cd -- "\$(dirname -- "\$0")" && pwd -P) || exit 2
a=\$(bash "\$HERE/run.sh" 2>&1 | sed -n 's/^MODCHECK_REPLAY_RESULT=//p' | tail -1)
base=\$(sed -n "s/^export EXTRA_ENV=\\\${EXTRA_ENV-'\\(.*\\)'}.*/\\1/p" "\$HERE/run.sh")
b=\$(EXTRA_ENV="\${EXTRA_ENV:-\$base} $SWITCH_ENV" bash "\$HERE/run.sh" 2>&1 | sed -n 's/^MODCHECK_REPLAY_RESULT=//p' | tail -1)
echo "stock:    \${a:-no result}"; echo "switched: \${b:-no result}"
case "\$a|\$b" in WRONG*"|"CLEAN*) v=PASS ;; *) v=FAIL ;; esac
echo "VALIDATE_RESULT=\$v stock=\${a%% *} switched=\${b%% *}"
EOF
  chmod +x "$P/validate.sh"
fi

# verify: the extracted tarball's own run.sh (and validate.sh) in an empty environment, as a vendor runs it
tb=$ART/$NAME.tar.gz
tar -czf "$tb" -C "$ART" "$NAME" || nd_die "tar failed"
rm -rf "$V" && mkdir -p "$V" && tar -xzf "$tb" -C "$V" || nd_die "extract failed"
X=$V/$NAME
vr() { env -i HOME="$HOME" USER="${USER:-$(id -un)}" LOGNAME="${LOGNAME:-$(id -un)}" PATH="$PATH" \
         LANG="${LANG:-C.UTF-8}" bash -c 'cd -- "$1" && exec bash "./$2"' _ "$X" "$1" >"$V/$1.$host.out" 2>&1; }
vr run.sh
res=$(sed -n 's/^MODCHECK_REPLAY_RESULT=//p' "$V/run.sh.$host.out" | tail -1)
val=-
if [ -n "${SWITCH_ENV:-}" ]; then
  vr validate.sh
  val=$(sed -n 's/^VALIDATE_RESULT=\([A-Z]*\).*/\1/p' "$V/validate.sh.$host.out" | tail -1); val=${val:-FAIL}
fi
v=${res%% *}; [ -n "$v" ] || v=ERROR
cat >"$P/README.md" <<EOF
# Module reproducer: \`$mod\`

One call of the module \`$mod\`, captured in lockstep from the model run (debug-numeric step4-lockstep.md):
its inputs, the gradient its output received, the run's autocast state (torch's, and TransformerEngine's fp8 /
fp4 recipe), and the same call recomputed in float64 (float32 for a module that refuses float64).
\`run.sh\` replays the call -- forward and backward -- and compares each result (out, grad_in<i>, grad.<param>) with
the stored high-precision one: \`rel\` = ||replay - reference|| / ||reference||.

    bash run.sh             # last line MODCHECK_REPLAY_RESULT=<WRONG|CLEAN> worst=<result> rel=<..>
$( [ -n "${SWITCH_ENV:-}" ] && printf '    bash validate.sh        # WRONG as is, CLEAN with %s: VALIDATE_RESULT=PASS\n' "$SWITCH_ENV")

Verified from the extracted tarball on $host ($(date +%F)): run.sh -> ${res:-no result}${SWITCH_ENV:+; validate.sh -> $val}.
Image: ${IMAGE:-${SIF:-as in the profile}}. The module class must import in that image$( [ -d "$P/model_src" ] && printf ' (model_src/ holds its source file; run.sh puts it on PYTHONPATH)').
EOF
# an empty README is a broken package, not a pass (2026-12-16: a heredoc expansion error left it empty, PASS)
[ -s "$P/README.md" ] || { echo "MODCHECK_PACKAGE_RESULT=ERROR validate=$val tarball=- (README.md empty: the heredoc failed)"; exit 1; }
# the README is part of the package: pack again (the verified files are unchanged)
tar -czf "$tb" -C "$ART" "$NAME" || nd_die "tar failed"
sha=$(sha256sum "$tb" | cut -d' ' -f1); size=$(stat -c %s "$tb")
LG note "$STEP" "TARBALL $sha $tb size=$size module=$mod replay=${res:-none} validate=$val (verified extracted on $host)"
echo "MODCHECK_PACKAGE_RESULT=$v validate=$val tarball=$tb"
