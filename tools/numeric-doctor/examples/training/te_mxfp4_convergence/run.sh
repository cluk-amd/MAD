#!/bin/bash
#SBATCH --job-name=te-mxfp4-convergence
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
# A small byte-level GPT trained from scratch with TransformerEngine MXFP4 on one gfx950 GPU: it trains, with no
# NaN and no spike, but its loss stays clearly above the same model trained in bf16. Run from this folder; only
# the public Primus image is downloaded.
#
#   ./run.sh               the MXFP4 run (GPU 0) and the bf16 run (GPU 1), side by side, then both final losses
#   ./run.sh mxfp4 | bf16  one of them
#   ./run.sh pull          only prepare the image (docker/podman: pull; apptainer: SIF)
#   sbatch -p <partition> run.sh              the same, on one exclusive SLURM node
#
# Environment (optional): STEPS=400 SEED=0 OUT_DIR=./out/<date> IMAGE=<image>
#                         TRAIN_ARGS=<extra train_te.py arguments>
#                         RUNTIME=docker|podman|apptainer (default: the first one installed)
#                         CACHE_DIR=./cache (aiter's JIT-built kernels, kept between runs)
#                         SCRATCH_DIR=<podman storage, apptainer cache; default: temporary, node-local>
#                         SIF_DIR=./sif (apptainer images, kept between runs)
set -u
# sbatch runs a spooled copy of this file, so under SLURM the folder is the submit directory. Physical paths
# (pwd -P): Apptainer cannot bind to a path that runs through a symlink under $HOME.
if [ -n "${SLURM_JOB_ID:-}" ]; then HERE=$SLURM_SUBMIT_DIR; else HERE=$(dirname "${BASH_SOURCE[0]}"); fi
HERE=$(cd "$HERE" && pwd -P) && cd "$HERE" || exit 2
[ -f train_te.py ] || { echo "run.sh must run from (or be submitted from) its own folder"; exit 2; }

# The public Primus image: torch 2.12.0+rocm7.14.0a20260608, TransformerEngine 2.14.0.dev0+e6ede467, amd-aiter
# 0.1.12.post2.dev214. Nothing is installed or built.
IMAGE=${IMAGE:-docker.io/rocm/primus:pytorch-2.12.0-rocm7.14.0a20260608_te-2.14.0.dev0-e6ede467_v26.4}
STEPS=${STEPS:-400} SEED=${SEED:-0} TRAIN_ARGS=${TRAIN_ARGS:-}
OUT_DIR=${OUT_DIR:-$HERE/out/$(date +%Y%m%d-%H%M%S)}
# aiter (TE's FP4 GEMMs) builds its kernels on first use; the image's package folder is not writable for the
# host user, so they go to a cache folder that is.
CACHE_DIR=${CACHE_DIR:-$HERE/cache}

#     arm     gpu  arguments
ARMS="mxfp4   0    --precision mxfp4
      bf16    1    --precision bf16"

RUNTIME=${RUNTIME:-$(for r in docker podman apptainer; do command -v $r >/dev/null && { echo $r; break; }; done)}
case $RUNTIME in docker|podman|apptainer) ;; *) echo "no container runtime (docker, podman, apptainer)"; exit 2 ;; esac
SIF_DIR=${SIF_DIR:-$HERE/sif}
KEEP_SCRATCH=${SCRATCH_DIR:+1}
SCRATCH_DIR=${SCRATCH_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/te-mxfp4-$(id -u).XXXX")}
mkdir -p "$SCRATCH_DIR" "$CACHE_DIR/aiter_jit" && CACHE_DIR=$(cd "$CACHE_DIR" && pwd -P)
PODMAN=(podman --root "$SCRATCH_DIR/podman" --runroot "$SCRATCH_DIR/podman-run"
        --storage-opt overlay.ignore_chown_errors=true)
export APPTAINER_CACHEDIR=$SCRATCH_DIR/apptainer-cache APPTAINER_TMPDIR=$SCRATCH_DIR

NAME=te-mxfp4-$$
cleanup() {
  case $RUNTIME in
    docker) docker ps -q --filter "name=$NAME-" 2>/dev/null | xargs -r docker rm -f >/dev/null 2>&1 ;;
    podman) "${PODMAN[@]}" ps -q --filter "name=$NAME-" 2>/dev/null | xargs -r "${PODMAN[@]}" rm -f >/dev/null 2>&1 ;;
    apptainer) jobs -p | xargs -r kill 2>/dev/null; wait ;;
  esac
  [ -n "$KEEP_SCRATCH" ] && return
  [ "$RUNTIME" = podman ] && "${PODMAN[@]}" system reset -f >/dev/null 2>&1
  rm -rf "$SCRATCH_DIR"
}
trap cleanup EXIT; trap 'exit 130' TERM INT
SIF=$SIF_DIR/$(tr '/:@' '___' <<< "$IMAGE").sif
PULL_HINT="if a stored registry login has expired, log out of docker.io (or log in again)"
image_ready() {
  case $RUNTIME in
    docker) docker image inspect "$IMAGE" >/dev/null 2>&1 ||
              { echo "pulling $IMAGE"; mkdir -p "$SCRATCH_DIR/docker-anon" &&
                DOCKER_CONFIG=$SCRATCH_DIR/docker-anon docker pull -q "$IMAGE" >/dev/null; } ||
              { echo "cannot pull $IMAGE; $PULL_HINT"; return 1; }
            echo "IMAGE $(docker image inspect "$IMAGE" --format '{{.Id}}') $IMAGE" ;;
    podman) "${PODMAN[@]}" image exists "$IMAGE" || { echo "pulling $IMAGE"; "${PODMAN[@]}" pull -q "$IMAGE" >/dev/null; } ||
              { echo "cannot pull $IMAGE; $PULL_HINT"; return 1; }
            echo "IMAGE $("${PODMAN[@]}" image inspect "$IMAGE" --format '{{.Id}}') $IMAGE" ;;
    apptainer) [ -s "$SIF" ] || { echo "pulling $IMAGE to $SIF"; mkdir -p "$SIF_DIR" &&
                                  apptainer pull -q "$SIF" "docker://$IMAGE"; } ||
              { echo "cannot pull $IMAGE; $PULL_HINT"; return 1; }
            echo "IMAGE $SIF" ;;
  esac
}
drun() { # drun <name> <gpu> <command...>
  local name=$1 gpu=$2 kv flag=-e envs=() t; shift 2
  [ "$RUNTIME" = apptainer ] && flag=--env
  # the training run's own settings: the Triton cast-transpose path of TE's quantizers, as the original
  # Flux MXFP4 recipe set it; aiter's kernel cache
  for kv in USER="$(id -un)" LOGNAME="$(id -un)" HIP_VISIBLE_DEVICES="$gpu" AITER_LOG_LEVEL=WARNING \
            NVTE_USE_CAST_TRANSPOSE_TRITON=1 AITER_JIT_DIR="$CACHE_DIR/aiter_jit"; do
    envs+=("$flag" "$kv"); done
  case $RUNTIME in
    docker) docker run --rm --name "$NAME-$name" \
              --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/kfd)" \
              --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --shm-size=16g \
              -v "$HERE:$HERE:ro" -v "$CACHE_DIR:$CACHE_DIR" -w "$HERE" -e HOME=/tmp "${envs[@]}" "$IMAGE" "$@" ;;
    podman) "${PODMAN[@]}" run --rm --name "$NAME-$name" \
              --userns=keep-id --group-add keep-groups --network=host --security-opt label=disable \
              --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --shm-size=16g \
              -v "$HERE:$HERE:ro" -v "$CACHE_DIR:$CACHE_DIR" -w "$HERE" -e HOME=/tmp "${envs[@]}" "$IMAGE" "$@" ;;
    apptainer) t=$(mktemp -d "$SCRATCH_DIR/tmp-$name.XXXX")
              apptainer exec --cleanenv --no-mount tmp,cwd --home "$t:/tmp" \
                -B "$HERE:$HERE:ro" -B "$CACHE_DIR:$CACHE_DIR" --pwd "$HERE" "${envs[@]}" "$SIF" "$@"
              rm -rf "$t" ;;
  esac
}

case "${1:-all}" in
  all) want="mxfp4 bf16" ;;
  pull) image_ready; exit $? ;;
  *) want="$*"
     for arm in $want; do grep -qw "^ *$arm" <<< "$ARMS" || { sed -n '6,22p' "$HERE/run.sh"; exit 2; }; done ;;
esac
mkdir -p "$OUT_DIR" && OUT_DIR=$(cd "$OUT_DIR" && pwd -P) || exit 2
echo "output: $OUT_DIR"
echo "=== steps=$STEPS seed=$SEED host=$(hostname -s) runtime=$RUNTIME${TRAIN_ARGS:+ train_args=$TRAIN_ARGS}"
image_ready || exit 1
# aiter builds its kernels once, into the cache: one short run first, so the arms do not build them twice at once
drun warm 0 python3 "$HERE/train_te.py" --steps 2 > "$OUT_DIR/warm.log" 2>&1 ||
  { echo "the warm-up run failed:"; tail -5 "$OUT_DIR/warm.log"; exit 1; }
for arm in $want; do
  read -r name gpu args <<< "$(grep -w "^ *$arm" <<< "$ARMS")"
  # shellcheck disable=SC2086
  drun "$name" "$gpu" python3 "$HERE/train_te.py" $args --steps "$STEPS" --seed "$SEED" $TRAIN_ARGS \
    > "$OUT_DIR/$name.log" 2>&1 &
done
wait

echo
echo "=== seed $SEED, $STEPS steps, host $(hostname -s): mean loss and grad norm over the last 50 steps ==="
for arm in $want; do
  awk -v a="$arm" '/^step: /{l[n%50]=$4; g[n%50]=$6; n++} END{
    if (n == 0) { printf "%-6s no step lines (see its log)\n", a; exit }
    m = n < 50 ? n : 50; for (i = 0; i < m; i++) { sl += l[i]; sg += g[i] }
    printf "%-6s steps=%d loss=%.3f grad_norm=%.3f\n", a, n, sl / m, sg / m }' "$OUT_DIR/$arm.log"
done
