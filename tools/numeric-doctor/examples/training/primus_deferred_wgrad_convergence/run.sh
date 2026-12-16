#!/bin/bash
#SBATCH --job-name=primus-convergence
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
# Megatron-LM GPT pretraining on one node of 8 GPUs (pipeline 2 x data parallel 4, the Primus image's Megatron-LM):
# it trains, with no NaN and no spike, but its loss and grad norm stay above the same run without the two
# performance options it turns on. Run from this folder; only the public Primus image is downloaded.
#
#   ./run.sh               the run (train.sh as is) and the reference (the same, the two options off), one after
#                          the other on the node's 8 GPUs, then both runs' loss and grad norm
#   ./run.sh run | ref     one of them
#   ./run.sh pull          only prepare the image (docker/podman: pull; apptainer: SIF)
#   sbatch -p <partition> run.sh              the same, on one exclusive SLURM node
#
# Environment (optional): ITERS=200 SEED=1234 OUT_DIR=./out/<date> IMAGE=<image>
#                         TRAIN_ARGS=<extra Megatron arguments, appended to train.sh's>
#                         RUNTIME=docker|podman|apptainer (default: the first one installed)
#                         CACHE_DIR=./cache (the container's home: JIT-built attention kernels, Megatron's dataset
#                                            helper; kept between runs)
#                         SCRATCH_DIR=<podman storage, apptainer cache; default: temporary, node-local>
#                         SIF_DIR=./sif (apptainer images, kept between runs)
set -u
# sbatch runs a spooled copy of this file, so under SLURM the folder is the submit directory. Physical paths
# (pwd -P): Apptainer cannot bind to a path that runs through a symlink under $HOME.
if [ -n "${SLURM_JOB_ID:-}" ]; then HERE=$SLURM_SUBMIT_DIR; else HERE=$(dirname "${BASH_SOURCE[0]}"); fi
HERE=$(cd "$HERE" && pwd -P) && cd "$HERE" || exit 2
[ -f train.sh ] || { echo "run.sh must run from (or be submitted from) its own folder"; exit 2; }

# The public Primus image v26.8, pinned by digest (= rocm/primus:v26.8-pytorch2.14-te2.17): ROCm 10.1 (TheRock 7.16),
# PyTorch 2.14.0+rocm10.1.0, TransformerEngine 2.17.1, Primus with Megatron-LM d3528a21 in
# /workspace/Primus/third_party/Megatron-LM. Nothing is installed or patched.
IMAGE=${IMAGE:-docker.io/rocm/primus@sha256:79629b5e5ba4fcfef1d49cfd9dc5247681243437e7fd1db815279870f41c1b3c}
ITERS=${ITERS:-200} SEED=${SEED:-1234} TRAIN_ARGS=${TRAIN_ARGS:-}
OUT_DIR=${OUT_DIR:-$HERE/out/$(date +%Y%m%d-%H%M%S)}
CACHE_DIR=${CACHE_DIR:-$HERE/cache}

#     arm  arguments appended to train.sh's
ARMS="run
      ref  --no-overlap-grad-reduce --no-defer-embedding-wgrad-compute"

RUNTIME=${RUNTIME:-$(for r in docker podman apptainer; do command -v $r >/dev/null && { echo $r; break; }; done)}
case $RUNTIME in docker|podman|apptainer) ;; *) echo "no container runtime (docker, podman, apptainer)"; exit 2 ;; esac
SIF_DIR=${SIF_DIR:-$HERE/sif}
KEEP_SCRATCH=${SCRATCH_DIR:+1}
SCRATCH_DIR=${SCRATCH_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/primus-conv-$(id -u).XXXX")}
mkdir -p "$SCRATCH_DIR" "$CACHE_DIR" && CACHE_DIR=$(cd "$CACHE_DIR" && pwd -P)
PODMAN=(podman --root "$SCRATCH_DIR/podman" --runroot "$SCRATCH_DIR/podman-run"
        --storage-opt overlay.ignore_chown_errors=true)
export APPTAINER_CACHEDIR=$SCRATCH_DIR/apptainer-cache APPTAINER_TMPDIR=$SCRATCH_DIR

NAME=primus-conv-$$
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
              { echo "pulling $IMAGE (about 15 GB)"; mkdir -p "$SCRATCH_DIR/docker-anon" &&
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
drun() { # drun <name> <command...>: the node's 8 GPUs
  local name=$1 kv flag=-e envs=(); shift
  [ "$RUNTIME" = apptainer ] && flag=--env
  # the container's home is the cache folder (TransformerEngine's JIT-built attention kernels, Megatron's dataset
  # helper); aiter logs only errors (its warnings, one per attention call, slow the run 20x)
  for kv in USER="$(id -un)" LOGNAME="$(id -un)" HOME="$CACHE_DIR" AITER_LOG_LEVEL=ERROR; do envs+=("$flag" "$kv"); done
  case $RUNTIME in
    docker) docker run --rm --name "$NAME-$name" --network=host --ipc=host \
              --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/kfd)" --group-add video \
              --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --shm-size=64g \
              -v "$HERE:$HERE:ro" -v "$CACHE_DIR:$CACHE_DIR" -w "$HERE" "${envs[@]}" "$IMAGE" "$@" ;;
    podman) "${PODMAN[@]}" run --rm --name "$NAME-$name" \
              --userns=keep-id --group-add keep-groups --network=host --ipc=host --security-opt label=disable \
              --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --shm-size=64g \
              -v "$HERE:$HERE:ro" -v "$CACHE_DIR:$CACHE_DIR" -w "$HERE" "${envs[@]}" "$IMAGE" "$@" ;;
    # Not --rocm: it would bind the host's ROCm libraries over the image's.
    apptainer) apptainer exec --cleanenv --no-mount tmp,cwd --home "$CACHE_DIR" \
                -B "$HERE:$HERE:ro" -B "$CACHE_DIR:$CACHE_DIR" --pwd "$HERE" "${envs[@]}" "$SIF" "$@" ;;
  esac
}

case "${1:-all}" in
  all) want="run ref" ;;
  pull) image_ready; exit $? ;;
  *) want="$*"
     for arm in $want; do grep -qw "^ *$arm" <<< "$ARMS" || { sed -n '6,22p' "$HERE/run.sh"; exit 2; }; done ;;
esac
mkdir -p "$OUT_DIR" && OUT_DIR=$(cd "$OUT_DIR" && pwd -P) || exit 2
echo "output: $OUT_DIR"
echo "=== iterations=$ITERS seed=$SEED host=$(hostname -s) runtime=$RUNTIME${TRAIN_ARGS:+ train_args=$TRAIN_ARGS}"
image_ready || exit 1
for arm in $want; do
  read -r name args <<< "$(grep -w "^ *$arm" <<< "$ARMS")"
  # shellcheck disable=SC2086
  drun "$name" bash "$HERE/train.sh" --train-iters "$ITERS" --seed "$SEED" $TRAIN_ARGS $args \
    > "$OUT_DIR/$name.log" 2>&1 || { echo "$name failed:"; grep -m1 -A8 Traceback "$OUT_DIR/$name.log" || tail -8 "$OUT_DIR/$name.log"; }
done

echo
echo "=== seed $SEED, $ITERS iterations, host $(hostname -s): Megatron's lm loss and grad norm ==="
for arm in $want; do
  awk -v a="$arm" '/ iteration +[0-9]+\/ +[0-9]+ \|/ {
      if (!match($0, /lm loss: [^ |]+/)) next; l = substr($0, RSTART + 9, RLENGTH - 9) + 0
      if (!match($0, /grad norm: [^ |]+/)) next; g = substr($0, RSTART + 11, RLENGTH - 11) + 0
      n++; if (n == 1) { l1 = l; g1 = g }; L[n % 50] = l; G[n % 50] = g }
    END { if (n == 0) { printf "%-4s no iteration lines (see its log)\n", a; exit }
      m = n < 50 ? n : 50; for (i = 0; i < m; i++) { sl += L[i]; sg += G[i] }
      printf "%-4s iterations=%d  iteration 1: loss=%.4f grad_norm=%.3f  last 50: loss=%.4f grad_norm=%.3f\n",
             a, n, l1, g1, sl / m, sg / m }' "$OUT_DIR/$arm.log"
done
