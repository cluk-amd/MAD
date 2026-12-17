#!/bin/bash
#SBATCH --job-name=code-decoder-convergence
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
# A small byte-level decoder with post-norm residual blocks on one gfx950 GPU: with the fused add + RMSNorm kernel
# (run `fused`) its loss never leaves the unigram level, while the same script with the add and the RMSNorm in plain
# PyTorch (run `torch`) trains normally; no NaN. Run from this folder; only the public vLLM ROCm image is downloaded.
#
#   ./run.sh                both runs side by side (GPU 0: fused, GPU 1: torch), then each run's final losses
#   ./run.sh fused | torch  one of them
#   ./run.sh pull          only prepare the image (docker/podman: pull; apptainer: SIF)
#   sbatch -p <partition> run.sh              the same, on one exclusive SLURM node
#
# Environment (optional): STEPS=2500 SEED=0 OUT_DIR=./out/<date> IMAGE=<image>
#                         TRAIN_ARGS=<extra train_decoder.py arguments, both runs>
#                         RUNTIME=docker|podman|apptainer (default: the first one installed)
#                         SCRATCH_DIR=<podman storage, apptainer cache; default: temporary, node-local>
#                         SIF_DIR=./sif (apptainer images, kept between runs)
set -u
# sbatch runs a spooled copy of this file, so under SLURM the folder is the submit directory. Physical paths
# (pwd -P): Apptainer cannot bind to a path that runs through a symlink under $HOME.
if [ -n "${SLURM_JOB_ID:-}" ]; then HERE=$SLURM_SUBMIT_DIR; else HERE=$(dirname "${BASH_SOURCE[0]}"); fi
HERE=$(cd "$HERE" && pwd -P) && cd "$HERE" || exit 2
[ -f train_decoder.py ] || { echo "run.sh must run from (or be submitted from) its own folder"; exit 2; }

# The public vLLM ROCm image (torch 2.13.0+rocm10.0.0, Python 3.12), pinned by digest; only its PyTorch is used
# (its entrypoint, the vLLM server, is bypassed). Nothing is installed or built.
IMAGE=${IMAGE:-docker.io/vllm/vllm-openai-rocm:v0.33.0-rocm100@sha256:4fcd39b758b660c4e9c345c021e2ea8f0ccdb31e3c32507d676cc3005ae83fba}
STEPS=${STEPS:-2500} SEED=${SEED:-0} TRAIN_ARGS=${TRAIN_ARGS:-}
OUT_DIR=${OUT_DIR:-$HERE/out/$(date +%Y%m%d-%H%M%S)}

#     run    GPUs  settings (train_decoder.py arguments; NAME=value = an environment variable)
ARMS="fused  0     --norm fused
      torch  1     --norm torch"

RUNTIME=${RUNTIME:-$(for r in docker podman apptainer; do command -v $r >/dev/null && { echo $r; break; }; done)}
case $RUNTIME in docker|podman|apptainer) ;; *) echo "no container runtime (docker, podman, apptainer)"; exit 2 ;; esac
SIF_DIR=${SIF_DIR:-$HERE/sif}
KEEP_SCRATCH=${SCRATCH_DIR:+1}
SCRATCH_DIR=${SCRATCH_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/code-dec-$(id -u).XXXX")}
mkdir -p "$SCRATCH_DIR"
PODMAN=(podman --root "$SCRATCH_DIR/podman" --runroot "$SCRATCH_DIR/podman-run"
        --storage-opt overlay.ignore_chown_errors=true)
export APPTAINER_CACHEDIR=$SCRATCH_DIR/apptainer-cache APPTAINER_TMPDIR=$SCRATCH_DIR

NAME=code-dec-$$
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
drun() { # drun <name> <gpus> <env K=V ...> -- <command...>
  local name=$1 gpus=$2 kv flag=-e envs=() t; shift 2
  [ "$RUNTIME" = apptainer ] && flag=--env
  for kv in USER="$(id -un)" LOGNAME="$(id -un)" HIP_VISIBLE_DEVICES="$gpus"; do envs+=("$flag" "$kv"); done
  while [ "$1" != -- ]; do envs+=("$flag" "$1"); shift; done; shift
  case $RUNTIME in
    docker) docker run --rm --name "$NAME-$name" --entrypoint '' \
              --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/kfd)" \
              --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --shm-size=16g \
              -v "$HERE:$HERE:ro" -w "$HERE" -e HOME=/tmp "${envs[@]}" "$IMAGE" "$@" ;;
    podman) "${PODMAN[@]}" run --rm --name "$NAME-$name" --entrypoint '' \
              --userns=keep-id --group-add keep-groups --network=host --security-opt label=disable \
              --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --shm-size=16g \
              -v "$HERE:$HERE:ro" -w "$HERE" -e HOME=/tmp "${envs[@]}" "$IMAGE" "$@" ;;
    apptainer) t=$(mktemp -d "$SCRATCH_DIR/tmp-$name.XXXX")
              apptainer exec --cleanenv --no-mount tmp,cwd --home "$t:/tmp" \
                -B "$HERE:$HERE:ro" --pwd "$HERE" "${envs[@]}" "$SIF" "$@"
              rm -rf "$t" ;;
  esac
}

case "${1:-all}" in
  all) want="fused torch" ;;
  pull) image_ready; exit $? ;;
  *) want="$*"
     for arm in $want; do grep -qw "^ *$arm" <<< "$ARMS" || { sed -n '6,20p' "$HERE/run.sh"; exit 2; }; done ;;
esac
mkdir -p "$OUT_DIR" && OUT_DIR=$(cd "$OUT_DIR" && pwd -P) || exit 2
echo "output: $OUT_DIR"
echo "=== steps=$STEPS seed=$SEED host=$(hostname -s) runtime=$RUNTIME${TRAIN_ARGS:+ train_args=$TRAIN_ARGS}"
image_ready || exit 1
for arm in $want; do
  read -r name gpus settings <<< "$(grep -w "^ *$arm" <<< "$ARMS")"
  envs=() args=()
  for s in $settings; do if [[ $s =~ ^[A-Z_][A-Z0-9_]*= ]]; then envs+=("$s"); else args+=("$s"); fi; done
  echo "$name: GPUs $gpus ${envs[*]} train_decoder.py ${args[*]}"
  # shellcheck disable=SC2086
  drun "$name" "$gpus" "${envs[@]}" -- python3 "$HERE/train_decoder.py" "${args[@]}" \
    --steps "$STEPS" --seed "$SEED" $TRAIN_ARGS > "$OUT_DIR/$name.log" 2>&1 &
done
wait

echo
echo "=== seed $SEED, $STEPS steps, host $(hostname -s): mean training loss of the last 200 steps, held-out loss ==="
for arm in $want; do
  line=$(grep '^done:' "$OUT_DIR/$arm.log" | tail -1)
  printf '%-6s %s\n' "$arm" "${line:-no summary line (see its log: $OUT_DIR/$arm.log)}"
done
