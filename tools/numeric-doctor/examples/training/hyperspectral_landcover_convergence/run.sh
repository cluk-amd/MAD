#!/bin/bash
#SBATCH --job-name=hyperspectral-landcover-convergence
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
# A per-pixel land-cover classifier for hyperspectral scenes, trained on one gfx950 GPU in the ROCm 10.1 / PyTorch
# 2.14 image: it trains, with no NaN, but its loss stays far above the same training run in the newer ROCm 10.2 /
# PyTorch 2.15 image. Run from this folder; only public rocm/pytorch images are downloaded. Each run needs ~230 GiB
# of GPU memory (a 288 GB MI350X / MI355X).
#
#   ./run.sh                   the run in the current image (GPU 0) and in the newer one (GPU 1), side by side,
#                              then both runs' final losses
#   ./run.sh current | newer   one of them
#   ./run.sh pull              only prepare the images (docker/podman: pull; apptainer: SIF)
#   sbatch -p <partition> run.sh              the same, on one exclusive SLURM node
#
# Environment (optional): STEPS=300 SEED=0 OUT_DIR=./out/<date> TRAIN_ARGS=<extra train_hsi.py arguments>
#                         CURRENT_IMAGE=<image> NEWER_IMAGE=<image>
#                         RUNTIME=docker|podman|apptainer (default: the first one installed)
#                         SCRATCH_DIR=<podman storage, apptainer cache; default: temporary, node-local>
#                         SIF_DIR=./sif (apptainer images, kept between runs)
set -u
# sbatch runs a spooled copy of this file, so under SLURM the folder is the submit directory. Physical paths
# (pwd -P): Apptainer cannot bind to a path that runs through a symlink under $HOME.
if [ -n "${SLURM_JOB_ID:-}" ]; then HERE=$SLURM_SUBMIT_DIR; else HERE=$(dirname "${BASH_SOURCE[0]}"); fi
HERE=$(cd "$HERE" && pwd -P) && cd "$HERE" || exit 2
[ -f train_hsi.py ] || { echo "run.sh must run from (or be submitted from) its own folder"; exit 2; }

# AMD's public PyTorch release images, Ubuntu 24.04, Python 3.12. Nothing is installed or built.
CURRENT_IMAGE=${CURRENT_IMAGE:-docker.io/rocm/pytorch:rocm10.1.0_ubuntu24.04_py3.12_pytorch_release_2.14.0@sha256:099f59a3bee9c436f5cc57db6bc6076fdeda579c57e9e22ae40f856d5905b3e4}
NEWER_IMAGE=${NEWER_IMAGE:-docker.io/rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0@sha256:fe66c7b7b2d746d028471685eab44b399c8a31b89a66bf5ca6c6473cd5432fb1}
STEPS=${STEPS:-300} SEED=${SEED:-0} TRAIN_ARGS=${TRAIN_ARGS:-}
OUT_DIR=${OUT_DIR:-$HERE/out/$(date +%Y%m%d-%H%M%S)}

#     arm       gpu  image
ARMS="current   0    $CURRENT_IMAGE
      newer     1    $NEWER_IMAGE"

RUNTIME=${RUNTIME:-$(for r in docker podman apptainer; do command -v $r >/dev/null && { echo $r; break; }; done)}
case $RUNTIME in docker|podman|apptainer) ;; *) echo "no container runtime (docker, podman, apptainer)"; exit 2 ;; esac
SIF_DIR=${SIF_DIR:-$HERE/sif}
KEEP_SCRATCH=${SCRATCH_DIR:+1}
SCRATCH_DIR=${SCRATCH_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/hsi-lc-$(id -u).XXXX")}
mkdir -p "$SCRATCH_DIR"
PODMAN=(podman --root "$SCRATCH_DIR/podman" --runroot "$SCRATCH_DIR/podman-run"
        --storage-opt overlay.ignore_chown_errors=true)
export APPTAINER_CACHEDIR=$SCRATCH_DIR/apptainer-cache APPTAINER_TMPDIR=$SCRATCH_DIR

NAME=hsi-lc-$$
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
sif_of() { echo "$SIF_DIR/$(tr '/:@' '___' <<< "$1").sif"; }
PULL_HINT="if a stored registry login has expired, log out of docker.io (or log in again)"
image_ready() { # image_ready <image>
  local image=$1 sif; sif=$(sif_of "$1")
  case $RUNTIME in
    docker) docker image inspect "$image" >/dev/null 2>&1 ||
              { echo "pulling $image"; mkdir -p "$SCRATCH_DIR/docker-anon" &&
                DOCKER_CONFIG=$SCRATCH_DIR/docker-anon docker pull -q "$image" >/dev/null; } ||
              { echo "cannot pull $image; $PULL_HINT"; return 1; }
            echo "IMAGE $(docker image inspect "$image" --format '{{.Id}}') $image" ;;
    podman) "${PODMAN[@]}" image exists "$image" || { echo "pulling $image"; "${PODMAN[@]}" pull -q "$image" >/dev/null; } ||
              { echo "cannot pull $image; $PULL_HINT"; return 1; }
            echo "IMAGE $("${PODMAN[@]}" image inspect "$image" --format '{{.Id}}') $image" ;;
    apptainer) [ -s "$sif" ] || { echo "pulling $image to $sif"; mkdir -p "$SIF_DIR" &&
                                  apptainer pull -q "$sif" "docker://${image#docker.io/}"; } ||
              { echo "cannot pull $image; $PULL_HINT"; return 1; }
            echo "IMAGE $sif" ;;
  esac
}
drun() { # drun <name> <gpu> <image> <command...>
  local name=$1 gpu=$2 image=$3 kv flag=-e envs=() t; shift 3
  [ "$RUNTIME" = apptainer ] && flag=--env
  for kv in USER="$(id -un)" LOGNAME="$(id -un)" HIP_VISIBLE_DEVICES="$gpu"; do envs+=("$flag" "$kv"); done
  case $RUNTIME in
    docker) docker run --rm --name "$NAME-$name" \
              --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/kfd)" \
              --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --shm-size=16g \
              -v "$HERE:$HERE:ro" -w "$HERE" -e HOME=/tmp "${envs[@]}" "$image" "$@" ;;
    podman) "${PODMAN[@]}" run --rm --name "$NAME-$name" \
              --userns=keep-id --group-add keep-groups --network=host --security-opt label=disable \
              --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --shm-size=16g \
              -v "$HERE:$HERE:ro" -w "$HERE" -e HOME=/tmp "${envs[@]}" "$image" "$@" ;;
    apptainer) t=$(mktemp -d "$SCRATCH_DIR/tmp-$name.XXXX")
              apptainer exec --cleanenv --no-mount tmp,cwd --home "$t:/tmp" \
                -B "$HERE:$HERE:ro" --pwd "$HERE" "${envs[@]}" "$(sif_of "$image")" "$@"
              rm -rf "$t" ;;
  esac
}

case "${1:-all}" in
  all) want="current newer" ;;
  pull) rc=0; for im in "$CURRENT_IMAGE" "$NEWER_IMAGE"; do image_ready "$im" || rc=1; done; exit $rc ;;
  *) want="$*"
     for arm in $want; do grep -qw "^ *$arm" <<< "$ARMS" || { sed -n '7,22p' "$HERE/run.sh"; exit 2; }; done ;;
esac
mkdir -p "$OUT_DIR" && OUT_DIR=$(cd "$OUT_DIR" && pwd -P) || exit 2
echo "output: $OUT_DIR"
echo "=== steps=$STEPS seed=$SEED host=$(hostname -s) runtime=$RUNTIME${TRAIN_ARGS:+ train_args=$TRAIN_ARGS}"
for arm in $want; do
  read -r name gpu image <<< "$(grep -w "^ *$arm" <<< "$ARMS")"
  image_ready "$image" || exit 1
done
for arm in $want; do
  read -r name gpu image <<< "$(grep -w "^ *$arm" <<< "$ARMS")"
  # shellcheck disable=SC2086
  drun "$name" "$gpu" "$image" python3 "$HERE/train_hsi.py" --steps "$STEPS" --seed "$SEED" $TRAIN_ARGS \
    > "$OUT_DIR/$name.log" 2>&1 &
done
wait

echo
echo "=== seed $SEED, $STEPS steps, host $(hostname -s): mean training loss of the last 50 steps, held-out loss ==="
for arm in $want; do
  line=$(grep '^done:' "$OUT_DIR/$arm.log" | tail -1)
  printf '%-8s %s\n' "$arm" "${line:-no summary line (see its log: $OUT_DIR/$arm.log)}"
done
