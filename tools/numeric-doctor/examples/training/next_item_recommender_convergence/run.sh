#!/bin/bash
#SBATCH --job-name=next-item-recommender-convergence
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
# A next-item recommender with a full softmax over a 5-million-item catalogue, trained on one gfx950 GPU in the
# ROCm 7.2.4 PyTorch image: it trains, with no NaN, but its loss stays clearly above the same training run in the
# ROCm 7.14.1 image. Run from this folder; only public rocm/pytorch images are downloaded.
#
#   ./run.sh                   the run in the ROCm 7.2.4 image (GPU 0) and in the ROCm 7.14.1 one (GPU 1), side by
#                              side, then both runs' final losses
#   ./run.sh rocm72 | rocm714  one of them
#   ./run.sh pull              only prepare the images (docker/podman: pull; apptainer: SIF)
#   sbatch -p <partition> run.sh              the same, on one exclusive SLURM node
#
# Environment (optional): STEPS=1500 SEED=0 OUT_DIR=./out/<date> TRAIN_ARGS=<extra train_rec.py arguments>
#                         ROCM72_IMAGE=<image> ROCM714_IMAGE=<image>
#                         RUNTIME=docker|podman|apptainer (default: the first one installed)
#                         SCRATCH_DIR=<podman storage, apptainer cache; default: temporary, node-local>
#                         SIF_DIR=./sif (apptainer images, kept between runs)
set -u
# sbatch runs a spooled copy of this file, so under SLURM the folder is the submit directory. Physical paths
# (pwd -P): Apptainer cannot bind to a path that runs through a symlink under $HOME.
if [ -n "${SLURM_JOB_ID:-}" ]; then HERE=$SLURM_SUBMIT_DIR; else HERE=$(dirname "${BASH_SOURCE[0]}"); fi
HERE=$(cd "$HERE" && pwd -P) && cd "$HERE" || exit 2
[ -f train_rec.py ] || { echo "run.sh must run from (or be submitted from) its own folder"; exit 2; }

# AMD's public PyTorch release images, both PyTorch 2.10.0, Ubuntu 24.04, Python 3.12. Nothing is installed or built.
ROCM72_IMAGE=${ROCM72_IMAGE:-docker.io/rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0@sha256:4449f856653602317e4101a76fce599c7fcd58ccec2e539951fce5f73083179e}
ROCM714_IMAGE=${ROCM714_IMAGE:-docker.io/rocm/pytorch:rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.10.0@sha256:a39b69fe364a2919b66f03688c1505d391678f7e21dc4c77048fbacaba92bed4}
STEPS=${STEPS:-1500} SEED=${SEED:-0} TRAIN_ARGS=${TRAIN_ARGS:-}
OUT_DIR=${OUT_DIR:-$HERE/out/$(date +%Y%m%d-%H%M%S)}

#     arm       gpu  image
ARMS="rocm72    0    $ROCM72_IMAGE
      rocm714   1    $ROCM714_IMAGE"

RUNTIME=${RUNTIME:-$(for r in docker podman apptainer; do command -v $r >/dev/null && { echo $r; break; }; done)}
case $RUNTIME in docker|podman|apptainer) ;; *) echo "no container runtime (docker, podman, apptainer)"; exit 2 ;; esac
SIF_DIR=${SIF_DIR:-$HERE/sif}
KEEP_SCRATCH=${SCRATCH_DIR:+1}
SCRATCH_DIR=${SCRATCH_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/next-item-$(id -u).XXXX")}
mkdir -p "$SCRATCH_DIR"
PODMAN=(podman --root "$SCRATCH_DIR/podman" --runroot "$SCRATCH_DIR/podman-run"
        --storage-opt overlay.ignore_chown_errors=true)
export APPTAINER_CACHEDIR=$SCRATCH_DIR/apptainer-cache APPTAINER_TMPDIR=$SCRATCH_DIR

NAME=next-item-$$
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
  all) want="rocm72 rocm714" ;;
  pull) rc=0; for im in "$ROCM72_IMAGE" "$ROCM714_IMAGE"; do image_ready "$im" || rc=1; done; exit $rc ;;
  *) want="$*"
     for arm in $want; do grep -qw "^ *$arm" <<< "$ARMS" || { sed -n '6,20p' "$HERE/run.sh"; exit 2; }; done ;;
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
  drun "$name" "$gpu" "$image" python3 "$HERE/train_rec.py" --steps "$STEPS" --seed "$SEED" $TRAIN_ARGS \
    > "$OUT_DIR/$name.log" 2>&1 &
done
wait

echo
echo "=== seed $SEED, $STEPS steps, host $(hostname -s): mean loss over the last 200 steps ==="
for arm in $want; do
  line=$(grep '^done:' "$OUT_DIR/$arm.log" | tail -1)
  printf '%-9s %s\n' "$arm" "${line:-no summary line (see its log: $OUT_DIR/$arm.log)}"
done
