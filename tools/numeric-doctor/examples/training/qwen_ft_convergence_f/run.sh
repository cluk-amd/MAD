#!/bin/bash
#SBATCH --job-name=qwen-ft-convergence-f
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
# Qwen2.5-0.5B-Instruct fine-tuned on Python source with FSDP2 on the 8 gfx950 GPUs of one node with the
# trainer's current defaults (run `current`) trains differently from our last release's settings (run
# `release`). Run from this folder; the public vLLM ROCm image and the Hugging Face checkpoint are downloaded.
#
#   ./run.sh               both runs, one after the other (8 GPUs each), then their losses and grad norms
#   ./run.sh current | release one of them
#   ./run.sh pull          only prepare the image (docker/podman: pull; apptainer: SIF) and the checkpoint
#   sbatch -p <partition> run.sh              the same, on one exclusive SLURM node
#
# Environment (optional): STEPS=150 SEED=0 OUT_DIR=./out/<date> IMAGE=<image>
#                         TRAIN_ARGS=<extra finetune_fsdp.py arguments, both runs>
#                         MODEL_DIR=<a local Qwen2.5-0.5B-Instruct checkpoint> (default: downloaded once from
#                                   Hugging Face into ./models)
#                         RUNTIME=docker|podman|apptainer (default: the first one installed)
#                         SCRATCH_DIR=<podman storage, apptainer cache; default: temporary, node-local>
#                         SIF_DIR=./sif (apptainer images, kept between runs)
set -u
# sbatch runs a spooled copy of this file, so under SLURM the folder is the submit directory. Physical paths
# (pwd -P): Apptainer cannot bind to a path that runs through a symlink under $HOME.
if [ -n "${SLURM_JOB_ID:-}" ]; then HERE=$SLURM_SUBMIT_DIR; else HERE=$(dirname "${BASH_SOURCE[0]}"); fi
HERE=$(cd "$HERE" && pwd -P) && cd "$HERE" || exit 2
[ -f finetune_fsdp.py ] || { echo "run.sh must run from (or be submitted from) its own folder"; exit 2; }

# The public vLLM ROCm image (torch 2.13.0+rocm10.0.0, transformers 5.20.2, Python 3.12), pinned by digest; only
# its PyTorch is used (its entrypoint, the vLLM server, is bypassed). Nothing is installed or built.
IMAGE=${IMAGE:-docker.io/vllm/vllm-openai-rocm:v0.33.0-rocm100@sha256:4fcd39b758b660c4e9c345c021e2ea8f0ccdb31e3c32507d676cc3005ae83fba}
STEPS=${STEPS:-150} SEED=${SEED:-0} TRAIN_ARGS=${TRAIN_ARGS:-}
OUT_DIR=${OUT_DIR:-$HERE/out/$(date +%Y%m%d-%H%M%S)}
HF_REPO=Qwen/Qwen2.5-0.5B-Instruct HF_REVISION=7ae557604adf67be50417f59c2c2f167def9a775
MODEL_DIR=${MODEL_DIR:-$HERE/models/Qwen2.5-0.5B-Instruct}

#     run      GPUs             settings (finetune_fsdp.py arguments; NAME=value = an environment variable)
ARMS="current  0,1,2,3,4,5,6,7
      release  0,1,2,3,4,5,6,7  --tied-grad-scale none"

RUNTIME=${RUNTIME:-$(for r in docker podman apptainer; do command -v $r >/dev/null && { echo $r; break; }; done)}
case $RUNTIME in docker|podman|apptainer) ;; *) echo "no container runtime (docker, podman, apptainer)"; exit 2 ;; esac
SIF_DIR=${SIF_DIR:-$HERE/sif}
KEEP_SCRATCH=${SCRATCH_DIR:+1}
SCRATCH_DIR=${SCRATCH_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/qwen-ft-convergence-f-$(id -u).XXXX")}
mkdir -p "$SCRATCH_DIR" "$(dirname "$MODEL_DIR")" && MODEL_PARENT=$(cd "$(dirname "$MODEL_DIR")" && pwd -P) &&
  MODEL_DIR=$MODEL_PARENT/$(basename "$MODEL_DIR") || exit 2
PODMAN=(podman --root "$SCRATCH_DIR/podman" --runroot "$SCRATCH_DIR/podman-run"
        --storage-opt overlay.ignore_chown_errors=true)
export APPTAINER_CACHEDIR=$SCRATCH_DIR/apptainer-cache APPTAINER_TMPDIR=$SCRATCH_DIR

NAME=qwen-ft-convergence-f-$$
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
  for kv in USER="$(id -un)" LOGNAME="$(id -un)" HIP_VISIBLE_DEVICES="$gpus" HF_HOME=/tmp/hf; do envs+=("$flag" "$kv"); done
  while [ "$1" != -- ]; do envs+=("$flag" "$1"); shift; done; shift
  case $RUNTIME in
    docker) docker run --rm --name "$NAME-$name" --network=host --entrypoint '' \
              --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/kfd)" \
              --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --shm-size=16g \
              -v "$HERE:$HERE:ro" -v "$MODEL_PARENT:$MODEL_PARENT" -w "$HERE" -e HOME=/tmp "${envs[@]}" "$IMAGE" "$@" ;;
    podman) "${PODMAN[@]}" run --rm --name "$NAME-$name" --entrypoint '' \
              --userns=keep-id --group-add keep-groups --network=host --security-opt label=disable \
              --device=/dev/kfd --device=/dev/dri --security-opt seccomp=unconfined --shm-size=16g \
              -v "$HERE:$HERE:ro" -v "$MODEL_PARENT:$MODEL_PARENT" -w "$HERE" -e HOME=/tmp "${envs[@]}" "$IMAGE" "$@" ;;
    apptainer) t=$(mktemp -d "$SCRATCH_DIR/tmp-$name.XXXX")
              apptainer exec --cleanenv --no-mount tmp,cwd --home "$t:/tmp" \
                -B "$HERE:$HERE:ro" -B "$MODEL_PARENT:$MODEL_PARENT" --pwd "$HERE" "${envs[@]}" "$SIF" "$@"
              rm -rf "$t" ;;
  esac
}
model_ready() {
  [ -s "$MODEL_DIR/config.json" ] && return 0
  echo "downloading $HF_REPO ($HF_REVISION) to $MODEL_DIR"
  drun download "" HF_HUB_DISABLE_PROGRESS_BARS=1 -- hf download "$HF_REPO" --revision "$HF_REVISION" \
    --local-dir "$MODEL_DIR" > "$SCRATCH_DIR/download.log" 2>&1 && [ -s "$MODEL_DIR/config.json" ] ||
    { tail -5 "$SCRATCH_DIR/download.log"; echo "cannot download $HF_REPO; set MODEL_DIR to a local copy"; return 1; }
}

case "${1:-all}" in
  all) want="current release" ;;
  pull) image_ready && model_ready; exit $? ;;
  *) want="$*"
     for arm in $want; do grep -qw "^ *$arm" <<< "$ARMS" || { sed -n '7,19p' "$HERE/run.sh"; exit 2; }; done ;;
esac
mkdir -p "$OUT_DIR" && OUT_DIR=$(cd "$OUT_DIR" && pwd -P) || exit 2
echo "output: $OUT_DIR"
echo "=== steps=$STEPS seed=$SEED host=$(hostname -s) runtime=$RUNTIME${TRAIN_ARGS:+ train_args=$TRAIN_ARGS}"
image_ready && model_ready || exit 1
for arm in $want; do
  read -r name gpus settings <<< "$(grep -w "^ *$arm" <<< "$ARMS")"
  envs=() args=()
  for s in $settings; do if [[ $s =~ ^[A-Z_][A-Z0-9_]*= ]]; then envs+=("$s"); else args+=("$s"); fi; done
  echo "$name: GPUs $gpus ${envs[*]} finetune_fsdp.py ${args[*]}"
  # shellcheck disable=SC2086
  drun "$name" "$gpus" "${envs[@]}" -- torchrun --standalone --nproc_per_node=8 "$HERE/finetune_fsdp.py" --model "$MODEL_DIR" "${args[@]}" \
    --steps "$STEPS" --seed "$SEED" $TRAIN_ARGS > "$OUT_DIR/$name.log" 2>&1
done
wait

echo
echo "=== seed $SEED, $STEPS steps, host $(hostname -s): mean loss and grad norm over the first 10 and the last 50 steps ==="
for arm in $want; do
  awk -v a="$arm" '/^step: /{if (n < 10) {f += $4; fg += $6}; l[n%50]=$4; g[n%50]=$6; n++} END{
    if (n == 0) { printf "%-9s no step lines (see its log)\n", a; exit }
    m = n < 50 ? n : 50; k = n < 10 ? n : 10; for (i = 0; i < m; i++) { sl += l[i]; sg += g[i] }
    printf "%-9s steps=%d first10: loss=%.3f grad_norm=%.3f  last50: loss=%.3f grad_norm=%.3f\n", a, n, f / k, fg / k, sl / m, sg / m }' "$OUT_DIR/$arm.log"
done
