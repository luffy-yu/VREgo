#!/usr/bin/env bash
#
# run.sh -- run a command inside the VREgo container with everything mounted.
#
#   docker/run.sh                          interactive shell
#   docker/run.sh python -m preprocess.PicoPreprocess --mps_path data/bulk/cube_tray/pico --task cube_tray
#   docker/run.sh bash docker/verify.sh
#
# Works from Git Bash on Windows (Docker Desktop, WSL2 backend) and from Linux.
#
# Layout inside the container, and why each mount is what it is:
#
#   /workspace/VREgo             bind  <- this repo. Live-editable; few files, so a slow
#                                         Windows bind mount does not matter.
#   /workspace/VREgo/data        vol   vrego_data   } Named volumes, NOT bind mounts.
#   /workspace/VREgo/runs        vol   vrego_runs   } Preprocessing writes ~12 small files
#   /root/.cache                 vol   vrego_cache  } per frame; on Docker Desktop a Windows bind
#                                         mount is ~5x slower to write them and ~200x slower to
#                                         read them back (3000 x 20 KB: 9.0 s / 3.9 s bind vs
#                                         1.9 s / 0.02 s volume).
#   /egokit/episodes             bind  <- EgoKit (PICO) episodes, read-only. A few large files.
#   /scratch                     bind  <- VREGO_SCRATCH, if set: e.g. the Aria takes to import.
#   /outputs                     bind  <- results to look at from the host.
#
# On a Linux machine, where a bind mount is as fast as a volume, a host directory can take a
# volume's place, so data and results sit on a disk of your choice and can be read without
# Docker: VREGO_DATA_DIR, VREGO_RUNS_DIR, VREGO_CACHE_DIR (the cache is best left a volume).
# VREGO_OUTPUTS moves /outputs, EGOKIT_EPISODES the episodes; VREGO_NAME names the container
# (scripts/run_experiments.py finds its jobs so); VREGO_VOLUME_PREFIX renames the three volumes
# (default "vrego": vrego_data, vrego_runs, vrego_cache).
#
# GPU access -- VREGO_GPU = auto (default) | wsl | native | none
#
#   native  `--gpus all`, i.e. the NVIDIA container runtime. Correct on Linux hosts.
#           VREGO_GPU_DEVICES=2 (or 0,1) gives the container those GPUs only.
#   wsl     pass /dev/dxg and mount WSL's own driver library directory (/usr/lib/wsl).
#           This is how a WSL2 distro itself sees the GPU, and it is what `auto` picks
#           whenever the Docker daemon runs on a WSL2 kernel.
#
#   Why not just `--gpus all` everywhere: with an older Docker Desktop (20.10) and NVIDIA
#   drivers >= 555 it makes nvidia-smi work but CUDA fail with
#       "Unexpected error from cudaGetDeviceCount() ... Error 500: named symbol not found"
#   The old runtime injects a FIXED LIST of six driver files, which newer drivers outgrew, so
#   the injection is bypassed altogether instead. A current Docker Desktop also works with
#   VREGO_GPU=native.
#
set -euo pipefail

IMAGE="${VREGO_IMAGE:-vrego:latest}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${VREGO_VOLUME_PREFIX:-vrego}"

# Docker Desktop wants Windows paths for bind mounts; `pwd -W` exists only in Git Bash/MSYS.
to_host_path() { (cd "$1" && (pwd -W 2>/dev/null || pwd)); }

REPO="$(to_host_path "$HERE")"
OUTPUTS_DIR="${VREGO_OUTPUTS:-$HERE/outputs}"
mkdir -p "$OUTPUTS_DIR"
OUTPUTS="$(to_host_path "$OUTPUTS_DIR")"

# EgoKit episodes (PICO takes), if given
EPISODE_MOUNT=()
if [ -n "${EGOKIT_EPISODES:-}" ] && [ -d "$EGOKIT_EPISODES" ]; then
  EPISODE_MOUNT=(-v "$(to_host_path "$EGOKIT_EPISODES"):/egokit/episodes:ro")
fi

# Optional directory (Aria takes to import, one-off scripts, logs), exposed at /scratch.
SCRATCH_MOUNT=()
if [ -n "${VREGO_SCRATCH:-}" ]; then
  SCRATCH_MOUNT=(-v "$(to_host_path "$VREGO_SCRATCH"):/scratch")
fi

# data, runs, cache: a named volume each, or the host directory given for it
STORE_MOUNTS=()
for spec in "${PREFIX}_data:/workspace/VREgo/data:${VREGO_DATA_DIR:-}" \
            "${PREFIX}_runs:/workspace/VREgo/runs:${VREGO_RUNS_DIR:-}" \
            "${PREFIX}_cache:/root/.cache:${VREGO_CACHE_DIR:-}"; do
  v="${spec%%:*}"; rest="${spec#*:}"; target="${rest%%:*}"; dir="${rest#*:}"
  if [ -n "$dir" ]; then
    mkdir -p "$dir"
    STORE_MOUNTS+=(-v "$(to_host_path "$dir"):$target")
  else
    docker volume inspect "$v" >/dev/null 2>&1 || docker volume create "$v" >/dev/null
    STORE_MOUNTS+=(-v "$v:$target")
  fi
done

GPU_MODE="${VREGO_GPU:-auto}"
if [ "$GPU_MODE" = "auto" ]; then
  if docker info --format '{{.KernelVersion}}' 2>/dev/null | grep -qi "WSL2"; then
    GPU_MODE=wsl
  else
    GPU_MODE=native
  fi
fi
case "$GPU_MODE" in
  wsl)    GPU_ARGS=(--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro
                    -e LD_LIBRARY_PATH=/usr/lib/wsl/lib) ;;
  native) if [ -n "${VREGO_GPU_DEVICES:-}" ]; then
            GPU_ARGS=(--gpus "\"device=${VREGO_GPU_DEVICES}\"")
          else
            GPU_ARGS=(--gpus all)
          fi ;;
  none)   GPU_ARGS=() ;;
  *)      echo "VREGO_GPU must be auto|wsl|native|none, got '$GPU_MODE'" >&2; exit 2 ;;
esac

TTY=()
if [ -t 0 ] && [ -t 1 ]; then TTY=(-it); fi
NAME=()
if [ -n "${VREGO_NAME:-}" ]; then NAME=(--name "$VREGO_NAME"); fi

if [ $# -eq 0 ]; then set -- bash; fi

# MSYS_NO_PATHCONV: stop Git Bash rewriting the container-side paths (/workspace/...) into
# Windows paths. --shm-size: PyTorch DataLoader workers pass tensors through /dev/shm, and
# Docker's 64 MB default makes them die with "bus error" at num_workers > 0.
MSYS_NO_PATHCONV=1 exec docker run --rm "${TTY[@]}" "${NAME[@]}" \
  "${GPU_ARGS[@]}" \
  --shm-size 16g \
  -v "$REPO:/workspace/VREgo" \
  "${STORE_MOUNTS[@]}" \
  "${EPISODE_MOUNT[@]}" \
  "${SCRATCH_MOUNT[@]}" \
  -v "$OUTPUTS:/outputs" \
  -w /workspace/VREgo \
  -e WANDB_MODE="${WANDB_MODE:-disabled}" \
  "$IMAGE" "$@"
