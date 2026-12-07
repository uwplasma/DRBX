#!/bin/bash
# Build the resolution 16 HSX nodal case on one node, then run 39 MMS steps on one GPU.
# Submit from the repository root with drbx installed in the active environment:
#   sbatch examples/fci_nodal/slurm_build_run.sh path/to/mgrid.nc [build_devices]
# For a CPU-only node, drop --gpus and the mms.device override.
#SBATCH --job-name=drbx-nodal
#SBATCH --account=ACCOUNT
#SBATCH --partition=PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus=1
#SBATCH --time=00:30:00
set -euo pipefail
MGRID=$(realpath "$1")
WORK=${SCRATCH:-$PWD}/drbx-nodal   # case and caches on scratch, not in the home directory
mkdir -p "$WORK/cache"
export XDG_CACHE_HOME=$WORK/cache PIP_CACHE_DIR=$WORK/cache/pip UV_CACHE_DIR=$WORK/cache/uv
export MPLCONFIGDIR=$WORK/cache/mpl
DECK=examples/inputs/fci_nodal_mms.toml
BUILD_DEVICES=${2:-1}
SETS=(--set "fci_nodal.case_dir=$WORK/case" --set "geometry.makegrid_path=$MGRID"
      --set "fci_nodal.build_devices=$BUILD_DEVICES" --set fci_nodal.threads=16)
srun --gpu-bind=none drbx build "$DECK" "${SETS[@]}"
srun --gpu-bind=none drbx run "$DECK" "${SETS[@]}" --set mms.device=gpu --set mms.max_steps=39
