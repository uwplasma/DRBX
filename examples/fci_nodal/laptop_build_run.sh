#!/bin/bash
# Build the resolution 16 HSX nodal case and run three MMS steps on one machine.
# Run from the repository root with drbx installed in the active environment:
#   bash examples/fci_nodal/laptop_build_run.sh /path/to/mgrid_res2p5cm_180pln.nc [workers]
# Each build worker needs 1-3 GiB; 12 workers built the case in 867 s on a 14-core laptop.
set -euo pipefail
MGRID=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
WORKERS=${2:-8}
DECK=examples/inputs/fci_nodal_mms.toml
CASE=$PWD/output/nodal_mms_laptop
SETS=(--set "fci_nodal.case_dir=$CASE" --set "geometry.makegrid_path=$MGRID"
      --set geometry.workers=$WORKERS --set parallel.workers=$WORKERS)
drbx inspect "$DECK"
drbx build "$DECK" "${SETS[@]}"
drbx build "$DECK" "${SETS[@]}" --verify-only
drbx run "$DECK" "${SETS[@]}"
ls "$CASE"/mms_run/attempt-*/
