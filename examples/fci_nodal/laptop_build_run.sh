#!/bin/bash
# Build the resolution 16 HSX nodal case and run three MMS steps on one machine.
# Run from the repository root with drbx installed in the active environment:
#   bash examples/fci_nodal/laptop_build_run.sh path/to/mgrid.nc [build_devices]
set -euo pipefail
MGRID=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
BUILD_DEVICES=${2:-1}
DECK=examples/inputs/fci_nodal_mms.toml
CASE=$PWD/output/nodal_mms_laptop
SETS=(--set "fci_nodal.case_dir=$CASE" --set "geometry.makegrid_path=$MGRID"
      --set "fci_nodal.build_devices=$BUILD_DEVICES")
drbx inspect "$DECK"
drbx build "$DECK" "${SETS[@]}"
drbx build "$DECK" "${SETS[@]}" --verify-only
drbx run "$DECK" "${SETS[@]}"
ls "$CASE"/mms_run/*/result.json
