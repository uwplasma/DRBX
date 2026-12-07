"""Build and advance the fci_nodal MMS case from examples/inputs/fci_nodal_mms.toml.

The same case runs from the command line:

    drbx build examples/inputs/fci_nodal_mms.toml
    drbx run examples/inputs/fci_nodal_mms.toml

Supply the MAKEGRID file named in the deck (or point MAKEGRID_PATH at it) first.
Edit the values below, then run:

    PYTHONPATH=src python examples/stellarator/fci_nodal_mms.py
"""

from pathlib import Path

from drbx.deck import load_deck, run_deck
from drbx.fci_nodal.deck import build

DECK = Path(__file__).resolve().parents[1] / "inputs" / "fci_nodal_mms.toml"
RESOLUTION = 16
OWNERS = 1
MAX_STEPS = 3
CASE_DIR = "../../output/nodal_mms_example"
MAKEGRID_PATH = None
BUILD_CASE = True
RUN_CASE = True

overrides = {
    "fci_nodal": {"resolution": RESOLUTION, "owners": OWNERS, "case_dir": CASE_DIR},
    "mms": {"max_steps": MAX_STEPS},
}
if MAKEGRID_PATH is not None:
    overrides["geometry"] = {"makegrid_path": MAKEGRID_PATH}

if BUILD_CASE:
    _, config = load_deck(DECK, overrides)
    build(config, lambda message: print(message, flush=True))
if RUN_CASE:
    run_deck(DECK, overrides=overrides)
