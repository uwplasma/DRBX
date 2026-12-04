"""Test inputs for the single-file case format."""
import os
from pathlib import Path

import pytest

from drbx.deck import load_deck
from drbx.fci_nodal.deck import resolve_case_options


def reference_deck():
    name = os.environ.get("DRBX_FCI_NODAL_REFERENCE_DECK")
    if not name:
        pytest.skip("Set DRBX_FCI_NODAL_REFERENCE_DECK to the deck for a built N16 case")
    _, config = load_deck(Path(name))
    options = resolve_case_options(config)
    case = config["fci_nodal"].case_dir
    if options.geometry.resolution != 16 or not (case/"case.nc").is_file():
        raise ValueError("The nodal reference deck must select a complete N16 case")
    return case, options
