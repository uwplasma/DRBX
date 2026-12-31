"""Pedagogical model-selection guide for DRBX users.

This example is intentionally lightweight. It teaches how to choose between
DRBX model families, dimensions, fluid closures, and boundary-condition
families without launching a heavy validation campaign by default.

The script writes small starter TOML decks, a Markdown guide, and a
machine-readable JSON summary under ``OUTPUT_ROOT`` (relative to the current
working directory), parses those decks with the runtime configuration layer,
prints the decision guide and API discovery commands, and optionally runs the
generated tiny diffusion deck.

For a runnable next step after the tiny diffusion case, use
``drbx run examples/inputs/restartable_diffusion.toml`` to save a restart bundle.

Run from the repository root:

    PYTHONPATH=src python examples/model_selection_guide.py
"""

from __future__ import annotations

import time
from pathlib import Path

from drbx.native import run_input_case
from drbx.runtime.model_guide import (
    print_mapping,
    print_model_selection_guide,
    write_model_selection_artifacts,
)

# ---- PARAMETERS ----
OUTPUT_ROOT = Path("output/model_selection_guide")  # artifact root (cwd-relative)
RUN_TINY_DIFFUSION_SMOKE = False   # set True to actually run the tiny diffusion deck

wall_start = time.perf_counter()
DECK_SUMMARIES = write_model_selection_artifacts(OUTPUT_ROOT)
print(f"wrote starter decks, model_selection_summary.json and model_selection_guide.md under {OUTPUT_ROOT}")
print_model_selection_guide(OUTPUT_ROOT, DECK_SUMMARIES)
if RUN_TINY_DIFFUSION_SMOKE:
    deck_path = OUTPUT_ROOT / "diffusion_start.toml"
    print(f"running the tiny diffusion deck {deck_path} (1 output step)...")
    result = run_input_case(deck_path, case_name="model_selection_diffusion", parity_mode="run", output_steps=1)
    print_mapping(
        "Tiny diffusion smoke result",
        {"time_points": str([float(v) for v in result.time_points]), "variables": str(sorted(result.variables))},
    )
print(f"\ntotal wall time: {time.perf_counter() - wall_start:.2f} s")
