"""Catalog, starter decks, and formatting helpers for DRBX model selection."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from textwrap import dedent, indent

from ..config.boutinp import load_bout_input
from .run_config import RunConfiguration


@dataclass(frozen=True)
class ModelFamily:
    """One model family in the user-facing decision tree."""

    name: str
    use_when: str
    equations: tuple[str, ...]
    evolved_quantities: tuple[str, ...]
    dimensions: tuple[str, ...]
    boundary_choices: tuple[str, ...]
    starting_points: tuple[str, ...]
    caution: str


@dataclass(frozen=True)
class DeckSummary:
    """Metadata extracted by DRBX from a generated starter deck."""

    path: str
    nout: int
    timestep: float
    mesh: dict[str, int | None]
    solver_type: str | None
    components: tuple[str, ...]


MODEL_FAMILIES: tuple[ModelFamily, ...] = (
    ModelFamily(
        name="diffusion / scalar reduced transport",
        use_when=(
            "Start here for a fast executable deck, restart/output workflows, "
            "sensitivity studies, or a first cross-field transport prototype."
        ),
        equations=(
            "d_t n = div(D_perp grad n) + S_n",
            "d_t p = div(chi_perp grad p) + S_p, when pressure is evolved",
        ),
        evolved_quantities=("density", "pressure-like scalar"),
        dimensions=("1D radial", "2D slab", "thin 3D smoke tests"),
        boundary_choices=("Neumann/no-flux", "Dirichlet/fixed value", "periodic directions"),
        starting_points=(
            "examples/inputs/restartable_diffusion.toml",
            "examples/restartable_diffusion_tutorial.py",
        ),
        caution="This is not a sheath/recycling SOL model; it is a controlled reduced transport lane.",
    ),
    ModelFamily(
        name="full drift-reduced Braginskii-style open-field SOL",
        use_when=(
            "Use when parallel losses, sheath targets, recycling, density, "
            "pressure, and momentum closures determine the physics question."
        ),
        equations=(
            "d_t n_s + div(Gamma_s) = S_n,s",
            "d_t (n_s V_parallel,s) + div(Gamma_s V_parallel,s) = -grad_parallel p_s + F_s",
            "d_t p_s + div(p_s u_s) + gamma p_s div(u_s) = Q_s",
            "omega = div(C grad_perp phi), on electrostatic/vorticity lanes",
        ),
        evolved_quantities=("species density", "parallel momentum", "pressure", "phi/vorticity closures"),
        dimensions=("1D open-field line", "2D tokamak/open-field", "3D FCI closures where promoted"),
        boundary_choices=("Bohm/sheath targets", "target recycling", "neutral source/sink", "no-flow guards"),
        starting_points=(
            "examples/sol/recycling_sol.py",
            "examples/sol/open_sol_flux_tube.py",
            "docs/physics_models.md",
        ),
        caution=(
            "Use the documented SOL examples for validated sheath, "
            "recycling, and neutral setup rather than inventing ad-hoc deck keys."
        ),
    ),
    ModelFamily(
        name="2D electrostatic drift-wave / blob / vorticity models",
        use_when=(
            "Use when the main question is reduced electrostatic turbulence, "
            "interchange drive, vorticity closure, or a compact benchmark."
        ),
        equations=(
            "d_t n + u_E dot grad n = parallel/current/source terms",
            "d_t omega + u_E dot grad omega = curvature + parallel-current + source terms",
            "u_E = b x grad phi / B",
        ),
        evolved_quantities=("density", "potential", "vorticity", "selected benchmark fields"),
        dimensions=("2D slab", "2D tokamak cross-section", "selected 3D field surfaces"),
        boundary_choices=("periodic", "zero-gradient", "zero-Dirichlet potential/vorticity guards"),
        starting_points=(
            "examples/tokamak/drift_wave_turbulence.py",
            "examples/electromagnetic/alfven_dispersion.py",
        ),
        caution="These are reduced benchmark lanes, not a substitute for full open-field recycling closure.",
    ),
    ModelFamily(
        name="3D geometry / FCI / selected-field workflows",
        use_when=(
            "Use when non-axisymmetric geometry, traced field lines, connection "
            "length, or selected 3D tokamak/stellarator fields are the object of study."
        ),
        equations=(
            "field-aligned derivatives and map exits supply parallel transport geometry",
            "sheath/recycling/neutral closures can be evaluated on open map endpoints",
        ),
        evolved_quantities=("geometry metrics", "selected fields", "FCI diagnostics", "compact reduced histories"),
        dimensions=("3D tokamak", "3D stellarator", "traced field-line coordinates"),
        boundary_choices=("open field-line endpoints", "periodic toroidal/field-line maps", "geometry-driven target masks"),
        starting_points=(
            "examples/geometry-3D/stellarator-fci/geometry_plotting.py",
            "examples/geometry-3D/stellarator-fci/nonlinear_turbulence.py",
            "examples/stellarator/island_divertor.py",
        ),
        caution="Expect higher setup cost; start with release-backed examples before regenerating external geometry.",
    ),
)

DIMENSION_GUIDE: dict[str, str] = {
    "1D": "Use for closure development, parallel/open-field line scans, MMS, and cheap parameter sweeps.",
    "2D": "Use when perpendicular structure, blobs, drift waves, or diverted cross-sections matter.",
    "3D": "Use only when geometry is part of the question; otherwise 2D is cheaper and easier to validate.",
}

FLUID_GUIDE: dict[str, str] = {
    "one-fluid or scalar proxy": (
        "Choose for diffusion tutorials, bulk transport prototypes, and cases "
        "where separate electron/ion dynamics are not the question."
    ),
    "two-fluid / multispecies": (
        "Choose for sheath current balance, electron-ion heat exchange, "
        "separate ion/electron pressure, collisions, reactions, and recycling."
    ),
}

BOUNDARY_GUIDE: dict[str, str] = {
    "diffusion/no-flux": "Use Neumann-style field boundaries for isolated reduced transport tests.",
    "fixed-value": "Use Dirichlet-style boundaries when a benchmark specifies a fixed edge value.",
    "periodic": "Use for homogeneous slab directions or toroidal/poloidal benchmark directions.",
    "sheath": "Use at material targets when Bohm outflow and sheath energy losses are part of the model.",
    "recycling": "Use with sheath targets when target ion flux should return as neutral source.",
    "neutral mixed/diffusion": "Use when neutral density/energy transport and ionization/recombination are active.",
}


def diffusion_starter_deck() -> str:
    """Return a tiny runnable reduced-transport TOML deck."""

    return (
        dedent(
            """
            [time]
            nout = 1
            timestep = 0.25

            [runtime]
            precision = "float64"

            [mesh]
            nx = 8
            ny = 6
            nz = 1
            dx = 0.05
            dy = 0.05
            dz = 1.0
            J = 1

            [solver]
            type = "native"
            mxstep = 100

            [model]
            components = ["h"]

            [species.h]
            type = ["evolve_density", "evolve_pressure", "anomalous_diffusion"]
            AA = 1
            charge = 1
            anomalous_D = 0.2
            thermal_conduction = false

            [fields.Nh]
            function = { expr = "1 + 0.1 * exp(-((x - 0.5)^2) / 0.02)" }
            bndry_all = "neumann"

            [fields.Ph]
            function = { ref = "Nh:function" }
            bndry_all = "neumann"
            """
        ).strip()
        + "\n"
    )


def open_field_concept_deck() -> str:
    """Return a parseable concept deck illustrating multispecies SOL choices."""

    return (
        dedent(
            """
            # Concept deck: parse this to inspect model metadata, then replace it
            # with a validated recycling/neutral campaign deck before production use.
            [time]
            nout = 1
            timestep = 0.05

            [runtime]
            precision = "float64"

            [mesh]
            nx = 8
            ny = 8
            nz = 1
            dx = 0.02
            dy = 0.05
            dz = 1.0
            J = 1

            [solver]
            type = "native"
            mxstep = 100

            [model]
            components = ["d", "e", "n"]

            [species.d]
            type = ["evolve_density", "evolve_pressure", "evolve_momentum", "anomalous_diffusion"]
            AA = 2
            charge = 1
            anomalous_D = 0.1

            [species.e]
            type = ["evolve_density", "evolve_pressure", "evolve_momentum"]
            AA = 5.446e-4
            charge = -1

            [species.n]
            type = ["evolve_density", "evolve_pressure", "neutral_diffusion"]
            AA = 2
            charge = 0

            [fields.Nd]
            function = { expr = "1.0" }
            bndry_all = "neumann"

            [fields.Ne]
            function = { ref = "Nd:function" }
            bndry_all = "neumann"

            [fields.Nn]
            function = { expr = "0.05" }
            bndry_all = "neumann"
            """
        ).strip()
        + "\n"
    )


def validate_deck_summary(path: Path) -> DeckSummary:
    """Parse a TOML deck with DRBX and return its runtime metadata summary."""

    config = load_bout_input(path)
    run_config = RunConfiguration.from_config(config)
    return DeckSummary(
        path=str(path),
        nout=run_config.time.nout,
        timestep=run_config.time.timestep,
        mesh={
            "nx": run_config.mesh.nx,
            "ny": run_config.mesh.ny,
            "nz": run_config.mesh.nz,
        },
        solver_type=run_config.solver.type,
        components=tuple(component.label for component in run_config.components),
    )


def render_model_selection_markdown(deck_summaries: tuple[DeckSummary, ...]) -> str:
    """Render the model-selection decision tree as Markdown."""

    lines = [
        "# DRBX Model Selection Guide",
        "",
        "## Decision Tree",
        "",
        "- Start with diffusion/reduced transport for a runnable scalar prototype.",
        "- Move to 2D drift-wave/blob/vorticity models for electrostatic turbulence questions.",
        "- Move to drift-reduced Braginskii open-field lanes when sheath, recycling, momentum, and pressure closure matter.",
        "- Move to 3D FCI or selected-field workflows only when geometry is the question.",
        "",
        "## Model Families",
        "",
    ]
    for family in MODEL_FAMILIES:
        lines.extend(
            [
                f"### {family.name}",
                "",
                family.use_when,
                "",
                "Equations:",
                *[f"- `{equation}`" for equation in family.equations],
                "",
                f"Evolved quantities: {', '.join(family.evolved_quantities)}.",
                f"Useful dimensions: {', '.join(family.dimensions)}.",
                f"Boundary families: {', '.join(family.boundary_choices)}.",
                f"Caution: {family.caution}",
                "",
                "Starting points:",
                *[f"- `{path}`" for path in family.starting_points],
                "",
            ]
        )

    lines.extend(["## Generated Decks", ""])
    for summary in deck_summaries:
        lines.extend(
            [
                f"- `{summary.path}`",
                f"  Components: {', '.join(summary.components)}",
                f"  Mesh: {summary.mesh['nx']} x {summary.mesh['ny']} x {summary.mesh['nz']}",
            ]
        )
    return "\n".join(lines) + "\n"


def write_model_selection_artifacts(output_root: str | Path) -> tuple[DeckSummary, ...]:
    """Write starter TOML decks, a Markdown guide, and a JSON summary under ``output_root``."""

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    deck_texts = {
        "diffusion_start.toml": diffusion_starter_deck(),
        "open_field_concept.toml": open_field_concept_deck(),
    }
    summaries = []
    for filename, text in deck_texts.items():
        path = root / filename
        path.write_text(text, encoding="utf-8")
        summaries.append(validate_deck_summary(path))

    summary_payload = {
        "model_families": [asdict(family) for family in MODEL_FAMILIES],
        "dimension_guide": DIMENSION_GUIDE,
        "fluid_guide": FLUID_GUIDE,
        "boundary_guide": BOUNDARY_GUIDE,
        "generated_decks": [asdict(summary) for summary in summaries],
    }
    (root / "model_selection_summary.json").write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (root / "model_selection_guide.md").write_text(
        render_model_selection_markdown(tuple(summaries)),
        encoding="utf-8",
    )
    return tuple(summaries)


def print_mapping(title: str, mapping: Mapping[str, str]) -> None:
    """Print a titled key-value section to stdout."""

    print(f"\n{title}")
    print("-" * len(title))
    for key, value in mapping.items():
        print(f"{key}: {value}")


def print_model_selection_guide(output_root: str | Path, deck_summaries: tuple[DeckSummary, ...]) -> None:
    """Print the model-selection decision tree, API discovery commands, and parsed deck metadata."""

    root = Path(output_root)
    print("\nDRBX Model Selection")
    print("======================")
    for family in MODEL_FAMILIES:
        print(f"\n{family.name}")
        print("-" * len(family.name))
        print(family.use_when)
        print("Equations:")
        for equation in family.equations:
            print(f"  {equation}")
        print(f"Start from: {', '.join(family.starting_points)}")
        print(f"Caution: {family.caution}")

    print_mapping("Dimension choice", DIMENSION_GUIDE)
    print_mapping("Fluid closure choice", FLUID_GUIDE)
    print_mapping("Boundary choice", BOUNDARY_GUIDE)

    examples = {
        "inspect a deck": f"drbx inspect {root / 'diffusion_start.toml'}",
        "run a deck": f"drbx run {root / 'diffusion_start.toml'} --verbose",
        "load deck in Python": "config = load_bout_input(path)",
        "inspect runtime metadata": "run_config = RunConfiguration.from_config(config)",
        "run from Python": "result = run_input_case(path, case_name='my_case', parity_mode='run')",
        "discover public native API": 'python -c "import drbx.native as n; print(n.__all__)"',
    }
    print_mapping("API discovery and use", examples)

    if deck_summaries:
        print("\nParsed starter deck metadata")
        print("----------------------------")
        for summary in deck_summaries:
            print(f"{summary.path}")
            print(indent(json.dumps(asdict(summary), indent=2), "  "))
