"""Unit tests for extracted example plotting, rendering, and runtime helpers."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import drbx.geometry
from drbx.geometry import (
    IslandDivertorField,
    build_rotating_ellipse_geometry,
)
from drbx.native import stellarator_turbulence
from drbx.native.stellarator_turbulence import TurbulenceRun
from drbx.runtime import restart_segment_paths, stitch_portable_histories
from drbx.runtime.model_guide import (
    print_model_selection_guide,
    write_model_selection_artifacts,
)
from drbx.validation import publication_plotting
from drbx.validation.publication_plotting import (
    compute_island_divertor_connection_map,
    extract_2d_slice,
    load_or_run_stellarator_turbulence,
    render_rotating_ellipse_3d_movie,
    render_rotating_ellipse_cross_section_movie,
    render_rotating_ellipse_field_lines,
    save_closed_vs_open_turbulence_summary,
    save_island_divertor_figure,
    save_restart_qa_plots,
    trace_island_divertor_poincare,
)


def test_restart_segment_paths_and_stitch_portable_histories(tmp_path: Path) -> None:
    paths = restart_segment_paths("demo", tmp_path)
    assert paths["summary"] == tmp_path / "demo_summary.json"
    assert paths["arrays"] == tmp_path / "demo_arrays.npz"
    assert paths["restart"] == tmp_path / "demo_restart.npz"
    assert paths["log"] == tmp_path / "demo_run_log.json"

    first = {
        "case_name": "demo",
        "time_points": [0.0, 1.0, 2.0],
        "variables": {"Nh": np.ones((3, 4, 4, 1)), "Ph": np.full((3, 4, 4, 1), 2.0)},
    }
    resumed = {
        "case_name": "demo_resumed",
        "time_points": [2.0, 3.0, 4.0],
        "variables": {"Nh": np.full((3, 4, 4, 1), 1.5), "Ph": np.full((3, 4, 4, 1), 2.5)},
    }
    stitched = stitch_portable_histories(first, resumed, case_name="demo_stitched")
    assert stitched["case_name"] == "demo_stitched"
    assert stitched["time_points"] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert stitched["effective_output_points"] == 5
    assert stitched["variables"]["Nh"].shape == (5, 4, 4, 1)
    assert np.allclose(stitched["variables"]["Nh"][2], 1.0)
    assert np.allclose(stitched["variables"]["Nh"][3], 1.5)


def test_stitch_portable_histories_rejects_invalid_seams_and_segments() -> None:
    def _seg(ts: list[float], keys: tuple[str, ...] = ("Nh",)) -> dict[str, object]:
        return {
            "time_points": ts,
            "variables": {k: np.ones((len(ts), 2, 2, 1)) for k in keys},
        }

    # Disjoint segments [0, 1] + [2, 3]
    with pytest.raises(ValueError, match="exact restart seam"):
        stitch_portable_histories(_seg([0.0, 1.0]), _seg([2.0, 3.0]))

    # Overlapping segments [0, 1] + [0.5, 2] and near-seam overlap [0, 1] + [1 - 5e-13, 1, 2]
    with pytest.raises(ValueError, match="exact restart seam"):
        stitch_portable_histories(_seg([0.0, 1.0]), _seg([0.5, 2.0]))
    with pytest.raises(ValueError, match="exact restart seam"):
        stitch_portable_histories(_seg([0.0, 1.0]), _seg([1.0 - 5e-13, 1.0, 2.0]))

    # Mismatched variable keys
    with pytest.raises(ValueError, match="variable keys mismatch"):
        stitch_portable_histories(_seg([0.0, 1.0], ("Nh",)), _seg([1.0, 2.0], ("Nh", "Ph")))

    # Non-increasing / empty / non-finite / mismatched time-axis length
    with pytest.raises(ValueError, match="strictly increasing"):
        stitch_portable_histories(_seg([0.0, 1.0, 1.0]), _seg([1.0, 2.0]))
    with pytest.raises(ValueError, match="nonempty 1-D"):
        stitch_portable_histories(_seg([]), _seg([0.0, 1.0]))
    with pytest.raises(ValueError, match="finite"):
        stitch_portable_histories(_seg([0.0, float("nan")]), _seg([1.0, 2.0]))
    bad_len = {"time_points": [0.0, 1.0], "variables": {"Nh": np.ones((3, 2, 2, 1))}}
    with pytest.raises(ValueError, match="leading axis"):
        stitch_portable_histories(bad_len, _seg([1.0, 2.0]))


def test_model_selection_guide_helpers(tmp_path: Path, capsys) -> None:
    summaries = write_model_selection_artifacts(tmp_path)
    assert len(summaries) == 2
    assert (tmp_path / "diffusion_start.toml").exists()
    assert (tmp_path / "open_field_concept.toml").exists()
    assert (tmp_path / "model_selection_guide.md").exists()
    payload = json.loads((tmp_path / "model_selection_summary.json").read_text(encoding="utf-8"))
    assert len(payload["generated_decks"]) == 2
    assert payload["generated_decks"][0]["components"] == [
        "h:evolve_density",
        "h:evolve_pressure",
        "h:anomalous_diffusion",
    ]
    print_model_selection_guide(tmp_path, summaries)
    out = capsys.readouterr().out
    assert "DRBX Model Selection" in out
    assert "Parsed starter deck metadata" in out


def test_extract_2d_slice_and_save_restart_qa_plots(tmp_path: Path) -> None:
    arr_4d = np.arange(2 * 4 * 5, dtype=np.float64).reshape(2, 4, 5, 1)
    assert extract_2d_slice(arr_4d, 1).shape == (4, 5)
    assert extract_2d_slice(arr_4d[..., 0], 0).shape == (4, 5)
    with pytest.raises(ValueError, match="expected a 2D field"):
        extract_2d_slice(np.zeros((2, 4, 5, 2)), 0)

    times = [0.0, 1.0, 2.0]
    nh = 1.0 + 0.1 * np.arange(3)[:, None, None, None] * np.ones((1, 4, 5, 1))
    payload = {"time_points": times, "variables": {"Nh": nh, "Ph": nh * 1.1}}
    paths = save_restart_qa_plots(
        first_payload=payload,
        resumed_payload=payload,
        uninterrupted_payload=payload,
        stitched_payload=payload,
        images_dir=tmp_path / "images",
        movies_dir=tmp_path / "movies",
        case_name="qa",
        make_movie=True,
        movie_fps=2,
    )
    for key in ("density_snapshots", "restart_consistency", "density_surface", "density_movie"):
        assert paths[key] is not None and paths[key].stat().st_size > 0


def test_stellarator_render_and_cache_helpers(tmp_path: Path, monkeypatch) -> None:
    shape = (6, 8, 8)
    geometry = build_rotating_ellipse_geometry(shape, r0=3.0, x_min=0.2, x_max=1.0, elongation=0.35, n_field_periods=1, iota=0.9)
    n_frames = 4
    density = (1.0 + 0.05 * np.linspace(0.0, 1.0, n_frames)[:, None, None, None] * np.ones((1, *shape))).astype(np.float32)
    omega = np.zeros_like(density)
    times = np.linspace(0.0, 0.03, n_frames)
    content = np.linspace(1.0, 0.95, n_frames)
    flux = np.linspace(0.0, 0.02, n_frames)

    calls = []

    def fake_run(_geometry, **options):
        calls.append(options)
        return TurbulenceRun(density, omega, times, content, flux)

    monkeypatch.setattr(stellarator_turbulence, "run_stellarator_turbulence", fake_run)
    cache = tmp_path / "frames.npz"
    load_or_run_stellarator_turbulence(cache, geometry, steps=1, dt=1e-3, rho_star=1.0)
    loaded = load_or_run_stellarator_turbulence(cache, geometry, steps=1, dt=1e-3, rho_star=1.0)
    assert isinstance(loaded, TurbulenceRun)
    assert loaded.density_frames.shape == (n_frames, *shape)
    assert len(calls) == 1
    load_or_run_stellarator_turbulence(cache, geometry, steps=1, dt=1e-3, rho_star=2.0)
    other = build_rotating_ellipse_geometry(shape, r0=3.0, x_min=0.2, x_max=1.0, elongation=0.35, n_field_periods=1, iota=0.8)
    load_or_run_stellarator_turbulence(cache, other, steps=1, dt=1e-3, rho_star=2.0)
    assert len(calls) == 3

    field_lines_png = render_rotating_ellipse_field_lines(
        tmp_path / "field_lines.png",
        r0=3.0,
        elongation=0.35,
        n_field_periods=1,
        iota=0.9,
        x_max=1.0,
        limiter_radius=0.6,
    )
    assert field_lines_png.stat().st_size > 0

    movie_3d = render_rotating_ellipse_3d_movie(
        loaded,
        geometry,
        tmp_path / "3d.gif",
        r0=3.0,
        elongation=0.35,
        n_field_periods=1,
        x_min=0.2,
        x_max=1.0,
        fine_theta=16,
        fine_zeta=20,
        fps=4,
        dpi=40,
    )
    assert movie_3d.stat().st_size > 0

    movie_xsec = render_rotating_ellipse_cross_section_movie(
        loaded,
        geometry,
        "Test cross-sections",
        tmp_path / "xsec.gif",
        r0=3.0,
        elongation=0.35,
        n_field_periods=1,
        upsample=2,
        fps=4,
        dpi=40,
    )
    assert movie_xsec.stat().st_size > 0

    summary_png = save_closed_vs_open_turbulence_summary(loaded, loaded, tmp_path / "summary.png")
    assert summary_png.stat().st_size > 0


def test_island_divertor_diagnostic_and_figure_helpers(tmp_path: Path) -> None:
    field = IslandDivertorField()
    sections = trace_island_divertor_poincare(field, n_lines=6, transits=4, steps=8, seed=0)
    assert len(sections) == 6
    x_map, theta_map, transits, is_open = compute_island_divertor_connection_map(field, nx=6, ntheta=8, max_transits=4)
    assert x_map.shape == (6,) and theta_map.shape == (8,) and transits.shape == (6, 8) and is_open.shape == (6, 8)

    dummy_run = TurbulenceRun(
        density_frames=np.ones((3, 2, 2, 2), dtype=np.float32),
        omega_frames=np.zeros((3, 2, 2, 2), dtype=np.float32),
        times=np.array([0.0, 0.01, 0.02]),
        particle_content=np.array([1.0, 0.99, 0.98]),
        target_flux=np.array([0.0, 0.01, 0.02]),
    )
    fig_path = save_island_divertor_figure(
        field, sections, x_map, theta_map, transits, is_open, dummy_run, dummy_run, tmp_path / "divertor.png"
    )
    assert fig_path.stat().st_size > 0


@pytest.mark.parametrize("script", ["stellarator_turbulence", "island_divertor"])
def test_stellarator_summaries_save_end_times(tmp_path: Path, monkeypatch, script: str) -> None:
    ones = np.ones((2, 2, 2, 2), dtype=np.float32)
    runs = [TurbulenceRun(ones, ones, np.array([0.0, end]), np.ones(2), np.zeros(2)) for end in (0.04, 0.03)]
    connection = (np.array([0.1, 0.95]), np.zeros(2), np.ones((2, 2)), np.ones((2, 2), dtype=bool))
    for target, name, result in (
        (publication_plotting, "load_or_run_stellarator_turbulence", None),
        (stellarator_turbulence, "run_stellarator_turbulence", None),
        (publication_plotting, "render_rotating_ellipse_cross_section_movie", Path(__file__)),
        (publication_plotting, "save_closed_vs_open_turbulence_summary", "summary.png"),
        (publication_plotting, "trace_island_divertor_poincare", []),
        (publication_plotting, "compute_island_divertor_connection_map", connection),
        (publication_plotting, "save_island_divertor_figure", "figure.png"),
        (drbx.geometry, "build_island_divertor_geometry", None),
    ):
        if result is None and name.endswith("turbulence"):
            monkeypatch.setattr(target, name, lambda *a, _runs=iter(runs), **k: next(_runs))
        else:
            monkeypatch.setattr(target, name, lambda *a, _result=result, **k: _result)
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(Path(__file__).parents[1] / "examples" / "stellarator" / f"{script}.py"))
    summary = json.loads((tmp_path / "output" / script / "summary.json").read_text(encoding="utf-8"))
    assert (summary["closed_end_time"], summary["open_end_time"]) == (0.04, 0.03)
    assert summary["dt_max"] == 2.0e-3 and "dt" not in summary
