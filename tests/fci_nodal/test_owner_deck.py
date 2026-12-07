"""Exercise the deck entry points with a small case file."""


import json

import pytest

from drbx.cli import main
from drbx.deck import load_deck
from drbx.fci_nodal import case
from drbx.fci_nodal import deck as nodal_deck
from drbx.fci_nodal.case.storage import CaseWriter
from drbx.fci_nodal.case.pipeline import settings
from drbx.fci_nodal.case.case import _settings


def write_deck(tmp_path, owner_setting="", tables=""):
    deck = tmp_path / "case.toml"
    deck.write_text(
        f"""
[model]
backend = "fci_nodal"
[fci_nodal]
case_dir = "case"
resolution = 16
symmetry = "nfp"
field_periods = 4
{owner_setting}
[geometry]
makegrid_path = "grid.nc"
vessel_path = "vessel.txt"
makegrid_currents = [1.0]
rings = 9
resolution = [16, 16, 16]
[field_filter]
max_harmonic_per_period = 3
samples_per_period = 64
table_grid = [257, 256, 1.02]
"""
        + tables,
        encoding="utf-8",
    )
    (tmp_path / "grid.nc").touch()
    (tmp_path / "vessel.txt").touch()
    return deck


def test_polygon_trace_substeps_are_independent_and_bind_the_case(tmp_path):
    deck = write_deck(tmp_path)
    _, config = load_deck(deck)
    default = nodal_deck.resolve_case_options(config)
    assert default.polygon.trace_substeps == 16
    assert default.polygon.trace_batch_size is None
    assert default.geometry.trace_substeps == 64

    deck.write_text(deck.read_text().replace("[geometry]", "[geometry]\npolygon_trace_substeps = 8"))
    _, config = load_deck(deck)
    selected = nodal_deck.resolve_case_options(config)
    assert selected.polygon.trace_substeps == 8
    assert selected.geometry == default.geometry
    assert settings(selected)["polygon"]["trace_substeps"] == 8

    directory = config["fci_nodal"].case_dir
    directory.mkdir()
    with CaseWriter(directory / "case.nc", {"scientific_settings": settings(selected)}) as writer:
        writer.write("grid/nfp", selected.geometry.field_periods)
    assert main(["build", str(deck), "--verify-only"]) == 0
    batch_override = {"geometry": {"polygon_trace_batch_size": 256}}
    _, custom_config = load_deck(deck, overrides=batch_override)
    custom = nodal_deck.resolve_case_options(custom_config)
    assert custom.polygon.trace_batch_size == 256
    assert custom.polygon.numerical_options() == selected.polygon.numerical_options()
    assert settings(custom) == settings(selected)
    assert main(["build", str(deck), "--verify-only", "--set", "geometry.polygon_trace_batch_size=256"]) == 0
    with pytest.raises(SystemExit, match="scientific settings differ"):
        main(["build", str(deck), "--verify-only", "--set", "geometry.polygon_trace_substeps=16"])


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "true"])
@pytest.mark.parametrize("key", ["polygon_trace_substeps", "polygon_trace_batch_size"])
def test_polygon_trace_controls_must_be_positive_integers(tmp_path, key, value):
    deck = write_deck(tmp_path)
    deck.write_text(deck.read_text().replace("[geometry]", f"[geometry]\n{key} = {value}"))
    with pytest.raises(SystemExit, match=key):
        main(["inspect", str(deck)])


@pytest.mark.parametrize(
    "owner_setting, tables, parts, launch, rss, timeout",
    [
        ("", "", 1, "local", None, None),
        ("build_devices = 2", "", 1, "local", None, None),
        ("threads = 4", "", 1, "local", None, None),
        ("owners = 1", "", 1, "local", None, None),
        ("owners = 2", "", 2, "local", None, None),
        (
            "owners = 2", '[mms]\nlaunch_mode = "per_owner"\n'
            "rank_rss_limit_bytes = 1073741824\nrun_timeout_seconds = 120.5",
            2, "per_owner", 1073741824, 120.5,
        ),
        (
            "owners = 2", '[mms]\nlaunch_mode = "scheduler"\n'
            'rank_command = ["task-runner", "-n", "2"]\n'
            'rank_index_env = "TASK_INDEX"\ncollectives_interface = "cpu_net"\n'
            'rank_rss_limit_bytes = 1073741824\nrun_timeout_seconds = 120.5',
            2, "scheduler", 1073741824, 120.5,
        ),
    ],
    ids=("default-owner", "build-devices-are-independent", "different-build-and-run-threads", "one-owner",
         "two-local-owners", "one-process-per-owner", "scheduler"),
)
def test_owner_count_reaches_case_driver(tmp_path, monkeypatch, owner_setting, tables, parts,
                                       launch, rss, timeout):
    deck = write_deck(tmp_path, owner_setting, tables)
    calls = {}

    def build_case(options, directory):
        calls["build"] = options
        assert directory == tmp_path / "case"
        path = directory / "case.nc"
        with CaseWriter(path, {"scientific_settings": settings(options)}) as writer:
            writer.write("grid/nfp", options.geometry.field_periods)
        return path

    def run_mms(directory, options, *, stage_threads, build_options):
        calls["run"] = options
        calls["run_threads"] = stage_threads
        assert directory == tmp_path / "case"
        return {"steps": 3, "time": 0.001, "owner_state": directory / "mms_run/owners"}

    monkeypatch.setattr(case, "build_case", build_case)
    monkeypatch.setattr(case, "run_mms", run_mms)
    assert main(["build", str(deck)]) == 0
    publication = tmp_path / "case/case.nc"
    built_receipt = publication.read_bytes()
    build_threads = 4 if owner_setting == "threads = 4" else 2
    if build_threads == 4:
        deck.write_text(deck.read_text().replace("threads = 4", "threads = 8"))
    assert main(["build", str(deck), "--verify-only"]) == 0
    assert main(["run", str(deck)]) == 0
    assert publication.read_bytes() == built_receipt

    options = calls["build"]
    assert options.build_devices == (2 if owner_setting == "build_devices = 2" else 1)
    assert options.stage_threads == build_threads
    assert calls["run_threads"] == (8 if build_threads == 4 else 2)
    assert options.owners == options.owner_parts == parts
    assert options.parallel.owners == parts
    assert calls["run"]["runtime"] == options.runtime
    assert options.runtime.owner_count == parts
    assert options.runtime.cpu_device_count == parts
    launcher = {
        "launch_mode": launch,
        "rank_rss_limit_bytes": rss,
        "run_timeout_seconds": timeout,
    }
    assert {key: calls["run"][key] for key in launcher} == launcher
    scheduler = {key: value for key, value in calls["run"].items()
                 if key in ("rank_command", "rank_index_env", "collectives_interface")}
    assert scheduler == (dict(rank_command=("task-runner", "-n", "2"),
                              rank_index_env="TASK_INDEX", collectives_interface="cpu_net")
                         if launch == "scheduler" else {})


@pytest.mark.parametrize(
    "owner_setting, tables, error",
    [
        ("owners = 0", "", "owners must be a positive integer"),
        ("threads = 0", "", "threads must be a positive integer"),
        ("threads = -1", "", "threads must be a positive integer"),
        ("threads = true", "", "threads"),
        ("threads = 1.5", "", "threads"),
        ("owners = 5", "", "at least four eta planes per owner"),
        ("build_devices = 0", "", "build_devices"),
        ("build_devices = true", "", "build_devices"),
        ("owners = 2", "[mms]\npartitions = 3", "partitions"),
        ("owners = 2", "[mms]\nhost_cpu_devices = 3", "host_cpu_devices"),
        ("", "[mms]\nface_record_chunk = 0", "face_record_chunk"),
        ("", "[mms]\nface_record_chunk = -1", "face_record_chunk"),
        ("", "[mms]\nface_record_chunk = true", "face_record_chunk"),
        ("", "[mms]\nface_record_chunk = 1.5", "face_record_chunk"),
        ("", '[mms]\ndevice = "tpu"', "device must be"),
        ("", "[mms]\ndevice = true", "device"),
        ("", '[mms]\nampere_preconditioner = "lu"', "ampere_preconditioner"),
        ("", "[mms]\nampere_rtol = 0.0", "ampere_rtol"),
        ("", "[mms]\nrank_rss_limit_bytes = 1024", "require launch_mode"),
        ("", "[mms]\nrun_timeout_seconds = 120", "require launch_mode"),
        ("owners = 2", '[mms]\nlaunch_mode = "scheduler"', "rank_command must"),
        ("owners = 2", '[mms]\ncollectives_interface = "cpu_net"', "require launch_mode"),
        ("owners = 2", '[mms]\nlaunch_mode = "scheduler"\nrank_command = "task-runner"',
         "rank_command must be a list"),
    ],
)
def test_owner_deck_rejects_conflicting_settings(tmp_path, owner_setting, tables, error):
    deck = write_deck(tmp_path, owner_setting, tables)
    with pytest.raises(SystemExit, match=error):
        main(["inspect", str(deck)])


@pytest.mark.parametrize("settings, expected", [
    ("", {"face_record_chunk": 131072, "device": "auto"}),
    ("face_record_chunk = 65536", {"face_record_chunk": 65536, "device": "auto"}),
    ('device = "cpu"', {"face_record_chunk": 131072}),
    ('device = "gpu"', {"face_record_chunk": 131072, "device": "gpu"}),
])
def test_deck_forwards_only_configured_run_settings(tmp_path, monkeypatch, settings, expected):
    deck = write_deck(tmp_path, tables=f"[mms]\n{settings}")
    _, config = load_deck(deck)
    publication = tmp_path / "case/case.nc"
    publication.parent.mkdir(parents=True)
    publication.touch()
    monkeypatch.setattr(nodal_deck, "_check_publication", lambda *_: None)

    def run_mms(directory, options, *, stage_threads, build_options):
        assert {key: options[key] for key in ("face_record_chunk", "device") if key in options} == expected
        return {"steps": 1, "time": .001, "owner_state": directory / "mms_run/owners"}

    monkeypatch.setattr(case, "run_mms", run_mms)
    nodal_deck.run(config, lambda _: None)


@pytest.mark.parametrize("key, value", [
    ("fit_sample_shape", "[8, 9, 8]"),
    ("metric_mesh_shape", "[64, 64, 64]"),
    ("eta_representation", '"spline"'),
    ("plane_construction", '"exact"'),
])
def test_owner_deck_rejects_retired_geometry_key(tmp_path, key, value):
    deck = write_deck(tmp_path)
    source = deck.read_text(encoding="utf-8")
    deck.write_text(source.replace("[field_filter]", f"{key} = {value}\n[field_filter]"),
                    encoding="utf-8")
    expected = rf"unknown \[geometry\] key\(s\): \['{key}'\]"
    with pytest.raises(SystemExit, match=expected):
        main(["inspect", str(deck)])


def test_deck_forwards_ampere_solve_settings(tmp_path, monkeypatch):
    deck = write_deck(tmp_path, tables='[mms]\nampere_preconditioner = "plane"\nampere_rtol = 1e-12')
    _, config = load_deck(deck)
    publication = tmp_path / "case/owner_inputs/receipt.json"
    publication.parent.mkdir(parents=True)
    publication.touch()
    monkeypatch.setattr(nodal_deck, "_check_publication", lambda *_: None)
    seen = {}
    def run_mms(directory, options, **kwargs):
        seen.update(options)
        return {"steps": 1, "time": .001, "owner_state": directory / "mms_run/owners"}

    monkeypatch.setattr(case, "run_mms", run_mms)
    nodal_deck.run(config, lambda _: None)
    assert (seen["ampere_preconditioner"], seen["ampere_rtol"]) == ("plane", 1e-12)


def test_measured_placement_plans_build_and_preserves_published_layout(tmp_path, monkeypatch):
    from dataclasses import replace
    from importlib.metadata import version
    from pathlib import Path

    from drbx.fci_nodal._hashing import sha256_file
    from drbx.fci_nodal import placement
    from drbx.fci_nodal.case import case as driver

    deck = write_deck(tmp_path, "owners = 'auto'", """
[mms]
device = "auto"
launch_mode = "auto"
ampere_preconditioner = "auto"
placement_profile = "placement.json"
max_steps = 8
""")
    _, initial = load_deck(deck)
    geometry = initial["geometry"]
    for path in (geometry.makegrid_path, geometry.vessel_path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(path.name)
    monkeypatch.setattr(placement, "cpu_model", lambda: "Test CPU")
    monkeypatch.setattr(driver, "_local_gpu_models", lambda _: ("Test GPU",) * 4)
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.delenv("XLA_PYTHON_CLIENT_ALLOCATOR", raising=False)
    monkeypatch.delenv("TF_FORCE_UNIFIED_MEMORY", raising=False)
    monkeypatch.delenv("XLA_CLIENT_MEM_FRACTION", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)

    run, mms, field = initial["fci_nodal"], initial["mms"], initial["field_filter"]
    shared = dict(resolution=run.resolution, symmetry=run.symmetry, threads=run.threads,
                  field_periods=run.field_periods, geometry_resolution=list(geometry.resolution),
                  currents=list(geometry.makegrid_currents), rings=geometry.rings,
                  table_grid=list(field.table_grid), filter_map=field.filter_map,
                  samples_per_period=field.samples_per_period, max_harmonic_per_period=field.max_harmonic_per_period,
                  field_profile=mms.field_profile, wall_law=mms.wall_law, capture_static_rhs=False,
                  face_record_chunk=mms.face_record_chunk, ampere_rtol=mms.ampere_rtol,
                  stop_after_first=False, steps=8, setup_seconds=1., maximum_relative_state_difference=1e-14)
    rows = [
        dict(shared, owners=1, device="cpu", launch_mode="local", ampere_preconditioner="shifted",
             first_step_seconds=1., warm_step_seconds=1.),
        dict(shared, owners=4, device="gpu", launch_mode="per_owner", ampere_preconditioner="plane",
             gpu_models=["Test GPU"] * 4, first_step_seconds=3., warm_step_seconds=.1),
        dict(shared, owners=4, device="gpu", launch_mode="local", ampere_preconditioner="shifted",
             gpu_models=["Test GPU"] * 4, first_step_seconds=1., warm_step_seconds=.1, maximum_relative_state_difference=.1),
    ]
    profile = dict(cpu_model="Test CPU", jax_version=version("jax"), runs=rows,
                   sources={"makegrid": sha256_file(geometry.makegrid_path),
                            "vessel": sha256_file(geometry.vessel_path)})
    mms.placement_profile.write_text(json.dumps(profile))

    planned = placement.resolve_placement(initial)
    assert planned["fci_nodal"].owners == 4
    assert planned["mms"].device == "gpu"
    assert planned["mms"].launch_mode == "per_owner"
    assert planned["mms"].ampere_preconditioner == "plane"
    assert nodal_deck.resolve_case_options(initial).owners == 4

    published = placement.resolve_placement(initial, published_owners=1)
    assert published["fci_nodal"].owners == 1
    assert published["mms"].device == "cpu"
    short = placement.resolve_placement({**initial, "mms": replace(mms, max_steps=1)})
    assert short["fci_nodal"].owners == 1
    monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    assert placement.resolve_placement(initial)["mms"].device == "cpu"
    rows[1]["gpu_allocator"] = "platform"
    mms.placement_profile.write_text(json.dumps(profile))
    assert placement.resolve_placement(initial)["mms"].device == "gpu"
    monkeypatch.setenv("TF_FORCE_UNIFIED_MEMORY", "1")
    monkeypatch.setenv("XLA_CLIENT_MEM_FRACTION", "1.15")
    assert placement.resolve_placement(initial)["mms"].device == "cpu"
    rows[1].update(gpu_unified_memory="1", gpu_memory_fraction="1.15")
    mms.placement_profile.write_text(json.dumps(profile))
    assert placement.resolve_placement(initial)["mms"].device == "gpu"
    monkeypatch.setattr(driver, "_local_gpu_models", lambda _: ("Different GPU",) * 4)
    constrained = placement.resolve_placement(initial)
    assert constrained["fci_nodal"].owners == 1
    assert constrained["mms"].ampere_preconditioner == "shifted"
