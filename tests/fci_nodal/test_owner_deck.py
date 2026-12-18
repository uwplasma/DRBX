"""Exercise the deck entry points with a small case file."""


from netCDF4 import Dataset
import pytest

from drbx.cli import main
from drbx.deck import load_deck
from drbx.fci_nodal import case
from drbx.fci_nodal import deck as nodal_deck
from drbx.fci_nodal.case.storage import CaseWriter
from drbx.fci_nodal.case.pipeline import settings
from drbx.fci_nodal.case.case import _settings


def write_grid(path, nfp=4, nextcur=1):
    with Dataset(path, "w") as grid:
        grid.createVariable("nfp", "i4")[...] = nfp
        grid.createVariable("nextcur", "i4")[...] = nextcur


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
    write_grid(tmp_path / "grid.nc")
    (tmp_path / "vessel.txt").touch()
    return deck


def test_eta_planes_control_build_and_case_identity(tmp_path):
    deck = write_deck(tmp_path)
    def options(**overrides):
        _, config = load_deck(deck, overrides={"fci_nodal": overrides})
        return nodal_deck.resolve_case_options(config)

    default = options()
    assert default.polygon.planes == 16
    assert settings(options(eta_planes=16)) == settings(default)
    assert "eta_planes" not in settings(default)["polygon"]
    selected = options(eta_planes=32)
    assert selected.metric == default.metric
    assert selected.polygon.resolution == 16
    assert selected.polygon.source_planes == 8
    assert selected.polygon.max_rays == 2 * default.polygon.max_rays
    assert selected.geometry.planes == selected.parallel.eta_planes == selected.perpendicular.n_eta == 32
    assert settings(selected)["polygon"]["eta_planes"] == 32
    assert options(eta_planes=32, owners=8).owner_parts == 8
    assert options(eta_planes=17, symmetry="none").polygon.source_planes == 17

    directory = tmp_path / "case"
    directory.mkdir()
    with CaseWriter(directory / "case.nc", {"scientific_settings": settings(selected)}) as writer:
        writer.write("grid/nfp", selected.geometry.field_periods)
    assert main(["build", str(deck), "--verify-only", "--set", "fci_nodal.eta_planes=32"]) == 0
    for command in (["build", str(deck), "--verify-only"], ["run", str(deck)]):
        with pytest.raises(SystemExit, match="scientific settings differ"):
            main(command)


def test_step_scale_selects_run_and_checkpoint_without_rebuilding(tmp_path, monkeypatch):
    from drbx.fci_nodal.case import case as driver

    deck = write_deck(tmp_path, tables='[mms]\ndevice = "cpu"')
    _, config = load_deck(deck)
    directory = config["fci_nodal"].case_dir
    directory.mkdir()
    metadata = dict(owners=1, scientific_settings=settings(nodal_deck.resolve_case_options(config)))
    with CaseWriter(directory / "case.nc", metadata) as writer:
        writer.write("grid/owner_plane_offsets", [0, 16])

    calls = []
    def execute(stage, options, out, inputs, environment):
        calls.append((out, options["checkpoint"]["options"]["dt_scale"]))
        return {"steps": 3, "time": 0.001}

    monkeypatch.setattr(driver, "_execute", execute)
    assert main(["run", str(deck)]) == 0
    assert main(["run", str(deck), "--set", "mms.dt_scale=0.5"]) == 0
    assert calls[0][0] != calls[1][0]
    assert [scale for _, scale in calls] == [1., .5]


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
    for command in (["build", str(deck), "--verify-only"], ["run", str(deck)]):
        with pytest.raises(SystemExit, match="scientific settings differ"):
            main([*command, "--set", "geometry.polygon_trace_substeps=16"])


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "true"])
@pytest.mark.parametrize("key", ["polygon_trace_substeps", "polygon_trace_batch_size"])
def test_polygon_trace_controls_must_be_positive_integers(tmp_path, key, value):
    deck = write_deck(tmp_path)
    deck.write_text(deck.read_text().replace("[geometry]", f"[geometry]\n{key} = {value}"))
    with pytest.raises(SystemExit, match=key):
        main(["inspect", str(deck)])


@pytest.mark.parametrize("cells", [8, 10, 13])
def test_spline_fit_rejects_cell_counts_the_coarse_fit_cannot_take(tmp_path, cells):
    deck = write_deck(tmp_path)
    deck.write_text(deck.read_text().replace("[geometry]", f"[geometry]\nspline_fit = [0.02, {cells}]"))
    _, config = load_deck(deck)
    with pytest.raises(ValueError, match=f"toroidal cell count must be an even integer of at least 12, got {cells}"):
        nodal_deck.resolve_case_options(config)


def test_spline_fit_accepts_twelve_cells(tmp_path):
    deck = write_deck(tmp_path)
    deck.write_text(deck.read_text().replace("[geometry]", "[geometry]\nspline_fit = [0.02, 12]"))
    _, config = load_deck(deck)
    assert nodal_deck.resolve_case_options(config).metric.spline_fit == (0.02, 12)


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
        return {"steps": 3, "time": 0.001}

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
        ("eta_planes = 3", "", "eta_planes"),
        ("eta_planes = 17", "", "divide into whole copies"),
        ("eta_planes = true", "", "eta_planes"),
        ("eta_planes = 16.5", "", "eta_planes"),
        ("eta_planes = 8\nowners = 3", "", "four eta planes per owner"),
        ("", "[mms]\ndt_scale = 0.0", "dt_scale"),
        ("", "[mms]\ndt_scale = -0.5", "dt_scale"),
        ("", "[mms]\ndt_scale = 1.1", "dt_scale"),
        ("", "[mms]\ndt_scale = true", "dt_scale"),
        ("", "[mms]\ndt_scale = nan", "dt_scale"),
        ("", "[mms]\ndt_scale = inf", "dt_scale"),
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
        ("", '[mms]\ndevice = "gpu"\nlaunch_mode = "per_owner"', "GPU runs require local"),
        ("", '[mms]\ndevice = "gpu"\nlaunch_mode = "scheduler"', "GPU runs require local"),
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


@pytest.mark.parametrize("owner_setting, settings, visible, expected, selection", [
    ("", "", False, {"face_record_chunk": 131072}, "auto, no visible JAX GPU"),
    ("", "face_record_chunk = 65536", False, {"face_record_chunk": 65536}, "auto, no visible JAX GPU"),
    ("", 'device = "cpu"', True, {"face_record_chunk": 131072}, "override"),
    ("", 'device = "gpu"', False, {"device": "gpu"}, "override"),
    ("", 'device = "gpu"\nface_record_chunk = 131072', True,
     {"device": "gpu", "face_record_chunk": 131072}, "override"),
    ("owners = 2", 'device = "gpu"', False, {"device": "gpu"}, "override"),
    ("", "", True, {"device": "gpu"}, "auto, visible JAX GPU"),
    ("owners = 2", "", True, {"face_record_chunk": 131072}, "auto, multiple owners"),
    ("", 'launch_mode = "per_owner"', True, {"face_record_chunk": 131072}, "auto, ranked launch"),
])
def test_deck_forwards_run_settings_and_device_selection(tmp_path, monkeypatch, owner_setting, settings,
                                                        visible, expected, selection):
    deck = write_deck(tmp_path, owner_setting, tables=f"[mms]\n{settings}")
    _, config = load_deck(deck)
    monkeypatch.setattr(nodal_deck, "gpu_visible", lambda: visible)

    def run_mms(directory, options, *, stage_threads, build_options):
        assert {key: options[key] for key in ("face_record_chunk", "device") if key in options} == expected
        assert options["device_selection"] == selection
        return {"steps": 1, "time": .001}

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


@pytest.mark.parametrize("periods, groups", [(1, 1), (4, 2)])
def test_build_rejects_deck_that_disagrees_with_device(tmp_path, monkeypatch, periods, groups):
    deck = write_deck(tmp_path)
    deck.write_text(deck.read_text().replace("field_periods = 4", f"field_periods = {periods}"))
    write_grid(tmp_path / "grid.nc", nextcur=groups)
    monkeypatch.setattr(case, "build_case", lambda *_: pytest.fail("build started"))
    with pytest.raises(SystemExit, match="MAKEGRID file has nfp = 4 and"):
        main(["build", str(deck)])


def test_verify_only_without_a_case(tmp_path):
    with pytest.raises(SystemExit, match="No published case at .*Run drbx build"):
        main(["build", str(write_deck(tmp_path)), "--verify-only"])


def test_deck_forwards_ampere_solve_settings(tmp_path, monkeypatch):
    deck = write_deck(tmp_path, tables='[mms]\nampere_preconditioner = "plane"\nampere_rtol = 1e-12')
    _, config = load_deck(deck)
    seen = {}
    monkeypatch.setattr(case, "run_mms", lambda _, options, **__: seen.update(options) or {"steps": 1, "time": .001})
    nodal_deck.run(config, lambda _: None)
    assert (seen["ampere_preconditioner"], seen["ampere_rtol"]) == ("plane", 1e-12)
