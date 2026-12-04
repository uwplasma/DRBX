"""Data-free contract checks for the opted-in filtered map."""

from dataclasses import replace

import numpy as np
import pytest

from drbx.deck import load_deck
from drbx.fci_nodal.deck import resolve_case_options
from drbx.fci_nodal.evaluators.eta_filtered_field import EtaFilterSpec
from drbx.fci_nodal.evaluators.jax_metric_evaluator import JaxMetricEvaluator
from drbx.fci_nodal.evaluators.map_filter import filter_map_samples, filter_solved_map
from drbx.fci_nodal.evaluators.metric_evaluator import MetricEvaluator

from tests.fci_nodal.test_owner_deck import write_deck


@pytest.mark.parametrize("value", ('"true"', "1", "[]"))
def test_filter_map_option_requires_boolean(tmp_path, value):
    with pytest.raises(ValueError, match="filter_map"):
        load_deck(write_deck(tmp_path, tables=f"filter_map = {value}\n"))


def test_filter_map_is_opt_in(tmp_path):
    deck = write_deck(tmp_path)
    _, config = load_deck(deck)
    default = resolve_case_options(config).metric
    deck.write_text(deck.read_text() + "filter_map = false\n")
    _, config = load_deck(deck)
    assert resolve_case_options(config).metric == default
    assert default.filter_map is False
    deck.write_text(deck.read_text().replace("filter_map = false", "filter_map = true"))
    _, config = load_deck(deck)
    opted_in = resolve_case_options(config).metric
    assert opted_in.filter_map is True
    with pytest.raises(ValueError, match="requires a field filter"):
        replace(opted_in, field_filter=None)


@pytest.mark.parametrize("cutoff", [0, 2, 4])
def test_low_pass_on_periodic_map_channels(cutoff):
    spec = EtaFilterSpec(max_harmonic_per_period=cutoff, nfp=1, samples_per_period=64)
    eta = np.arange(spec.samples_per_period)*spec.period/spec.samples_per_period
    base = np.broadcast_to([3., .4, -.08], (eta.size, 3))
    modes = [(1, .06*np.cos(eta[:, None] + np.array([.1, .4, .7]))),
             (2, .03*np.sin(2*eta[:, None] + np.array([.2, .5, .8]))),
             (4, .01*np.sin(4*eta[:, None] + np.array([.3, .6, .9]))),
             (7, .02*np.cos(7*eta[:, None] + np.array([.1, .6, .3])))]

    def cartesian(channels):
        R, Z, delta = channels.T
        return np.stack((R*np.cos(eta+delta), R*np.sin(eta+delta), Z), axis=-1)

    position = cartesian(base + sum(sample for _, sample in modes))
    expected = cartesian(base + sum(sample for mode, sample in modes if mode <= cutoff))
    np.testing.assert_allclose(filter_map_samples(position, eta, spec), expected, atol=5e-15, rtol=0.)


@pytest.fixture
def tagged_map():
    spec = EtaFilterSpec(max_harmonic_per_period=2, nfp=4, samples_per_period=64)
    u, theta, eta = np.linspace(0, 1, 8), np.arange(8)*np.pi/4, np.arange(8)*spec.period/8
    U, T, E = np.meshgrid(u, theta, eta, indexing="ij")
    R = 3. + U*np.cos(T) + 0.03*np.cos(3*E*spec.nfp)
    X = np.stack((R*np.cos(E), R*np.sin(E), -U*np.sin(T)), axis=-1)
    solved = MetricEvaluator(u, theta, eta, X, nfp=spec.nfp, topology="toroidal",
                             poloidal_modes=1, radial_degree=3, toroidal_modes=3)
    return filter_solved_map(solved, spec)[0], spec


@pytest.mark.parametrize("loader", [MetricEvaluator, JaxMetricEvaluator])
def test_loader_dispatches_only_on_supported_tags(tagged_map, loader):
    metric, spec = tagged_map
    prefix = "map_"
    payload = metric.to_cache_payload(prefix=prefix)
    restored = loader.from_cache_payload(payload, prefix=prefix)
    q = np.array([[.7, .45, .32]])
    np.testing.assert_allclose(restored.position(q), metric.position(q), rtol=2e-14)
    assert max(map(abs, restored.toroidal_modes)) == spec.max_harmonic_per_period
    for tag in (None, "other_construction"):
        invalid = dict(payload)
        invalid.pop("map_plane_construction")
        if tag is not None:
            invalid["map_plane_construction"] = np.asarray(tag)
        with pytest.raises(ValueError, match="exact level-set planes"):
            loader.from_cache_payload(invalid, prefix=prefix)
    with pytest.raises(ValueError, match="cutoff"):
        loader.from_cache_payload(dict(payload, map_map_eta_cutoff=np.asarray(1)), prefix=prefix)


def test_sparse_fourier_zernike_position_and_analytic_jacobian():
    import jax
    import jax.numpy as jnp

    modes, toroidal = (2, 0, -1, 1), (1, 0)
    coefficients = np.zeros((3, len(modes), len(toroidal), 5), dtype=complex)
    # Inadmissible dense slots have no basis function, even if nonzero.
    for i, mode in enumerate(modes):
        for degree in range(5):
            if degree < abs(mode) or (degree - abs(mode)) % 2:
                coefficients[:, i, :, degree] = 7 + 3j
    coefficients[0, 1, 1, 0] = 2.
    coefficients[0, 0, 0, 4] = .3
    coefficients[1, 2, 1, 3] = -.4j
    coefficients[2, 3, 1, 1] = .07j
    period, theta0, eta0 = np.pi/2, .1, .17
    chart = JaxMetricEvaluator(coefficients, modes, toroidal, period, theta0, eta0, 4, modes, toroidal)

    def expected(q):
        u, theta, eta = q
        t = theta - theta0
        radius = 2. + .3*(4*u**4 - 3*u**2)*jnp.cos(2*t + 4*(eta - eta0))
        height = -.4*(3*u**3 - 2*u)*jnp.sin(t)
        phi = eta - .07*u*jnp.sin(t)
        return jnp.array([radius*jnp.cos(phi), radius*jnp.sin(phi), height])

    points = jnp.array([[0., .3, .2], [.45, -.2, 1.1], [1., 2.1, .6]])
    position, jacobian = jax.jit(JaxMetricEvaluator.position_and_jacobian)(chart, points)
    np.testing.assert_allclose(position, jax.vmap(expected)(points), rtol=5e-14, atol=5e-14)
    np.testing.assert_allclose(jacobian, jax.vmap(jax.jacfwd(expected))(points), rtol=5e-14, atol=5e-14)
