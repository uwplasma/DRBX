"""Fixed spline fit and exact level-set plane settings for the backend metric."""

from types import MappingProxyType


SPLINE_COARSE_FIT = MappingProxyType(dict(h=0.02, nphi=45, maxiter=600))
SPLINE_FIT = MappingProxyType(dict(
    p=5, h=0.01, nphi=90, gauss=3, rho_data=1.02, lam=1.0e-2, pad=0.02,
    atol=1.0e-10, btol=1.0e-10, conlim=1.0e12, maxiter=5000,
    monitor_every=100, monitor_rtol=2.0e-3, monitor_min_iterations=200, monitor_sample=65536,
))
SPLINE_KNOT_SNAP = 0.01
SPLINE_PHI_ORIGIN = 0.0
SPLINE_POLOIDAL_CURRENT = 0.0
BASE_MESH_SHAPE = (64, 64, 64)
FILTERED_MAP_CONSTRUCTION = "eta_filtered_series"
FILTERED_MAP_CUTOFF_KEY = "map_eta_cutoff"
BASE_RADIAL_DEGREE = 17
BASE_POLOIDAL_MODES = 15
BASE_TOROIDAL_MODES = 15
BASE_PROJECTIONS = 3
PHI_NEWTON_ITERATIONS = 8
LEVEL_SET_TOLERANCE = 1.0e-9


def spline_cache_settings(h=SPLINE_FIT["h"], nphi=SPLINE_FIT["nphi"]):
    """Explicit tags and spline fit settings; the defaults reproduce the cold HSX spline case."""
    return dict(eta_representation="spline", plane_construction="exact",
                spline_eta=dict(SPLINE_FIT, h=h, nphi=nphi, coarse=dict(SPLINE_COARSE_FIT, h=2 * h, nphi=nphi // 2)))


def metric_fit_settings(base_fit, spline_fit):
    """Metric cache specification entries for MetricOptions.base_fit and spline_fit."""
    mesh, degree, poloidal, toroidal = base_fit
    return dict(metric_mesh_shape=[mesh] * 3, metric_radial_degree=degree, metric_poloidal_modes=poloidal,
                metric_toroidal_modes=toroidal, eta_projection_iterations=BASE_PROJECTIONS,
                **spline_cache_settings(*spline_fit))
