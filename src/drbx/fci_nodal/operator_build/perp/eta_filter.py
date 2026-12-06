"""Shared column and tabulated forms of the filtered field."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from ...evaluators.eta_filtered_field import (EtaFilteredColumnField, EtaFilterSpec,
                                              EtaFilterTable, JaxEtaFilterTable, JaxMetricView)

#: logical points used by the one-off table-vs-column equivalence check
EQUIVALENCE_POINTS = 256


class EtaFilterArm:
    """The filtered field of one reference: the column-exact form, the (lazily built) table, the arm identity."""

    def __init__(self, reference: Any, spec: EtaFilterSpec, identity: str, table_grid) -> None:
        self.spec = spec
        self.identity = identity
        self.table_grid = table_grid
        self.metric_evaluator = reference.metric_evaluator
        metric_view = self.metric_evaluator
        if metric_view.nfp != spec.nfp:
            # The reference has checked that the filter spans whole periods.
            # Preserve the map evaluation at each requested absolute eta.
            metric_view = SimpleNamespace(period=spec.period, evaluate=metric_view.evaluate)
        self.column_field = EtaFilteredColumnField(metric_view, reference.bfield_evaluator, spec)
        self._table: EtaFilterTable | None = None
        self._jax: JaxEtaFilterTable | None = None
        self.table_check: dict | None = None
        #: metric used to sample the table grid (beyond ``u = 1``, which ``MetricEvaluator`` rejects); ``None``: the JAX
        #: metric of ``reference.metric_evaluator``
        self.table_metric: Any = None
        self._sampler = None

    def build_sampler(self):
        from ...build_mesh import current_mesh
        from ...evaluators.build_coil_field import BuildFieldSampler

        if self._sampler is None:
            self._sampler = BuildFieldSampler(self.metric_evaluator, self.column_field.bfield_evaluator,
                                              current_mesh())
        return self._sampler

    @property
    def eta_filter(self) -> dict:
        return self.spec.as_dict()

    def meta(self) -> dict:
        """The option and identity, as recorded in provenance and in the nodal-metric meta."""
        return {**self.spec.as_dict(), "arm_sha256": self.identity}

    def table(self) -> EtaFilterTable:
        """Construct the shared table once on the build owner."""
        if self._table is None:
            nu, ntheta, u_max = self.table_grid
            from ...build_mesh import current_mesh
            if current_mesh() is None:
                table = EtaFilterTable.from_column_field(self.column_field, nu=nu, ntheta=ntheta, u_max=u_max,
                                                         sample_metric=self._table_metric())
            else:
                from ...evaluators.eta_filtered_field import _U_AXIS
                u = np.maximum(np.linspace(0., u_max, nu), _U_AXIS)
                theta = np.arange(ntheta) * (2 * np.pi / ntheta)
                columns = np.column_stack((np.repeat(u, ntheta), np.tile(theta, nu)))
                coefficients = self.build_sampler().coefficients(columns, self.spec)
                table = EtaFilterTable(coefficients.reshape(nu, ntheta, self.spec.n_coefficients, 3),
                                       self.spec, u_max, metric_evaluator=self.column_field.metric_evaluator)
            rng = np.random.default_rng(20261004)
            points = np.column_stack((rng.uniform(.02, 1., EQUIVALENCE_POINTS),
                                      rng.uniform(0., 2 * np.pi, EQUIVALENCE_POINTS),
                                      rng.uniform(0., 2 * np.pi, EQUIVALENCE_POINTS)))
            self.table_check = table.check_against_columns(self.column_field, points)
            table.meta = dict(arm_sha256=self.identity, equivalence_vs_columns=self.table_check,
                              grid=list(self.table_grid))
            self._table = table
        return self._table

    def _table_metric(self):
        if self.table_metric is None:
            from ...evaluators.jax_metric_evaluator import JaxMetricEvaluator

            self.table_metric = JaxMetricView(JaxMetricEvaluator.from_metric_evaluator(self.metric_evaluator))
        return self.table_metric

    def jax_field(self) -> JaxEtaFilterTable:
        """The JAX twin of the table: the ``logical_field`` of the autodiff curvature."""
        if self._jax is None:
            self._jax = self.table().to_jax()
        return self._jax


def _filtered_metric_batch(reference: Any, arm: EtaFilterArm):
    """``reference._metric_batch`` with the field of ``arm`` (the statements of the original, same keys and dtypes)."""

    def _metric_batch(q):                                      # an instance attribute: called as ``self._metric_batch(q)``
        metric = reference.metric_evaluator.evaluate(q, reject_nonpositive_J=False)
        magnetic = arm.column_field.project_magnetic_field(q, metric)
        J = np.asarray(metric.signed_J, dtype=np.float64)
        gcov = np.asarray(metric.covariant_metric, dtype=np.float64)
        gcontra = np.asarray(metric.contravariant_metric, dtype=np.float64)
        bcontra = np.asarray(magnetic.B_contravariant, dtype=np.float64) / reference.B0
        bmag = np.asarray(magnetic.magnitude, dtype=np.float64) / reference.B0
        bmag = np.maximum(bmag, 1.0e-30)
        bunit = bcontra / bmag[..., None]
        bcov = np.einsum("...ij,...j->...i", gcov, bunit)
        return {"J": J, "gcov": gcov, "gcontra": gcontra, "b": bunit, "bcov": bcov, "B": bmag}

    return _metric_batch
