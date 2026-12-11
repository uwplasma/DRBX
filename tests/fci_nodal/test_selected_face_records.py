from types import SimpleNamespace

import jax
import numpy as np
import pytest

from drbx.fci_nodal.build_mesh import build_mesh
from drbx.fci_nodal.case.budget import BuildBudget
from drbx.fci_nodal.evaluators.eta_filtered_field import EtaFilterSpec
from drbx.fci_nodal.geometry_build.indexed import IndexedGeometry, RowBlocks
from drbx.fci_nodal.operator_build.parallel import ParallelBuildOptions, memory
from drbx.fci_nodal.operator_build.parallel.assemble_joint import PeriodicPolygonFaces
from drbx.fci_nodal.operator_build.parallel.weights import build_fit_table
from tests.fci_nodal.support.backend import enable_x64


def _geometry(layout, mesh, symmetry):
    period = layout.symmetry_period_planes
    options = SimpleNamespace(planes=layout.eta_planes, resolution=layout.N, symmetry=symmetry,
                              field_periods=2, field_filter=EtaFilterSpec(nfp=2))
    bulk, polygon = [], []
    for plane in range(period):
        rows = np.zeros((5, 11), np.float64)
        rows[:, 0] = [2, 3, 4, 2, 5]
        rows[:, 1] = [3, 4, 5, 5, 2]
        rows[:, 2:5] = [.35, .5, 1.5]
        rows[:, 5:9] = [.12, .13, .14, .15]
        rows[:, 9] = np.linspace(1.2, 1.8, len(rows)) + plane
        rows[:, 10] = np.linspace(.3, .8, len(rows))
        device = mesh.devices.flat[plane % mesh.size]
        bulk.append(RowBlocks([jax.device_put(rows, device)], 11))
        faces = rows[:2].copy()
        faces[:, 0] += plane * layout.P
        faces[:, 1] += ((plane + 1) % layout.eta_planes) * layout.P
        polygon.append(jax.device_put(faces, device))
    if symmetry == 'nfp':
        context = SimpleNamespace(copies=2, period_angle=np.pi, gu=SimpleNamespace(P=layout.P),
                                  N=layout.eta_planes, NP=period)
        faces = PeriodicPolygonFaces(polygon, context)
    else:
        faces = RowBlocks(polygon, 11)
    return IndexedGeometry(options, layout.P, faces, np.empty((0, 10)), bulk)


@pytest.mark.parametrize('symmetry,constrained', [('nfp', False), ('none', False), ('nfp', True)])
def test_selected_records_follow_canonical_order_across_owners(symmetry, constrained):
    class Budget(BuildBudget):
        declined = False
        attempts = 0
        fail_owner = False

        def require(self, workspace, stage, *, retained=0):
            if self.fail_owner and stage == "Face interpolation stencils":
                raise MemoryError("No room to finish this owner")
            if stage == "Retained interpolation rows":
                self.attempts += 1
                if constrained:
                    self.declined = True
                    raise MemoryError("No room for retained columns")
            super().require(workspace, stage, retained=retained)

    options = ParallelBuildOptions(resolution=16, eta_planes=4, field_periods=2, symmetry=symmetry)
    layout = memory.Layout.from_options(options)
    with enable_x64(), build_mesh(min(2, len(jax.local_devices()))) as mesh:
        geometry = _geometry(layout, mesh, symmetry)
        used, wall_keys, routed, _ = memory._routes(geometry, layout)
        table = build_fit_table(layout, used, wall_keys, options)
        existing, optimized = {}, {}
        budget = Budget(1 << 29)
        for begin, end in [(0, 1), (1, 4)]:
            args = geometry, layout, table, routed[begin:end], begin
            reference = memory._build_records(*args, existing, budget, 0, 5, columns=None)
            if constrained and begin == 1:
                # This owner selects the final source interface, then asks
                # for its periodic images before trying to build stencils.
                prior_keys = set(optimized)
                budget.fail_owner = True
                with pytest.raises(MemoryError, match="finish this owner"):
                    memory._records(*args, optimized, budget, 0, 5)
                assert set(optimized) == prior_keys == {0}
                budget.fail_owner = False
            result = memory._records(*args, optimized, budget, 0, 5)
            np.testing.assert_array_equal(result['face_ids'], reference['face_ids'])
            for key in ('mu', 'ell'):
                np.testing.assert_array_equal(np.concatenate(result[key].chunks), np.concatenate(reference[key].chunks))
            for key in ('L', 'R'):
                windows = zip(result[key].device_windows(), reference[key].device_windows(), strict=True)
                for got, expected in windows:
                    for x, y in zip(got, expected, strict=True):
                        np.testing.assert_array_equal(x, y)
                np.testing.assert_array_equal(np.concatenate(result[key].stencil_owner_chunks),
                                              np.concatenate(reference[key].stencil_owner_chunks))
        assert budget.attempts == (3 if constrained else 2)
        assert budget.declined == constrained


@pytest.mark.parametrize('decline_shared', [False, True])
def test_matrix_and_records_share_only_one_packed_interface(monkeypatch, decline_shared):
    from drbx.fci_nodal.geometry_build import face_bank

    class Budget(BuildBudget):
        def require(self, workspace, stage, *, retained=0):
            if decline_shared and stage == "Shared face interface":
                raise MemoryError("No room for both interface consumers")
            super().require(workspace, stage, retained=retained)

    packed = []
    original_pack = face_bank._pack

    def pack(blocks, count, mesh):
        packed.append(count)
        return original_pack(blocks, count, mesh)

    monkeypatch.setattr(face_bank, '_pack', pack)
    options = ParallelBuildOptions(resolution=16, eta_planes=4, field_periods=2, symmetry='nfp')
    layout = memory.Layout.from_options(options)
    with enable_x64(), build_mesh(min(2, len(jax.local_devices()))) as mesh:
        geometry = _geometry(layout, mesh, 'nfp')
        used, wall_keys, routes, _ = memory._routes(geometry, layout)
        table = build_fit_table(layout, used, wall_keys, options)
        budget = Budget(1 << 29)
        planes = [0, layout.eta_planes]

        def build(selection):
            matrices, mass = memory.face_matrices(geometry, layout, table, routes, planes,
                                                  budget, 0, selection=selection)
            kept = 0 if selection is None else selection.nbytes
            records = memory._records(geometry, layout, table, routes, 0, {}, budget, kept, 5,
                                      selection=selection)
            return matrices, mass, records

        reference, reference_mass, reference_faces = build(None)
        assert len(packed) == 2 * geometry.face_period_planes
        packed.clear()
        selection = memory._InterfaceSelections(layout, budget)
        matrices, mass, faces = build(selection)
        expected_packs = 2 if decline_shared else 1
        assert len(packed) == expected_packs * geometry.face_period_planes
        for got, want in zip(matrices[0], reference[0], strict=True):
            for a, b in zip(got.device_windows(), want.device_windows(), strict=True):
                for x, y in zip(a, b, strict=True):
                    np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(np.concatenate(mass.chunks), np.concatenate(reference_mass.chunks))
        assert len(selection.planes) == (0 if decline_shared else geometry.face_period_planes)
        selection.discard(0, layout.eta_planes)
        assert not selection.planes and selection.nbytes == 0
        np.testing.assert_array_equal(faces['face_ids'], reference_faces['face_ids'])
        for key in ('mu', 'ell'):
            np.testing.assert_array_equal(np.concatenate(faces[key].chunks),
                                          np.concatenate(reference_faces[key].chunks))
        for key in ('L', 'R'):
            for a, b in zip(faces[key].device_windows(), reference_faces[key].device_windows(), strict=True):
                for x, y in zip(a, b, strict=True):
                    np.testing.assert_array_equal(x, y)
