import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from drbx.fci_nodal.case import fields
from drbx.fci_nodal.operator_build.parallel._ray_journal import RayJournal, _record


def test_previous_trace_requires_a_fresh_build(tmp_path):
    header = {"identity": {"input": "same inputs"}}
    payload = b"fitted evaluator"
    fit = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    path = tmp_path / "calls.journal"
    original = _record(dict(version=2, ray=header, fit=fit)) + payload
    path.write_bytes(original)

    with pytest.raises(ValueError, match="Start a fresh trace"):
        RayJournal.read_fit(tmp_path, "same inputs")
    for replay_only in (False, True):
        with pytest.raises(ValueError, match="Start a fresh trace"):
            RayJournal(tmp_path, header, replay_only, None)
    assert path.read_bytes() == original


def test_journal_authenticates_fit_and_recovers_truncated_call(tmp_path):
    header = {"identity": {"input": "original inputs"}}
    payload = bytes(range(256)) * 64
    pending = tmp_path / "calls.journal.tmp"
    pending.write_bytes(b"interrupted initial checkpoint")
    journal = RayJournal(tmp_path, header, False, None, lambda: payload)
    assert not pending.exists()
    assert RayJournal.read_fit(tmp_path, "original inputs", journal.fit_digest) == payload
    with pytest.raises(ValueError, match="inputs differ"):
        RayJournal.read_fit(tmp_path, "other inputs")
    with pytest.raises(ValueError, match="published case"):
        RayJournal.read_fit(tmp_path, "original inputs", "wrong-case-digest")
    def reject_large_fit(size):
        assert size == len(payload)
        raise MemoryError("fit exceeds budget")

    with pytest.raises(MemoryError, match="fit exceeds budget"):
        RayJournal.read_fit(tmp_path, "original inputs", reserve=reject_large_fit)
    journal.append(0, {"rays": 2})
    with journal.path.open("ab") as stream:
        stream.write(b"partial call")
    checks = []
    resumed = RayJournal(tmp_path, header, False, lambda count, _: checks.append(count))
    assert list(resumed.calls) == [{"rays": 2}]
    assert 0 < checks[0] < len(payload)
    resumed.append(1, {"rays": 3})
    assert list(RayJournal(tmp_path, header, True, None).calls) == [{"rays": 2}, {"rays": 3}]
    with journal.path.open("r+b") as stream:
        stream.readline()
        stream.write(b"!")
    with pytest.raises(ValueError, match="checksum mismatch"):
        RayJournal.read_fit(tmp_path, "original inputs")
    with journal.path.open("r+b") as stream:
        stream.readline()
        stream.truncate(stream.tell() + 10)
    with pytest.raises(ValueError, match="Incomplete .* fitted evaluator"):
        RayJournal.read_fit(tmp_path, "original inputs")


def test_field_checkpoint_keeps_exact_prefiltered_coefficients(monkeypatch):
    values = np.arange(60, dtype=np.float64).reshape(5, 4, 1, 3)
    spec = fields.EtaFilterSpec(nfp=1, max_harmonic_per_period=0, samples_per_period=4)
    coefs = np.arange(84, dtype=np.float64).reshape(7, 4, 3) / 7.
    table = fields.EtaFilterTable(values, spec, 1.02, prefiltered=coefs)
    metric = SimpleNamespace(to_cache_payload=lambda prefix: {prefix + "knots": np.array([1., 2.])})
    payload = fields.pack_fields(SimpleNamespace(metric=metric, table=table, reference_field=2.5))

    def load_metric(data, *, prefix):
        np.testing.assert_array_equal(data[prefix + "knots"], [1., 2.])
        return metric

    raw = object()
    monkeypatch.setattr(fields.MetricEvaluator, "from_cache_payload", load_metric)
    monkeypatch.setattr(fields, "bfield_evaluator_from_makegrid", lambda *args, **kwargs: raw)
    monkeypatch.setattr(fields, "_bind_fields", lambda options, identity, m, field, b0, fitted: (m, field, b0, fitted))
    options = SimpleNamespace(field_filter=spec, table_grid=(5, 4, 1.02), makegrid_path="fixture",
                              makegrid_currents=None, bfield_toroidal="spline")
    recovered_metric, recovered_field, b0, fitted = fields.restore_fields(options, "id", payload)
    assert recovered_metric is metric and recovered_field is raw and b0 == 2.5
    assert fitted.spec == spec and fitted.u_max == 1.02
    assert fitted.values.tobytes() == values.tobytes()
    assert fitted._coef.tobytes() == coefs.tobytes()
    options.table_grid = (6, 4, 1.02)
    with pytest.raises(ValueError, match="requested field settings"):
        fields.restore_fields(options, "id", payload)
