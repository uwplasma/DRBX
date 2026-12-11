# FCI nodal test layers

Run `pytest -m fast tests/fci_nodal` for data-free checks. The resolution 16 integration profiles carry the `slow` marker.
Run `pytest -m synthetic_case tests/fci_nodal` for a cold build and manufactured
solution on an analytic device that needs no external files.

Set `DRBX_FCI_NODAL_REFERENCE_DECK` to a deck with its original device inputs, a published `case.nc`, and the tracing checkpoints in its case directory. Run `pytest -m pinned_case tests/fci_nodal` for one-step wall-law checks and the local versus distributed owner comparison. Run `pytest -m rebuild_case tests/fci_nodal` to compare a fresh build's content identity and verify its output file set.
