"""Report the MMS worker's placement without changing its data products."""
import os
import sys

PREFIX = "MMS resources "


def emit_mms_resources(mesh, owners, selection, *, ranked=False):
    devices = tuple(mesh.devices.flat)
    device = devices[0]
    backend = device.platform if device.platform == "cpu" else f"{device.platform}:{device.id}"
    try:
        affinity = f"{len(os.sched_getaffinity(0))} CPUs"
    except (AttributeError, OSError):
        affinity = "unavailable"
    threads = os.environ.get("NPROC", "unknown")
    scope = "rank 0 " if ranked else ""
    print(
        f"{PREFIX}{backend} ({selection}), owners={owners}, JAX devices={len(devices)}, "
        f"configured native threads={threads}, {scope}affinity={affinity}. "
        "Override with --set mms.device=... or --set fci_nodal.threads=...",
        file=sys.stderr, flush=True,
    )
