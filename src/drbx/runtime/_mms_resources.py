"""Report the MMS worker's placement without changing its data products."""
from contextlib import contextmanager
import os
import sys
from threading import Event, Thread

_PREFIX = "MMS resources "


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
        f"{_PREFIX}{backend} ({selection}), owners={owners}, JAX devices={len(devices)}, "
        f"configured native threads={threads}, {scope}affinity={affinity}. "
        "Override with --set mms.device=... or --set fci_nodal.threads=...",
        file=sys.stderr, flush=True,
    )


@contextmanager
def relay_mms_resources(log):
    """Forward the rank-zero line while the worker output is redirected to logs."""
    finished = Event()

    def relay():
        position = 0
        while True:
            done = finished.is_set()
            try:
                with log.open(encoding="utf-8", errors="replace") as stream:
                    stream.seek(position)
                    while (line := stream.readline()).endswith("\n"):
                        position = stream.tell()
                        if line.startswith(_PREFIX):
                            print(line, end="", file=sys.stderr, flush=True)
                            return
            except FileNotFoundError:
                pass
            if done:
                return
            finished.wait(.1)

    worker = Thread(target=relay, daemon=True)
    worker.start()
    try:
        yield
    finally:
        finished.set()
        worker.join()
