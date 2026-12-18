"""Run a build, an MMS invocation or a physical run with the requested JAX environment."""
import os
from pathlib import Path
import pickle
import sys
from time import perf_counter


def main():
    start = perf_counter()
    name, directory, reply_fd = sys.argv[1:]
    options, inputs = pickle.load(sys.stdin.buffer)
    directory = Path(directory)
    if name == "build":
        from .pipeline import assemble

        value = assemble(options, directory)
    elif name == "mms_run":
        from ._mms_stages import run
        from ..mms.restart import Paused
        from ._receipts import read_json

        if "checkpoint" in options:
            options["checkpoint"]["started"] = start
        product, _ = run(options, directory, inputs)
        if isinstance(product, Paused):
            value = dict(paused=True, steps=product.steps, time=product.time)
        else:
            value = dict(owner_state=product["owner_state"], **read_json(product["summary"]))
    elif name == "physical_run":
        from ._physical_run import run
        from ._receipts import read_json

        product, _ = run(options, directory, inputs)
        value = dict(owner_state=product["owner_state"], **read_json(product["summary"]))
    else:
        raise ValueError(f"Unknown case operation {name!r}")
    with os.fdopen(int(reply_fd), "wb") as stream:
        pickle.dump(value, stream)


if __name__ == "__main__":
    main()
