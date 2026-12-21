import os
import sys

import pytest

# Before cluster_tools is imported: the Slurm cluster of the tests is local, so its
# results can be polled often.
os.environ.setdefault("CFUT_POLLING_INTERVAL", "0.1")


def pytest_configure() -> None:
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker is None:
        return
    # Under pytest-xdist, every worker gets its own cfut dir, so that tests which
    # check that no output files are left behind don't see the files of jobs
    # from tests running in parallel.
    os.environ["CFUT_DIR"] = f".cfut-{worker}"
    # xdist workers are started with `python -c`, but the cluster executors store
    # the module of sys.argv[0] for unpickling functions from __main__. Use the
    # same entry point as `python -m pytest`.
    sys.argv[0] = os.path.join(os.path.dirname(pytest.__file__), "__main__.py")
