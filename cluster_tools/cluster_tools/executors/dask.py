import logging
import os
import re
import signal
from collections.abc import Callable, Iterable, Iterator
from concurrent import futures
from concurrent.futures import Future
from functools import partial
from multiprocessing import Queue, get_context
from typing import (
    TYPE_CHECKING,
    Any,
    ParamSpec,
    TypeVar,
    cast,
)
from warnings import warn
from weakref import ReferenceType, ref

from cluster_tools._utils.cfut_options import (
    cfut_options_kwargs,
    execute_and_persist,
    parse_cfut_options,
)
from cluster_tools._utils.warning import enrich_future_with_uncaught_warning
from cluster_tools.output_store import FileOutputStore, OutputStore

if TYPE_CHECKING:
    from distributed import Client

logger = logging.getLogger()


_T = TypeVar("_T")
_P = ParamSpec("_P")
_S = TypeVar("_S")


def _run_in_nanny(
    queue: Queue, __fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
) -> None:
    try:
        __env = cast(dict[str, str], kwargs.pop("__env"))
        for key, value in __env.items():
            os.environ[key] = value

        if "PWD" in os.environ:
            os.chdir(os.environ["PWD"])
        ret = __fn(*args, **kwargs)
        queue.put({"value": ret})
    except Exception as exc:
        queue.put({"exception": exc})


def _run_with_nanny(
    __fn: Callable[_P, _T],
    *args: _P.args,
    **kwargs: _P.kwargs,
) -> _T:
    mp_context = get_context("spawn")
    q = mp_context.Queue()
    p = mp_context.Process(target=_run_in_nanny, args=(q, __fn) + args, kwargs=kwargs)
    p.start()
    p.join()
    ret = q.get(timeout=0.1)
    if "exception" in ret:
        raise ret["exception"]
    else:
        return ret["value"]


def _parse_mem(size: str) -> int:
    units = {"": 1, "K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}
    m = re.match(r"^([\d\.]+)\s*([kmgtKMGT]{0,1})$", str(size).strip())
    assert m is not None, f"Could not parse {size}"
    number, unit = float(m.group(1)), m.group(2).upper()
    assert unit in units
    return int(number * units[unit])


def _handle_kill_through_weakref(
    executor_ref: "ReferenceType[DaskExecutor]",
    existing_sigint_handler: Any,
    signum: int | None,
    frame: Any,
) -> None:
    executor = executor_ref()
    if executor is None:
        return
    executor.handle_kill(existing_sigint_handler, signum, frame)


class DaskExecutor(futures.Executor):
    """
    The `DaskExecutor` allows to run workloads on a dask cluster.

    The executor can be constructed with an existing dask `Client` or
    from a declarative configuration. The address of the dask scheduler
    can be part of the configuration or supplied as environment variable
    `DASK_ADDRESS`.

    There is support for resource-based scheduling. As default, `mem` and
    `cpus-per-task` are supported. To make use of them, the dask workers
    should be started with:
    `python -m dask worker --no-nanny --nthreads 6 tcp://... --resources "mem=1073741824 cpus=8"`
    """

    client: "Client"
    pending_futures: set[Future]
    job_resources: dict[str, Any] | None
    is_shutting_down = False

    def __init__(
        self,
        client: "Client",
        job_resources: dict[str, Any] | None = None,
        output_store: OutputStore | None = None,
    ) -> None:
        try:
            import distributed  # noqa: F401 unused import
        except ModuleNotFoundError:
            logger.error(
                'The distributed Python package for Dask is not installed. cluster_tools does not install this dependency be default. Run `pip install cluster_tools[dask]` or `uv sync --extra "dask"` to install Dask support.'
            )
            exit()

        warn(
            "The Dask executor is deprecated and will be removed in the next major release of cluster_tools.",
            category=DeprecationWarning,
            stacklevel=2,
        )

        self.client = client
        self.pending_futures = set()
        self.job_resources = job_resources
        self.output_store = FileOutputStore() if output_store is None else output_store

        if self.job_resources is not None:
            # `mem` needs to be a number for dask, so we need to parse it
            if "mem" in self.job_resources:
                self.job_resources["mem"] = _parse_mem(self.job_resources["mem"])
            if "cpus-per-task" in self.job_resources:
                self.job_resources["cpus"] = int(
                    self.job_resources.pop("cpus-per-task")
                )

        # Clean up if a SIGINT signal is received. However, do not interfere with the
        # existing signal handler of the process or the
        # shutdown of the main process which sends SIGTERM signals to terminate all
        # child processes.
        existing_sigint_handler = signal.getsignal(signal.SIGINT)
        signal.signal(
            signal.SIGINT,
            partial(_handle_kill_through_weakref, ref(self), existing_sigint_handler),
        )

    @classmethod
    def from_config(
        cls,
        job_resources: dict[str, str],
        output_store: OutputStore | None = None,
        **_kwargs: Any,
    ) -> "DaskExecutor":
        from distributed import Client

        job_resources = job_resources.copy()
        address = job_resources.pop("address", None)
        if address is None:
            address = os.environ.get("DASK_ADDRESS", None)

        client = Client(address=address)
        return cls(client, job_resources=job_resources, output_store=output_store)

    @classmethod
    def as_completed(cls, futures: list[Future[_T]]) -> Iterator[Future[_T]]:
        from distributed import as_completed

        return as_completed(futures)

    def submit(
        self,
        __fn: Callable[_P, _T],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> Future[_T]:
        output_key = parse_cfut_options(kwargs)
        if output_key is not None:
            __fn = cast(
                Callable[_P, _T],
                partial(
                    execute_and_persist,
                    self.output_store,
                    output_key,
                    __fn,
                ),
            )

        __env = os.environ.copy()
        __env["PWD"] = os.getcwd()
        kwargs["__env"] = __env

        # We run the functions in dask as a separate process to not hold the
        # GIL for too long, because dask workers need to be able to communicate
        # with the scheduler regularly.
        __fn = partial(_run_with_nanny, __fn)

        currently_available_workers = self.client.scheduler_info()["workers"]

        def check_resources(
            job_resources: dict[str, float] | None,
            worker_resources: dict[str, float] | None,
        ) -> bool:
            if job_resources is None or len(job_resources) == 0:
                return True
            if worker_resources is None:
                return False
            for key, value in job_resources.items():
                if worker_resources.get(key, 0) < value:
                    return False
            return True

        assert any(
            check_resources(self.job_resources, worker.get("resources"))
            for worker in currently_available_workers.values()
        ), (
            "Requested resources are not available on any currently available worker. "
            + f"Requested resources: {self.job_resources}. Available workers: "
            + str(
                [
                    f"{w['id']} => {w.get('resources', {})}"
                    for w in currently_available_workers.values()
                ]
            )
        )

        # distributed.Future is not a concurrent.futures.Future subclass, but it
        # offers the same interface (result, exception, done, cancel,
        # add_done_callback), which is all callers of this executor rely on.
        fut = cast(
            Future[_T],
            self.client.submit(
                partial(__fn, *args, **kwargs),
                pure=False,
                resources=self.job_resources,
            ),
        )

        self.pending_futures.add(fut)
        fut.add_done_callback(self.pending_futures.remove)

        enrich_future_with_uncaught_warning(fut)
        return fut

    def map_to_futures(
        self,
        fn: Callable[[_S], _T],
        args: Iterable[
            _S
        ],  # TODO change: allow more than one arg per call # noqa FIX002 Line contains TODO
        output_pickle_path_getter: Callable[[_S], os.PathLike] | None = None,
        output_key_getter: Callable[[_S], str] | None = None,
    ) -> list[Future[_T]]:
        futs = [
            self.submit(
                fn,
                arg,
                **cfut_options_kwargs(
                    arg, output_pickle_path_getter, output_key_getter
                ),
            )
            for arg in args
        ]

        return futs

    # pyrefly: ignore[bad-override]
    def map(
        self,
        fn: Callable[[_S], _T],
        iterables: Iterable[_S],
        timeout: float | None = None,
        chunksize: int | None = None,
    ) -> Iterator[_T]:
        if chunksize is None:
            chunksize = 1
        return super().map(fn, iterables, timeout=timeout, chunksize=chunksize)

    def forward_log(self, fut: Future[_T]) -> _T:
        return fut.result()

    def handle_kill(
        self,
        existing_sigint_handler: Any,
        signum: int | None,
        frame: Any,
    ) -> None:
        if self.is_shutting_down:
            return

        self.is_shutting_down = True

        self.client.cancel(list(self.pending_futures))

        if (
            existing_sigint_handler != signal.default_int_handler
            and callable(existing_sigint_handler)  # Could also be signal.SIG_IGN
        ):
            existing_sigint_handler(signum, frame)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:  # noqa: ARG002 Unused method argument: `cancel_futures`
        if wait:
            for fut in list(self.pending_futures):
                fut.result()
            self.client.close(timeout=60 * 60)  # 1 hour
        else:
            self.client.close()
