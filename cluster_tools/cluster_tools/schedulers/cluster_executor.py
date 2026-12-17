import atexit
import copy
import logging
import math
import os
import signal
import sys
import threading
import time
from abc import abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent import futures
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from types import FrameType, TracebackType
from typing import (
    Any,
    Literal,
    ParamSpec,
    TypeVar,
)

from cluster_tools._utils import pickling
from cluster_tools._utils.cfut_options import (
    parse_cfut_options,
    resolve_output_key_getter,
)
from cluster_tools._utils.output_wait_thread import OutputWaitThread
from cluster_tools._utils.reflection import (
    file_path_to_absolute_module,
    get_function_name,
)
from cluster_tools._utils.string_ import random_string
from cluster_tools._utils.tailf import Tail
from cluster_tools._utils.warning import enrich_future_with_uncaught_warning
from cluster_tools.output_store import FileOutputStore, OutputStore

NOT_YET_SUBMITTED_STATE_TYPE = Literal["NOT_YET_SUBMITTED"]
NOT_YET_SUBMITTED_STATE: NOT_YET_SUBMITTED_STATE_TYPE = "NOT_YET_SUBMITTED"

_T = TypeVar("_T")
_P = ParamSpec("_P")
_S = TypeVar("_S")

LOG_FILE_POLLING_INTERVAL_SECONDS = 2
MAX_LOG_FILE_POLLING_DURATION_SECONDS = 120


def join_messages(strings: list[str]) -> str:
    return " ".join(x.strip() for x in strings if x.strip())


class RemoteException(Exception):
    def __init__(self, error: str, job_id: str):
        self.error = error
        self.job_id = job_id

    def __str__(self) -> str:
        return self.error.strip() + f" (job_id={self.job_id})"


class RemoteResourceLimitException(RemoteException):
    def __str__(self) -> str:
        return str(self.job_id) + "\n" + self.error.strip()


class RemoteOutOfMemoryException(RemoteResourceLimitException):
    pass


class RemoteTimeLimitException(RemoteResourceLimitException):
    pass


class ClusterExecutor(futures.Executor):
    """Futures executor for executing jobs on a cluster."""

    _shutdown_hooks: list[Callable[[], None]] = []
    _installed_signal_handler: bool = False
    _installed_atexit_handler: bool = False
    _shutdown_hooks_ran: bool = False
    # We keep a lock to guard critical parts against race conditions when being called from multiple threads
    _state_lock: threading.Lock = threading.Lock()

    def __init__(
        self,
        debug: bool = False,
        keep_logs: bool = True,
        cfut_dir: str | None = None,
        job_resources: dict[str, Any] | None = None,
        job_name: str | None = None,
        additional_setup_lines: list[str] | None = None,
        output_store: OutputStore | None = None,
        **kwargs: Any,
    ):
        """
        `output_store` persists the job outputs and is polled for completion.
        Defaults to a `FileOutputStore` in `cfut_dir`.

        `kwargs` can be the following optional parameters:
            `logging_config`: An object containing a `level` key specifying the desired log level and/or a
                `format` key specifying the desired log format string. Cannot be specified together
                with `logging_setup_fn`.
            `logging_setup_fn`: A function setting up custom logging. The function will be called for
                remotely executed code (slurm, pbs) to re-setup logging. The function will be called with the
                default log file name. If the caller sets up file logging, this log file name should be adapted,
                for example, by adding a .mylog suffix. Cannot be specified together with `logging_config`.
        """
        self.debug = debug
        self.job_resources = job_resources
        self.additional_setup_lines = additional_setup_lines or []
        self.job_name = job_name
        self.cfut_dir = (
            cfut_dir if cfut_dir is not None else os.getenv("CFUT_DIR", ".cfut")
        )
        self.files_to_clean_up: list[str] = []
        self.output_store = (
            FileOutputStore(self.cfut_dir) if output_store is None else output_store
        )
        if (
            isinstance(self.output_store, FileOutputStore)
            and self.output_store.directory is None
        ):
            # Default keys of a FileOutputStore without a directory go to `cfut_dir`.
            # Copy the store, so that the caller's instance is not modified.
            self.output_store = copy.copy(self.output_store)
            self.output_store.directory = Path(self.cfut_dir)

        logging.info(
            f"Instantiating ClusterExecutor. Log files are stored in {self.cfut_dir}"
        )

        # `jobs` maps from job id to (future, workerid, output_key, should_keep_output)
        # In case, job arrays are used: job id and workerid are in the format of
        # `job_id-job_index` and `workerid-job_index`.
        self.jobs: dict[
            str,
            NOT_YET_SUBMITTED_STATE_TYPE | tuple[Future, str, str, bool],
        ] = {}
        self.jobs_lock = threading.Lock()
        self.jobs_empty_cond = threading.Condition(self.jobs_lock)
        self.keep_logs = keep_logs
        self.is_shutting_down = False

        self.wait_thread = OutputWaitThread(self._completion, self)
        self.wait_thread.start()

        os.makedirs(self.cfut_dir, exist_ok=True)

        self._register_shutdown_hook(self.handle_kill)

        self.metadata = {}
        assert not ("logging_config" in kwargs and "logging_setup_fn" in kwargs), (
            "Specify either logging_config OR logging_setup_fn but not both at once"
        )
        if "logging_config" in kwargs:
            self.metadata["logging_config"] = kwargs["logging_config"]
        if "logging_setup_fn" in kwargs:
            self.metadata["logging_setup_fn"] = kwargs["logging_setup_fn"]

    @classmethod
    def as_completed(cls, futs: list[Future[_T]]) -> Iterator[Future[_T]]:
        return futures.as_completed(futs)

    @classmethod
    @abstractmethod
    def executor_key(cls) -> str:
        pass

    @classmethod
    def _ensure_signal_handlers_are_installed(cls) -> None:
        with cls._state_lock:
            if not cls._installed_atexit_handler:
                atexit.register(cls._run_shutdown_hooks)
                cls._installed_atexit_handler = True

        # signal.signal() only works from the main thread. If we're on a worker
        # thread, skip but don't mark as installed — a later main-thread
        # instantiation will still be able to install the handlers.
        if cls._installed_signal_handler:
            return
        if threading.current_thread() is not threading.main_thread():
            logging.warning(
                f"[{cls.__name__}] Cannot install signal handlers because the executor "
                "was instantiated from a non-main thread. Cleanup on SIGTERM will not "
                "work; SIGINT and normal exits are covered via atexit. "
                f"Call {cls.__name__}.install_signal_handlers() from the main thread "
                "at startup to enable full signal handling."
            )
            return

        # Clean up if a SIGINT or SIGTERM signal is received. However, do not
        # interfere with the existing signal handler of the process and execute
        # it afterwards.
        existing_sigint_handler = signal.getsignal(signal.SIGINT)
        signal.signal(
            signal.SIGINT,
            partial(cls._handle_shutdown, existing_sigint_handler),
        )
        existing_sigterm_handler = signal.getsignal(signal.SIGTERM)
        signal.signal(
            signal.SIGTERM,
            partial(cls._handle_shutdown, existing_sigterm_handler),
        )

        cls._installed_signal_handler = True

    @classmethod
    def install_signal_handlers(cls) -> None:
        """Install SIGINT/SIGTERM handlers for cluster job cleanup.

        Must be called from the main thread. Call this once at program startup
        before using ClusterExecutor from worker threads to ensure that
        SIGINT and SIGTERM trigger proper job cancellation and cleanup.
        """
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError(
                f"{cls.__name__}.install_signal_handlers() must be called from the main thread."
            )
        cls._ensure_signal_handlers_are_installed()

    @classmethod
    def _register_shutdown_hook(cls, hook: Callable[[], None]) -> None:
        with cls._state_lock:
            cls._shutdown_hooks.append(hook)
            # New active executors exist; allow hooks to run again if signaled.
            # This handles the case where a previous signal already ran hooks
            # (setting _shutdown_hooks_ran=True) but new executors are now active.
            # IMPORTANT: This should not happen during normal execution!
            # However, it might happen during tests (since multiple tests run in the same process).
            # So we keep it to allow the tests to work and also to make the code more robust against weird edge cases
            # where new shutdown hooks are registered after a first shutdown was already triggered.
            cls._shutdown_hooks_ran = False
        cls._ensure_signal_handlers_are_installed()

    @classmethod
    def _deregister_shutdown_hook(cls, hook: Callable[[], None]) -> None:
        if hook in cls._shutdown_hooks:
            cls._shutdown_hooks.remove(hook)
        else:
            logging.warning(
                "Cannot deregister executors shutdown hook since it's not registered."
            )

    @classmethod
    def _run_shutdown_hooks(cls) -> None:
        # Make sure shutdown hooks run only once
        with cls._state_lock:
            if cls._shutdown_hooks_ran:
                return
            cls._shutdown_hooks_ran = True
            # Copying the list of hooks since hooks might unregister themselves when executed.
            # Without the copy, this would cause the cls._shutdown_hooks list to be modified
            # while we iterate over it which is dangerous!
            hooks = list(cls._shutdown_hooks)
        for hook in hooks:
            try:
                hook()
            except Exception as e:  # noqa: PERF203
                logging.error(f"Error during running shutdown hook {hook}: {e}")

    @classmethod
    def _handle_shutdown(
        cls,
        existing_signal_handler: Callable[[int, FrameType | None], None] | int | None,
        signum: int,
        frame: Any,
    ) -> None:
        logging.critical(
            f"[{cls.__name__}] Caught signal {signal.Signals(signum).name}, starting shutdown hooks"
        )
        cls._run_shutdown_hooks()

        if (
            callable(existing_signal_handler)
            and existing_signal_handler
            not in (
                signal.SIG_DFL,  # For completeness sake (since it's not callable anyways). The system's default signal handler
                signal.SIG_IGN,  # For completeness sake (since it's not callable anyways). The instruction to ignore a signal
                signal.default_int_handler,  # Python's default SIGINT handler
            )
        ):
            existing_signal_handler(signum, frame)

    def handle_kill(self) -> None:
        if self.is_shutting_down:
            return

        self.is_shutting_down = True

        self.wait_thread.stop()
        self.inner_handle_kill()
        self.clean_up()

    @abstractmethod
    def inner_handle_kill(self) -> None:
        pass

    @abstractmethod
    def check_job_state(
        self, job_id_with_index: str
    ) -> Literal["failed", "ignore", "completed"]:
        pass

    def check_job_states(
        self, job_ids_with_index: Sequence[str]
    ) -> dict[str, Literal["failed", "ignore", "completed"]]:
        """Returns the state of several jobs. Executors can override this to query
        the scheduler once for all jobs instead of once per job."""
        return {
            job_id_with_index: self.check_job_state(job_id_with_index)
            for job_id_with_index in job_ids_with_index
        }

    @staticmethod
    @abstractmethod
    def get_current_job_id() -> str:
        pass

    def investigate_failed_job(
        self,
        job_id_with_index: str,  # noqa: ARG002 Unused method argument: `job_id_with_index`
    ) -> tuple[str, type[RemoteException]] | None:
        """
        When a job fails, this method is called to investigate why. If a tuple is returned,
        the containing message (1st element) will be attached to the thrown exception (which will use
        the returned exception type from the 2nd element).
        For example, this method could be used to check for common problems, such as violated
        RAM constraints.
        """
        return None

    def _start(
        self,
        workerid: str,
        job_count: int | None = None,
        job_name: str | None = None,
    ) -> tuple[list[Future[str]], list[tuple[int, int]]]:
        """Start job(s) with the given worker ID and return IDs
        identifying the new job(s). The job should run ``python -m
        cfut.remote <executorkey> <workerid>.
        """

        jobids_futures, job_index_ranges = self.inner_submit(
            f"{self.get_python_executable()} -m cluster_tools.remote {self.executor_key()} {workerid} {self.cfut_dir}",
            job_name=self.job_name if self.job_name is not None else job_name,
            additional_setup_lines=self.additional_setup_lines,
            job_count=job_count,
        )

        # Since not all jobs may be submitted immediately, cluster executors return
        # jobid futures in the inner_submit function. Also, since it may not be allowed
        # to submit all jobs at once, the jobs may be submitted in batches with each batch
        # containing a subset of all jobs identified by a separate jobid. The job_index_ranges
        # array of (start_index, end_index) tuples, indicates which of the job_count
        # jobs were submitted in each batch. start_index is inclusive whereas end_index
        # is not.
        return jobids_futures, job_index_ranges

    @abstractmethod
    def inner_submit(
        self,
        cmdline: str,
        job_name: str | None = None,
        additional_setup_lines: list[str] | None = None,
        job_count: int | None = None,
    ) -> tuple[list[Future[str]], list[tuple[int, int]]]:
        pass

    def _maybe_mark_logs_for_cleanup(self, jobid: str) -> None:
        """Given a job ID as returned by _start, perform any necessary
        cleanup after the job has finished.
        """
        if self.keep_logs:
            return

        log_path = self.format_log_file_path(self.cfut_dir, jobid)
        self.files_to_clean_up.append(log_path)

    @staticmethod
    @abstractmethod
    def format_log_file_name(job_id_with_index: str, suffix: str = ".stdout") -> str:
        pass

    @classmethod
    def format_log_file_path(
        cls, cfut_dir: str, job_id_with_index: str, suffix: str = ".stdout"
    ) -> str:
        return os.path.join(
            cfut_dir, cls.format_log_file_name(job_id_with_index, suffix)
        )

    @classmethod
    @abstractmethod
    def get_job_id_string(self) -> str:
        pass

    @staticmethod
    @abstractmethod
    def get_job_array_index() -> int | None:
        pass

    @staticmethod
    def get_temp_file_path(cfut_dir: str, file_name: str) -> str:
        return os.path.join(cfut_dir, file_name)

    @staticmethod
    def format_infile_name(cfut_dir: str, job_id: str) -> str:
        return os.path.join(cfut_dir, f"cfut.in.{job_id}.pickle")

    def get_python_executable(self) -> str:
        return sys.executable

    def _completion(self, jobid: str, failed_early: bool) -> None:
        """Called whenever a job finishes."""
        with self.jobs_lock:
            job_info = self.jobs.pop(jobid)
            assert job_info != NOT_YET_SUBMITTED_STATE

            fut, workerid, output_key, should_keep_output = job_info

            if not self.jobs:
                self.jobs_empty_cond.notify_all()
        if self.debug:
            logging.debug(f"Job completed: {jobid}")

        # By default, exceptions are wrapped by the RemoteException class.
        # However, this can be customized by investigating the actual error
        # using `investigate_failed_job`.
        wrapping_exception_cls = RemoteException
        read_error: Exception | None = None
        if failed_early:
            # If the job failed, but didn't write the error to an output file,
            # we handle this case separately.
            # Typical reasons could be for this:
            # - because python isn't installed or the cluster_tools couldn't be found
            # - because the job was killed (e.g., by slurm due to RAM limit violations)
            # We don't try to deserialize pickling output, because it won't exist.
            success = False

            opt_reason_and_exception_cls = self.investigate_failed_job(jobid)
            reason = None
            if opt_reason_and_exception_cls is not None:
                reason, wrapping_exception_cls = opt_reason_and_exception_cls

            result = join_messages(
                [
                    "Job submission/execution failed.",
                    reason or "",
                    f"Please look into the log file at {self.format_log_file_path(self.cfut_dir, jobid)}.",
                ]
            )
        else:
            try:
                success, result = pickling.loads(self.output_store.read(output_key))
            except Exception as exc:
                # Report through the future instead of raising into the wait thread,
                # which would leave all other jobs pending.
                success, result, read_error = False, "", exc

        if read_error is None and not should_keep_output and not failed_early:
            # Transient outputs are no checkpoints, so they are removed as soon as
            # the result or the error has been read. A failing clean up must not
            # withhold the result.
            try:
                self.output_store.delete(output_key)
            except Exception as exc:
                logging.warning(
                    f"Could not delete the output of job {jobid} at {output_key}: {exc}. Continuing..."
                )

        if read_error is not None:
            error = RuntimeError(
                f"Could not read the output of job {jobid} at {output_key}."
            )
            error.__cause__ = read_error
            fut.set_exception(error)
        elif success:
            fut.set_result(result)
        else:
            # A failed output at a custom key is kept for inspection. It is stored
            # apart from successful ones, so it cannot serve as a checkpoint.
            fut.set_exception(wrapping_exception_cls(result, jobid))

        # Clean up communication files.

        infile_name = self.format_infile_name(self.cfut_dir, workerid)
        self.files_to_clean_up.append(infile_name)

        self._maybe_mark_logs_for_cleanup(jobid)

    def ensure_not_shutdown(self) -> None:
        if self.is_shutting_down:
            raise RuntimeError(
                "submit() was invoked on a ClusterExecutor instance even though shutdown() or handle_kill() was executed for that instance."
            )

    def create_enriched_future(self) -> Future:
        fut: Future = Future()
        enrich_future_with_uncaught_warning(fut)
        return fut

    def submit(
        self,
        __fn: Callable[_P, _T],
        *args: _P.args,
        **kwargs: _P.kwargs,
    ) -> Future[_T]:
        """
        Submit a job to the pool.
        kwargs may contain __cfut_options (see CFutDict):
        {
            "output_key": str,   # optional
        }
        output_key defines where in the output_store the pickled result is stored.
        Such an output is kept after the job has finished (as a checkpoint).
        """
        fut = self.create_enriched_future()
        workerid = random_string()

        custom_output_key = parse_cfut_options(kwargs)
        should_keep_output = custom_output_key is not None
        output_key = (
            self.output_store.default_key(workerid)
            if custom_output_key is None
            else custom_output_key
        )

        self.ensure_not_shutdown()

        # Start the job.
        serialized_function_info = pickling.dumps(
            ((__fn, self.metadata), args, kwargs, output_key, self.output_store)
        )
        with open(self.format_infile_name(self.cfut_dir, workerid), "wb") as f:
            f.write(serialized_function_info)

        self.store_main_path_to_meta_file(workerid)

        self._delete_stale_output(output_key)

        job_name = get_function_name(__fn)
        jobids_futures, _ = self._start(workerid, job_name=job_name)
        # Only a single job was submitted
        jobid = jobids_futures[0].result()

        if self.debug:
            logging.debug(f"Job submitted: {jobid}")

        # Register the job before waiting for it, since the wait thread may complete
        # it right away and expects the entry to exist.
        with self.jobs_lock:
            self.jobs[jobid] = (fut, workerid, output_key, should_keep_output)

        # pyrefly: ignore[missing-attribute]
        fut.cluster_jobid = jobid

        # Thread will wait for it to finish.
        self.wait_thread.waitFor(output_key, jobid)
        return fut

    def _delete_stale_output(self, output_key: str) -> None:
        if self.output_store.poll([output_key]):
            logging.warning(f"Deleting stale output for key {output_key}...")
            self.output_store.delete(output_key)

    @classmethod
    def get_workerid_with_index(cls, workerid: str, index: int | str) -> str:
        return f"{workerid}_{index}"

    @classmethod
    def get_jobid_with_index(cls, jobid: str | int, index: int) -> str:
        return f"{jobid}_{index}"

    def get_function_and_metadata_pickle_path(self, workerid: str) -> str:
        return self.format_infile_name(
            self.cfut_dir,
            self.get_workerid_with_index(workerid, "function-and-metadata"),
        )

    @staticmethod
    def get_main_meta_path(cfut_dir: str, workerid: str) -> str:
        return os.path.join(cfut_dir, f"cfut.main_path.{workerid}.txt")

    def store_main_path_to_meta_file(self, workerid: str) -> None:
        main_meta_path = self.get_main_meta_path(self.cfut_dir, workerid)
        with open(main_meta_path, "w", encoding="utf-8") as file:
            file.write(file_path_to_absolute_module(sys.argv[0]))
        self.files_to_clean_up.append(main_meta_path)

    def map_to_futures(
        self,
        fn: Callable[[_S], _T],
        args: Iterable[
            _S
        ],  # TODO change: allow more than one arg per call # noqa FIX002 Line contains TODO
        output_pickle_path_getter: Callable[[_S], os.PathLike] | None = None,
        output_key_getter: Callable[[_S], str] | None = None,
    ) -> list[Future[_T]]:
        self.ensure_not_shutdown()
        args = list(args)
        if len(args) == 0:
            return []

        key_getter = resolve_output_key_getter(
            output_pickle_path_getter, output_key_getter
        )
        should_keep_output = key_getter is not None

        futs_with_output_keys = []
        workerid = random_string()

        pickled_function_and_metadata_path = self.get_function_and_metadata_pickle_path(
            workerid
        )
        self.files_to_clean_up.append(pickled_function_and_metadata_path)
        with open(pickled_function_and_metadata_path, "wb") as file:
            pickling.dump((fn, self.metadata), file)
        self.store_main_path_to_meta_file(workerid)

        for index, arg in enumerate(args):
            fut = self.create_enriched_future()
            workerid_with_index = self.get_workerid_with_index(workerid, index)

            output_key = (
                self.output_store.default_key(workerid_with_index)
                if key_getter is None
                else key_getter(arg)
            )
            self._delete_stale_output(output_key)

            serialized_function_info = pickling.dumps(
                (
                    pickled_function_and_metadata_path,
                    [arg],
                    {},
                    output_key,
                    self.output_store,
                )
            )
            infile_name = self.format_infile_name(self.cfut_dir, workerid_with_index)

            with open(infile_name, "wb") as f:
                f.write(serialized_function_info)

            futs_with_output_keys.append((fut, output_key))

        with self.jobs_lock:
            # Use a separate loop to avoid having to acquire the jobs_lock many times
            # or for the full duration of the above loop
            for index in range(len(futs_with_output_keys)):
                workerid_with_index = self.get_workerid_with_index(workerid, index)
                # Register the job in the jobs array, although the jobid is not known yet.
                # Otherwise it might happen that self.jobs becomes empty, but some of the jobs were
                # not even submitted yet.
                self.jobs[workerid_with_index] = NOT_YET_SUBMITTED_STATE

        job_count = len(args)
        job_name = get_function_name(fn)
        jobids_futures, job_index_ranges = self._start(workerid, job_count, job_name)

        number_of_batches = len(jobids_futures)
        for batch_index, (jobid_future, (job_index_start, job_index_end)) in enumerate(
            zip(jobids_futures, job_index_ranges)
        ):
            jobid_future.add_done_callback(
                partial(
                    self.register_jobs,
                    futs_with_output_keys[job_index_start:job_index_end],
                    workerid,
                    should_keep_output,
                    job_index_start,
                    f"{batch_index + 1}/{number_of_batches}",
                )
            )

        return [fut for (fut, _) in futs_with_output_keys]

    def register_jobs(
        self,
        futs_with_output_keys: list[tuple[Future, str]],
        workerid: str,
        should_keep_output: bool,
        job_index_offset: int,
        batch_description: str,
        jobid_future: Future[str],
    ) -> None:
        jobid = jobid_future.result()
        if self.debug:
            logging.debug(
                f"Submitted array job {batch_description} with JobId {jobid} and {len(futs_with_output_keys)} subjobs.",
            )

        for array_index, (fut, output_key) in enumerate(futs_with_output_keys):
            jobid_with_index = self.get_jobid_with_index(jobid, array_index)

            # pyrefly: ignore[missing-attribute]
            fut.cluster_jobid = jobid
            # fut.cluster_jobindex is only used for debugging:
            # pyrefly: ignore[missing-attribute]
            fut.cluster_jobindex = array_index

            job_index = job_index_offset + array_index
            workerid_with_index = self.get_workerid_with_index(workerid, job_index)
            # Remove the pending jobs entry and add the correct one. This has to
            # happen before waiting for the job, since the wait thread may complete
            # it right away and expects the entry to exist.
            with self.jobs_lock:
                del self.jobs[workerid_with_index]
                self.jobs[jobid_with_index] = (
                    fut,
                    workerid_with_index,
                    output_key,
                    should_keep_output,
                )

            # Thread will wait for it to finish.
            self.wait_thread.waitFor(output_key, jobid_with_index)

    # Overwrite the context manager __exit as it doesn't forward the information whether an exception was thrown or not otherwise
    # which may lead to a deadlock if an exception is thrown within a cluster executor with statement, because self.jobs_empty_cond.wait()
    # never succeeds.
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: TracebackType | None,
    ) -> Literal[False]:
        # Don't wait if an exception was thrown
        self.shutdown(wait=exc_type is None)
        return False

    def shutdown(self, wait: bool = True, cancel_futures: bool = True) -> None:
        """Close the pool."""
        if self.is_shutting_down:
            return

        self.is_shutting_down = True
        if not cancel_futures:
            logging.warning(
                "The provided cancel_futures argument is ignored by ClusterExecutor."
            )
        if wait:
            with self.jobs_lock:
                if self.jobs and self.wait_thread.is_alive():
                    self.jobs_empty_cond.wait()
        else:
            self.inner_handle_kill()

        self.wait_thread.stop()
        self.wait_thread.join()

        self.clean_up()

    def clean_up(self) -> None:
        for file_to_clean_up in self.files_to_clean_up:
            try:
                os.unlink(file_to_clean_up)
            except OSError as exc:  # noqa: PERF203 `try`-`except` within a loop incurs performance overhead
                logging.warning(
                    f"Could not delete file during clean up. Path: {file_to_clean_up} Exception: {exc}. Continuing..."
                )
        self.files_to_clean_up = []
        self._deregister_shutdown_hook(self.handle_kill)

    # pyrefly: ignore[bad-override]
    def map(
        self,
        fn: Callable[[_S], _T],
        args: Iterable[Any],
        timeout: float | None = None,
        chunksize: int | None = None,
    ) -> Iterator[_T]:
        if chunksize is not None:
            logging.warning(
                "The provided chunksize argument is ignored by ClusterExecutor."
            )

        start_time = time.time()

        futs = self.map_to_futures(fn, args)

        # Return a separate generator as an iterator to avoid that the
        # map() method itself becomes a generator (due to the usage of yield).
        # If map() was a generator, the submit() calls would be invoked
        # lazily which can lead to a shutdown of the executor before
        # the submit calls are performed.
        def result_generator() -> Iterator[_T]:
            for fut in futs:
                passed_time = time.time() - start_time
                remaining_timeout = None if timeout is None else timeout - passed_time
                yield fut.result(remaining_timeout)

        return result_generator()

    def forward_log(self, fut: Future[_T]) -> _T:
        """
        Takes a future from which the log file is forwarded to the active
        process. This method blocks as long as the future is not done.
        """

        # pyrefly: ignore[missing-attribute]
        log_path = self.format_log_file_path(self.cfut_dir, fut.cluster_jobid)

        # Don't use a logger instance here, since the child process
        # probably already used a logger.
        def log_callback(s: str) -> None:
            # pyrefly: ignore[missing-attribute]
            sys.stdout.write(f"(jid={fut.cluster_jobid}) {s}")

        tailer = Tail(log_path, log_callback)
        fut.add_done_callback(lambda _: tailer.cancel())

        # Wait until the log file exists or the job is completed/cancelled
        log_file_exists = False
        while not (
            (log_file_exists := os.path.exists(log_path)) or tailer.is_cancelled
        ):
            time.sleep(LOG_FILE_POLLING_INTERVAL_SECONDS)

        # The job might be done/cancelled but the log file might still not exist (e.g. slow/inconsistent NFS)
        # In this case, we keep polling but with an upper limit to not run into a deadlock.
        retries = 0
        max_retries = math.ceil(
            MAX_LOG_FILE_POLLING_DURATION_SECONDS / LOG_FILE_POLLING_INTERVAL_SECONDS
        )
        while not log_file_exists and retries < max_retries:
            log_file_exists = os.path.exists(log_path)
            retries += 1
            sys.stdout.write(
                # pyrefly: ignore[missing-attribute]
                f"Job with id {fut.cluster_jobid} is finished but log file couldn't be found at {log_path}. Retrying {retries}/{max_retries}"
            )
            time.sleep(LOG_FILE_POLLING_INTERVAL_SECONDS)
        tailer.follow(LOG_FILE_POLLING_INTERVAL_SECONDS)
        return fut.result()

    @abstractmethod
    def get_pending_tasks(self) -> Iterable[str]:
        pass
