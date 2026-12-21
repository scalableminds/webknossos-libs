import argparse
import calendar
import functools
import json
import logging
import mimetypes
import os
import re
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import AbstractContextManager, nullcontext
from datetime import UTC, datetime
from inspect import getframeinfo, stack
from multiprocessing import cpu_count
from multiprocessing.pool import ThreadPool
from os import PathLike
from pathlib import PurePosixPath, PureWindowsPath
from shutil import copyfileobj, move
from threading import Thread, current_thread, main_thread
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    TypeGuard,
    TypeVar,
)
from urllib.parse import urlparse

import aiohttp
import httpx
import numpy as np
import rich
from cluster_tools import Executor, get_executor
from packaging.version import InvalidVersion, Version
from rich.progress import Progress
from upath import UPath
from upath.implementations.local import PosixUPath, WindowsUPath

if TYPE_CHECKING:
    from webknossos.geometry import Vec3IntLike

logger = logging.getLogger(__name__)

times: dict[str, float] = {}

ReturnType = TypeVar("ReturnType")


def _is_exception_retryable(exception: Exception) -> bool:
    # The cause may name the S3 error (e.g. InternalError) that the message lacks.
    exception_str_lower = f"{exception} {exception.__cause__ or ''}".lower()
    if (
        "too many requests" in exception_str_lower
        or "gateway" in exception_str_lower
        or "unavailable" in exception_str_lower
        or "unknown error" in exception_str_lower
        or "internalerror" in exception_str_lower
        or "we encountered an internal error" in exception_str_lower
    ):
        return True
    return False


DEFAULT_NUM_RETRIES = (
    int(os.environ["DEFAULT_NUM_RETRIES"])
    if "DEFAULT_NUM_RETRIES" in os.environ
    else 20
)
DEFAULT_BACKOFF_FACTOR = (
    float(os.environ["DEFAULT_BACKOFF_FACTOR"])
    if "DEFAULT_BACKOFF_FACTOR" in os.environ
    else 1.75
)


def call_with_retries(
    fn: Callable[[], ReturnType],
    num_retries: int = DEFAULT_NUM_RETRIES,
    description: str = "",
    backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
) -> ReturnType:
    """Call a function, retrying up to `num_retries` times on common retryable (network) exceptions. Useful for retrying requests or network io."""
    last_exception = None
    for current_retry_number in range(num_retries):
        try:
            return fn()
        except Exception as e:  # noqa: PERF203 # allow try except in loop
            last_exception = e
            # We only sleep and retry if it was not the last attempt and the exception is retryable and.
            if current_retry_number < num_retries - 1 and _is_exception_retryable(e):
                logger.warning(
                    f"{description} attempt {current_retry_number + 1}/{num_retries} failed, retrying..."
                    f"Error was: {e}"
                )
                # We introduce some randomness to avoid multiple processes retrying at the same time
                random_factor = np.random.uniform(0.66, 1.5)
                time.sleep((backoff_factor**current_retry_number) * random_factor)
            else:
                break
    # If the last attempt fails, we log the error and raise it.
    # This is important to avoid silent failures.
    if current_retry_number > 0:
        logger.error(f"{description} failed after {current_retry_number + 1} attempts.")
    assert last_exception is not None, "last_exception should never be None here"
    raise last_exception


def time_start(identifier: str) -> None:
    times[identifier] = time.time()
    logger.debug(f"{identifier} started")


def time_stop(identifier: str) -> None:
    _time = times.pop(identifier)
    logger.debug(f"{identifier} took {time.time() - _time:.8f}s")


def wrap_executor(executor: Executor | None = None) -> AbstractContextManager[Executor]:
    if executor is not None:
        return nullcontext(enter_result=executor)
    return get_executor("multiprocessing", max_workers=cpu_count())


def get_executor_for_args(
    args: argparse.Namespace | None,
    executor: Executor | None = None,
) -> AbstractContextManager[Executor]:
    warn_deprecated("get_executor_for_args", "cluster_tools.get_executor")
    if executor is not None:
        return nullcontext(enter_result=executor)

    if args is None:
        # For backwards compatibility with code from other packages
        # we allow args to be None. In this case we are defaulting
        # to these values:
        jobs = cpu_count()
        executor = get_executor("multiprocessing", max_workers=jobs)
        logger.info(f"Using pool of {jobs} workers.")
    elif args.distribution_strategy == "multiprocessing":
        # Also accept "processes" instead of job to be compatible with segmentation-tools.
        # In the long run, the args should be unified and provided by the clustertools.
        if "jobs" in args:
            jobs = args.jobs
        elif "processes" in args:
            jobs = args.processes
        else:
            jobs = cpu_count()

        executor = get_executor("multiprocessing", max_workers=jobs)
        logger.info(f"Using pool of {jobs} workers.")
    elif args.distribution_strategy in ("slurm", "kubernetes"):
        if args.job_resources is None:
            resources_example = (
                '{"mem": "1G"}'
                if args.distribution_strategy == "slurm"
                else '{"memory": "1G"}'
            )
            raise argparse.ArgumentTypeError(
                f"Job resources (--job-resources) has to be provided when using {args.distribution_strategy} as distribution strategy. Example: --job-resources='{resources_example}'"
            )

        executor = get_executor(
            args.distribution_strategy,
            debug=True,
            keep_logs=True,
            job_resources=json.loads(args.job_resources),
        )
        logger.info(f"Using {args.distribution_strategy} cluster.")
    elif args.distribution_strategy == "sequential":
        executor = get_executor(
            args.distribution_strategy,
            debug=True,
            keep_logs=True,
        )
    else:
        raise ValueError(f"Unknown distribution strategy: {args.distribution_strategy}")

    return executor


F = Callable[..., Any]


def named_partial(func: F, *args: Any, **kwargs: Any) -> F:
    # Propagate __name__ and __doc__ attributes to partial function
    partial_func = functools.partial(func, *args, **kwargs)
    functools.update_wrapper(partial_func, func)
    if hasattr(func, "__annotations__"):
        # Generic types cannot be pickled in Python <= 3.6, see https://github.com/python/typing/issues/511
        partial_func.__annotations__ = {}
    # Python 3.14 wraps the lazily evaluated annotations in a function that cannot be pickled either.
    partial_func.__dict__.pop("__annotate__", None)
    return partial_func


def infer_metadata_type(value: str | int | float | Sequence[str]) -> str:
    if isinstance(value, str):
        return "string"
    if isinstance(value, Sequence):
        for i in value:
            if not isinstance(i, str):
                raise ValueError(
                    f"In lists only str type is allowed, got: {type(value)}"
                )
        if all(isinstance(i, str) for i in value):
            return "string[]"
        raise ValueError(f"Unsupported metadata type: {type(value)}")
    if isinstance(value, int | float):
        return "number"
    raise ValueError(f"Unsupported metadata type: {type(value)}")


def parse_metadata_value(
    value: str | list[str], ts_type: str
) -> str | int | float | Sequence[str]:
    if ts_type == "string[]":
        return list(str(v) for v in value)
    elif ts_type == "number":
        assert not isinstance(value, list)
        try:
            return int(value)
        except ValueError:
            return float(value)
    elif ts_type == "string":
        return str(value)
    else:
        raise ValueError(f"Unknown metadata type {ts_type}")


def wait_and_ensure_success(
    futures: list[Future],
    executor: Executor,
    progress_desc: str | None = None,
) -> list[Any]:
    """Waits for all futures to complete and raises an exception
    as soon as a future resolves with an error."""

    results = []
    if progress_desc is None:
        for fut in executor.as_completed(futures):
            results.append(fut.result())  #  noqa: PERF401 Use a list comprehension to create a transformed list
    else:
        with get_rich_progress() as progress:
            task = progress.add_task(progress_desc, total=len(futures))
            for fut in executor.as_completed(futures):
                results.append(fut.result())
                progress.update(task, advance=1)
    return results


def snake_to_camel_case(snake_case_name: str) -> str:
    parts = snake_case_name.split("_")
    return parts[0] + "".join(part.title() for part in parts[1:])


def get_chunks(arr: list[Any], chunk_size: int) -> Iterable[list[Any]]:
    for i in range(0, len(arr), chunk_size):
        yield arr[i : i + chunk_size]


def time_since_epoch_in_ms() -> int:
    d = datetime.now(UTC)
    unixtime = calendar.timegm(d.utctimetuple())
    return unixtime * 1000


def setup_warnings() -> None:
    warnings.filterwarnings("default", category=DeprecationWarning, module="webknossos")


def add_verbose_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--verbose", help="Verbose output", dest="verbose", action="store_true"
    )

    parser.set_defaults(verbose=False)


def is_rich_progress_disabled() -> bool:
    """rich live displays are process-global and not thread-safe: only one may be
    active per console (a second one raises `rich.errors.LiveError`) and they
    redirect `sys.stdout`. Therefore, progress bars are only rendered from the
    main thread."""
    return current_thread() is not main_thread()


def get_rich_progress() -> Progress:
    return Progress(
        "[progress.description]{task.description:<20}",
        rich.progress.BarColumn(),
        "[progress.percentage]{task.percentage:>3.0f}%",
        rich.progress.TimeElapsedColumn(),
        "|",
        rich.progress.TimeRemainingColumn(),
        disable=is_rich_progress_disabled(),
    )


def warn_deprecated(deprecated_item: str, alternative_item: str) -> None:
    caller = getframeinfo(stack()[2][0])
    warnings.warn(
        f"[DEPRECATION] `{deprecated_item}` is deprecated, please use `{alternative_item}` instead (see {caller.filename}:{caller.lineno})",
        DeprecationWarning,
        stacklevel=2,
    )


def count_defined_values(values: Iterable[Any | None]) -> int:
    return sum(i is not None for i in values)


def is_fs_path(
    path: UPath,
) -> TypeGuard[PosixUPath | WindowsUPath]:
    return isinstance(path, PosixUPath | WindowsUPath)


def escapes_target_dir(relative_name: str) -> bool:
    """Whether a relative path would resolve outside of the directory it is joined to."""
    return (
        ".." in re.split(r"[/\\]", relative_name)
        or PurePosixPath(relative_name).is_absolute()
        or PureWindowsPath(relative_name).anchor != ""
    )


def is_remote_path(path: UPath) -> bool:
    return isinstance(path, UPath) and not is_fs_path(path)


def cheap_resolve(path: UPath) -> UPath:
    from upath.implementations.http import HTTPPath

    if isinstance(path, HTTPPath):
        return path.resolve(follow_redirects=False, strict=False)
    if is_fs_path(path):
        return _resolve_local_path(path)
    return path.resolve()


def _resolve_local_path(path: UPath, _seen: frozenset[str] = frozenset()) -> UPath:
    r"""Resolves a local filesystem path, following real symlinks, without
    invoking OS-level path canonicalization. `Path.resolve()` on Windows uses
    `GetFinalPathNameByHandle`, which conflates symlink/junction resolution
    with canonicalizing mapped/substituted drive letters into UNC form
    (`\\server\share\...`), which TensorStore's local file driver rejects.
    Walking the path one component at a time and only touching the filesystem
    to follow actual symlinks avoids that conversion, since a mapped drive
    letter is a drive-mapping-table entry, not something a component-wise
    symlink check ever queries.
    """
    abs_path = path.with_segments(os.path.abspath(str(path)))
    resolved = abs_path.with_segments(abs_path.parts[0])
    for part in abs_path.parts[1:]:
        candidate = resolved / part
        if candidate.is_symlink():
            key = str(candidate)
            if key in _seen:
                raise OSError(f"Symlink loop detected while resolving {path!r}")
            target = candidate.readlink()
            target = target.with_segments(_strip_extended_path_prefix(str(target)))
            if not target.is_absolute():
                target = resolved / target
            resolved = _resolve_local_path(target, _seen | {key})
        else:
            resolved = candidate
    return resolved


def _strip_extended_path_prefix(path_str: str) -> str:
    """Strips a Windows extended-length path prefix (`\\\\?\\` / `\\\\?\\UNC\\`).
    `Path.readlink()` on Windows can return an absolute symlink target in this
    form even for a plain drive-letter target; stripping it here keeps
    `_resolve_local_path`'s output consistent with the pre-existing
    (non-extended-prefix) path style used elsewhere in this codebase.
    """
    if path_str.startswith("\\\\?\\UNC\\"):
        return "\\\\" + path_str[len("\\\\?\\UNC\\") :]
    if path_str.startswith("\\\\?\\"):
        return path_str[len("\\\\?\\") :]
    return path_str


def is_writable_path(path: UPath) -> bool:
    from upath.implementations.http import HTTPPath

    # cannot write to http paths
    return not isinstance(path, HTTPPath)


def strip_trailing_slash(path: UPath) -> UPath:
    path_parts = path.parts
    if len(path_parts) > 1 and path_parts[-1] == "":
        path_parts = path_parts[:-1]
    return path.with_segments(*path_parts)


def rmtree(path: UPath) -> None:
    try:
        path.fs.delete(str(path), recursive=True)
    except FileNotFoundError:
        # Some implementations of `UPath` do not have explicit directory representations
        # Therefore, directories only exist, if they have files. Consequently, when
        # all files have been deleted, the directory does not exist anymore.
        pass


def copytree(
    in_path: UPath,
    out_path: UPath,
    *,
    ignore: Callable[[UPath, list[str]], set[str]] | None = None,
    threads: int | None = 10,
    progress_desc: str | None = None,
) -> None:
    def _walk(path: UPath, base_path: UPath) -> Iterator[tuple[UPath, tuple[str, ...]]]:
        # base_path.parts is a prefix of path.parts; strip it
        assert len(path.parts) >= len(base_path.parts)
        assert path.parts[: len(base_path.parts)] == base_path.parts
        yield (path, tuple(path.parts[len(base_path.parts) :]))

        if path.is_dir():
            ignored_names: set[str] = set()
            if ignore is not None:
                ignored_names.update(ignore(path, [p.name for p in path.iterdir()]))
            for p in path.iterdir():
                if p.name not in ignored_names:
                    yield from _walk(p, base_path)

    def _append(path: UPath, parts: tuple[str, ...]) -> UPath:
        for p in parts:
            path = path / p
        return path

    def _copy(args: tuple[UPath, UPath, tuple[str, ...]]) -> None:
        in_path, out_path, sub_path = args
        dest = _append(out_path, sub_path)
        content_type, _ = mimetypes.guess_type(dest.name)
        write_kwargs: dict[str, Any] = (
            {"ContentType": content_type}
            if content_type is not None and dest.protocol == "s3"
            else {}
        )
        with (
            _append(in_path, sub_path).open("rb") as in_file,
            dest.open("wb", **write_kwargs) as out_file,
        ):
            copyfileobj(in_file, out_file)

    files_to_copy: list[tuple[UPath, UPath, tuple[str, ...]]] = []
    for in_sub_path, sub_path in _walk(in_path, in_path):
        if in_sub_path.is_dir():
            _append(out_path, sub_path).mkdir(parents=True, exist_ok=True)
        else:
            files_to_copy.append((in_path, out_path, sub_path))

    with ThreadPool(threads) as pool:
        iterator = pool.imap_unordered(_copy, files_to_copy)

        if progress_desc:
            with get_rich_progress() as progress:
                task = progress.add_task(progress_desc, total=len(files_to_copy))
                for _ in iterator:
                    progress.update(task, advance=1)
        for _ in iterator:
            pass


def movetree(in_path: UPath, out_path: UPath) -> None:
    assert is_fs_path(in_path), f"Move is only supported for local paths, got {in_path}"
    assert is_fs_path(out_path), (
        f"Move is only supported for local paths, got {out_path}"
    )
    move(in_path, out_path)


class LazyPath:
    paths: tuple[UPath, ...]
    resolution: int | None = None

    def __init__(self, *paths: UPath):
        self.paths = tuple(paths)

    @classmethod
    def resolved(cls, path: UPath) -> "LazyPath":
        obj = cls(path)
        obj.resolution = 0
        return obj

    def resolve(self) -> UPath:
        if self.resolution is not None:
            return self.paths[self.resolution]
        else:
            for i, path in enumerate(self.paths):
                if path.exists():
                    self.resolution = i
                    return path
            raise FileNotFoundError(f"No path exists in {self.paths}")

    def __repr__(self) -> str:
        if self.resolution is not None:
            return repr(self.paths[self.resolution])
        return f"LazyPath({','.join(repr(p) for p in self.paths)})"

    def __str__(self) -> str:
        if self.resolution is not None:
            return str(self.paths[self.resolution])
        return f"LazyPath({','.join(str(p) for p in self.paths)})"


K = TypeVar("K")  # key
V = TypeVar("V")  # value
C = TypeVar("C")  # cache


class LazyReadOnlyDict(Mapping[K, V]):
    def __init__(self, entries: dict[K, C], func: Callable[[C], V]) -> None:
        self.entries: dict[K, Any] = entries
        self.func: Callable[[Any], V] = func

    def __getitem__(self, key: K) -> V:
        return self.func(self.entries[key])

    def __iter__(self) -> Iterator[K]:
        yield from self.entries

    def __len__(self) -> int:
        return len(self.entries)


class NDArrayLike(Protocol):
    def __getitem__(self, selection: tuple[slice, ...]) -> np.ndarray: ...

    def __setitem__(self, selection: tuple[slice, ...], value: np.ndarray) -> None: ...

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def ndim(self) -> int: ...

    @property
    def dtype(self) -> np.dtype: ...


def get_latest_version_from_pypi() -> Version:
    """Get the latest version of the Webknossos package from PyPI."""

    try:
        response = httpx.get("https://pypi.org/pypi/webknossos/json")
        response.raise_for_status()
        data = response.json()
        releases = data["releases"]
        versions = [Version(v) for v in releases.keys()]
        latest_version = max(versions)
        return latest_version

    except (httpx.HTTPError, InvalidVersion):
        # Failed to get latest version from PyPI
        pass

    return Version("0.0.0")


def check_version_in_background(current_version: str) -> None:
    """
    Schedule a non-blocking version check that will log a warning if the current version is outdated.
    This function runs the check in a separate thread to avoid blocking the main application.
    """

    def check_version_in_thread() -> None:
        try:
            # Get the latest version
            latest_version = get_latest_version_from_pypi()

            # Compare versions and log warning if needed
            if Version(current_version) < latest_version:
                logger.warning(
                    f"Your current version {current_version} of the webknossos-libs is outdated. "
                    f"The latest version available on PyPI is {latest_version}. "
                    f"Consider upgrading to the latest version to avoid being out-of-sync with "
                    f"the latest WEBKNOSSOS features. See GitHub for full changelog of all "
                    f"releases (https://github.com/scalableminds/webknossos-libs/releases)."
                )
        except Exception:
            # Silently ignore any errors in version checking
            pass

    # Start the check in a daemon thread so it won't block program exit
    t = Thread(target=check_version_in_thread, daemon=True)
    t.start()


def safe_is_relative_to(path: UPath, base_path: UPath) -> bool:
    if (
        (is_fs_path(path) and is_fs_path(base_path))
        or UPath(path).protocol == UPath(base_path).protocol
    ) and path.is_relative_to(base_path):
        return True
    return False


def set_s3fs_retry_settings(
    *, read_timeout: int = 60, connect_timeout: int = 30, retries: int = 10
) -> None:
    try:
        # Only set retry settings if s3fs is installed
        # If S3 paths are used, it will fail in later stages
        import s3fs
    except ImportError:
        return

    from aiohttp.client_exceptions import ClientPayloadError
    from aiohttp.http_exceptions import TransferEncodingError
    from botocore.exceptions import ClientError, ConnectionClosedError

    s3fs_logger = logging.getLogger("s3fs")
    s3fs.S3FileSystem.read_timeout = read_timeout
    s3fs.S3FileSystem.connect_timeout = connect_timeout
    s3fs.S3FileSystem.retries = retries

    def custom_s3fs_error_handler(exception: Exception) -> bool:
        if isinstance(exception, ClientError):
            # Don't retry client errors that won't change, such as a missing
            # bucket or key (404) or missing permissions (403).
            status = exception.response.get("ResponseMetadata", {}).get(
                "HTTPStatusCode"
            )
            code = exception.response.get("Error", {}).get("Code")
            if "Not Found" in str(exception) or (
                status is not None
                and 400 <= status < 500
                and status not in (408, 429)
                and code != "RequestTimeout"
            ):
                return False

            # otherwise retry all other ClientErrors
            s3fs_logger.warning(
                f"Retrying unexpected ClientError: {exception}",
                exc_info=exception,
                stack_info=True,
            )
            return True

        if isinstance(exception, OSError):
            s3fs_logger.warning(
                f"Retrying unexpected OSError: {exception}",
                exc_info=exception,
                stack_info=True,
            )
            return True
        if (
            "connection was closed" in str(exception).lower()
            or "not enough data" in str(exception).lower()
        ):
            s3fs_logger.warning(
                f"Retrying unexpected error: {exception}",
                exc_info=exception,
                stack_info=True,
            )
            return True

        return False

    s3fs.add_retryable_error(ConnectionClosedError)
    s3fs.add_retryable_error(TransferEncodingError)
    s3fs.add_retryable_error(ClientPayloadError)
    s3fs.set_custom_error_handler(custom_s3fs_error_handler)


def _detect_aws_credentials(path_parts: Iterable[str]) -> tuple[str, str] | None:
    path_parts = [part for part in path_parts if part != ""]
    while len(path_parts) > 0:
        env_var_suffix = (
            "__".join(path_parts)
            .replace(".", "_")
            .replace(":", "_")
            .replace("-", "_")
            .upper()
        )
        access_key = os.environ.get(f"AWS_ACCESS_KEY_ID__{env_var_suffix}")
        secret_key = os.environ.get(f"AWS_SECRET_ACCESS_KEY__{env_var_suffix}")
        if access_key and secret_key:
            return access_key, secret_key
        path_parts.pop()
    return None


_TOKEN_HEADER = "X-Auth-Token"


async def _drop_token_on_cross_origin_redirect(
    _session: Any, _trace_context: Any, params: Any
) -> None:
    response_headers = params.response.headers
    location = response_headers.get("Location") or response_headers.get("URI")
    if not location:
        return
    try:
        same_origin = (
            params.url.join(type(params.url)(location)).origin() == params.url.origin()
        )
    except ValueError:
        same_origin = False
    if not same_origin:
        params.headers.popall(_TOKEN_HEADER, None)


async def _get_http_client(**kwargs: Any) -> aiohttp.ClientSession:
    trace_config = aiohttp.TraceConfig()
    trace_config.on_request_redirect.append(_drop_token_on_cross_origin_redirect)
    return aiohttp.ClientSession(trace_configs=[trace_config], **kwargs)


def http_upath(path: str | PathLike | UPath, token: str | None) -> UPath:
    """An http(s) path that sends `token` to the host of `path`, but not to other
    hosts it gets redirected to."""
    from .ssl_context import SSL_CONTEXT

    headers = {} if token is None else {_TOKEN_HEADER: token}
    return UPath(path, headers=headers, ssl=SSL_CONTEXT, get_client=_get_http_client)


def enrich_path(
    path: str | PathLike | UPath, dataset_path: UPath | None = None
) -> UPath:
    upath = UPath(path)
    if upath.protocol in ("http", "https"):
        # The path may come from an untrusted source, so it never gets the token.
        return http_upath(path, None)

    elif upath.protocol == "s3":
        if upath.storage_options.get("endpoint_url") is not None:
            return upath
        parsed_url = urlparse(str(upath))
        endpoint_domain = parsed_url.netloc
        endpoint_url = f"https://{endpoint_domain}"

        path_parts = parsed_url.path.lstrip("/").split("/", maxsplit=1)
        bucket = path_parts[0]
        key = path_parts[1] if len(path_parts) > 1 else ""
        s3_path = f"s3://{bucket}/{key}" if key else f"s3://{bucket}"
        key_parts = tuple(part for part in key.split("/") if part)

        if credentials := _detect_aws_credentials(
            (endpoint_domain, bucket) + key_parts
        ):
            return UPath(
                s3_path,
                endpoint_url=endpoint_url,
                key=credentials[0],
                secret=credentials[1],
            )
        return UPath(s3_path, endpoint_url=endpoint_url)

    if not upath.is_absolute():
        assert dataset_path is not None, (
            f"dataset_path must be set if {path} is not absolute"
        )
        return cheap_resolve(dataset_path / upath.as_posix())
    return cheap_resolve(upath)


def _ensure_trailing_slash(path: str) -> str:
    if not path.endswith("/"):
        return path + "/"
    return path


def dump_path(path: UPath, dataset_path: UPath | None) -> str:
    if dataset_path is not None:
        if not dataset_path.is_absolute():
            raise ValueError("dataset_path must be an absolute path.")
        dataset_path = cheap_resolve(dataset_path)
    if is_fs_path(path) and not path.is_absolute():
        if dataset_path is None:
            raise ValueError("dataset_path must be provided when path is not absolute.")
        path = dataset_path / path
    path = cheap_resolve(path)
    if dataset_path is not None:
        path_str = path.as_posix()
        dataset_path_str = _ensure_trailing_slash(dataset_path.as_posix())
        if path_str.startswith(dataset_path_str):
            return "./" + path_str.removeprefix(dataset_path_str)
        if safe_is_relative_to(path, dataset_path):
            return "./" + path.relative_to(dataset_path).as_posix()
    if path.protocol == "s3":
        endpoint_url = path.storage_options["endpoint_url"]
        return f"s3://{urlparse(endpoint_url).netloc}/{path.path}"
    return path.as_posix()


class WkImportError(ImportError):
    """Exception raised when a dependency is missing."""

    def __init__(
        self,
        missing_package: str,
        extras: str = "all",
        custom_message: str | None = None,
    ) -> None:
        msg = (
            custom_message or f"Cannot import {missing_package}. "
        ) + f"Please install it e.g. using `pip install webknossos[{extras}]`."
        super().__init__(msg)


def _position_fragment(position: "Vec3IntLike | None") -> str:
    """Returns the URL fragment that opens WEBKNOSSOS at `position` (mag 1)."""
    from webknossos.geometry import Vec3Int

    if position is None:
        return ""
    return "#{},{},{},0,1".format(*Vec3Int(position).to_list())
