"""Sharding of per-task files into sub directories of the cfut directory.

Every task of an array job creates (and polls) a couple of files in the cfut
directory: its input pickle, its output pickle and its log file. For large array
jobs, this results in many thousands of files in a single directory, which can
cause lock contention on shared file systems (e.g., GPFS) when many nodes create
files in that directory at the same time.

If the environment variable `CFUT_SHARD_SIZE` is set to a positive number N,
the files of task number `n` are stored in the sub directory `shard<n // N>` of
the cfut directory instead of in the cfut directory itself. An executor numbers
the tasks of all its `map_to_futures` calls consecutively, so that many small
calls (e.g. the batches of the batching executor) are sharded as well. The job
script exports the number of the first task of its call as `CFUT_SHARD_OFFSET`,
from which the workers derive their task numbers.

Unset, empty or `0` disables sharding. Other values than a positive integer
raise a `ValueError`.
"""

import os
import re

SHARD_SIZE_ENV_VAR = "CFUT_SHARD_SIZE"
SHARD_OFFSET_ENV_VAR = "CFUT_SHARD_OFFSET"

# The shard directory name is also formatted by the generated slurm job script
# using `printf`, so keep the two representations in sync.
SHARD_DIR_PRINTF_FORMAT = "shard%05d"


def _get_non_negative_int_env(name: str, description: str) -> int:
    value = os.environ.get(name, "").strip()
    if value == "":
        return 0
    try:
        number = int(value)
    except ValueError:
        number = -1
    if number < 0:
        raise ValueError(
            f"The environment variable {name} must be {description}, but is {value!r}."
        )
    return number


def get_shard_size() -> int:
    """Returns the number of tasks per shard directory. 0 means no sharding."""
    return _get_non_negative_int_env(
        SHARD_SIZE_ENV_VAR,
        "unset, empty, 0 (no sharding) or a positive integer (number of jobs per "
        "shard directory)",
    )


def get_shard_offset() -> int:
    """Returns the task number of the first task of the current job's call."""
    return _get_non_negative_int_env(
        SHARD_OFFSET_ENV_VAR, "unset, empty or a non-negative integer"
    )


def format_shard_dir_name(shard_number: int) -> str:
    return SHARD_DIR_PRINTF_FORMAT % shard_number


def is_shard_dir_name(name: str) -> bool:
    return re.fullmatch(r"shard[0-9]{5,}", name) is not None


def get_shard_dir(base_dir: str, task_number: int | None) -> str:
    """Directory in which the files of the task `task_number` are stored.

    Files without a task number (e.g. of jobs submitted with `submit`) are not sharded.
    """
    shard_size = get_shard_size()
    if shard_size <= 0 or task_number is None:
        return base_dir
    return os.path.join(base_dir, format_shard_dir_name(task_number // shard_size))


def get_shard_dirs_for_task_range(
    base_dir: str, start: int, stop: int, shard_size: int
) -> list[str]:
    """All shard directories needed for the task numbers `start` to `stop - 1`."""
    if shard_size <= 0 or stop <= start:
        return []
    return [
        os.path.join(base_dir, format_shard_dir_name(shard_number))
        for shard_number in range(start // shard_size, (stop - 1) // shard_size + 1)
    ]


def write_file_in_shard(path: str, data: bytes, *, attempts: int = 5) -> None:
    """Writes `data` to `path` and creates its directory if needed.

    Shard directories are shared by all executors using the same cfut directory,
    and empty ones are removed on clean up. If the directory disappears before the
    file is written, it is created again.
    """
    directory = os.path.dirname(path)
    for attempt in range(attempts):
        os.makedirs(directory, exist_ok=True)
        try:
            with open(path, "wb") as f:
                f.write(data)
            return
        except FileNotFoundError:
            if attempt == attempts - 1:
                raise
