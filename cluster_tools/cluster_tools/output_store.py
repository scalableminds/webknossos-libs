import os
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from uuid import uuid4

from cluster_tools._utils.sharding import get_shard_dir, is_shard_dir_name


class OutputStore(ABC):
    """Persists the pickled outputs of jobs and hands them back to the executor.

    A job's output is the pickled tuple `(success, result_or_traceback)`. A key holds at
    most one output, the last one written. Successful outputs serve as checkpoints, so
    implementations must be able to tell them apart from failed ones, while `poll` and
    `read` report both.

    Instances are pickled into the job processes, so they must be picklable and must not
    rely on state that is local to the submitting process.
    """

    @abstractmethod
    def default_key(self, job_id: str) -> str:
        """Key for a job without a custom output key."""

    @abstractmethod
    def write(self, key: str, data: bytes, *, success: bool) -> None:
        """Called in the job process. Must be atomic w.r.t. `poll`."""

    @abstractmethod
    def poll(self, keys: Iterable[str]) -> set[str]:
        """Returns the subset of `keys` for which an output was written."""

    @abstractmethod
    def read(self, key: str) -> bytes:
        pass

    @abstractmethod
    def delete(self, key: str) -> None:
        """Removes the output (successful or failed) of `key`, if any."""


class FileOutputStore(OutputStore):
    """Stores outputs as files. Keys are file paths.

    Successful outputs are written to `<key>`, failed ones to `<key>.preliminary`, so that
    only a successful output can be used as a checkpoint by users of the cluster_tools.
    """

    def __init__(self, directory: str | os.PathLike | None = None):
        self.directory = None if directory is None else Path(directory)

    def default_key(self, job_id: str, *, task_number: int | None = None) -> str:
        assert self.directory is not None, (
            "FileOutputStore needs a directory to derive default keys."
        )
        # Sharded into a sub directory if CFUT_SHARD_SIZE is set.
        directory = get_shard_dir(str(self.directory), task_number)
        return str(Path(directory) / f"cfut.out.{job_id}.pickle")

    @staticmethod
    def preliminary_path(key: str) -> Path:
        return Path(f"{key}.preliminary")

    def write(self, key: str, data: bytes, *, success: bool) -> None:
        dest = Path(key) if success else self.preliminary_path(key)
        # A unique temporary file, so that concurrent writers cannot clobber each other.
        # It has to stay in the destination's directory, since a replace cannot move
        # across filesystems. Mode "x" creates it exclusively.
        tmp = dest.with_name(f"{dest.name}.{uuid4().hex}.tmp")
        try:
            self._write_tmp(tmp, data)
            # Path.replace overwrites an existing destination, also on Windows.
            tmp.replace(dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        # Only the output written last is kept for a key.
        other = self.preliminary_path(key) if success else Path(key)
        other.unlink(missing_ok=True)

    def _write_tmp(self, tmp: Path, data: bytes, attempts: int = 5) -> None:
        # Empty shard directories may be removed by the clean up of a concurrent
        # run, so they are created (again) if needed.
        in_shard_dir = (
            self.directory is not None
            and tmp.parent.parent == self.directory
            and is_shard_dir_name(tmp.parent.name)
        )
        for attempt in range(attempts):
            if in_shard_dir:
                tmp.parent.mkdir(exist_ok=True)
            try:
                with tmp.open("xb") as f:
                    f.write(data)
                return
            except FileNotFoundError:
                if not in_shard_dir or attempt == attempts - 1:
                    raise

    def poll(self, keys: Iterable[str]) -> set[str]:
        return {
            key
            for key in keys
            if Path(key).exists() or self.preliminary_path(key).exists()
        }

    def read(self, key: str) -> bytes:
        path = Path(key)
        if not path.exists():
            path = self.preliminary_path(key)
        return path.read_bytes()

    def delete(self, key: str) -> None:
        for path in (Path(key), self.preliminary_path(key)):
            path.unlink(missing_ok=True)
