"""Tests for sharding the cfut directory. They do not need a Slurm cluster."""

import os
import re
import shutil
import subprocess
from collections.abc import Iterator
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import pytest

from cluster_tools import remote
from cluster_tools._utils import sharding
from cluster_tools._utils.sharding import (
    SHARD_OFFSET_ENV_VAR,
    SHARD_SIZE_ENV_VAR,
    get_shard_dir,
    get_shard_dirs_for_task_range,
    get_shard_offset,
    get_shard_size,
    is_shard_dir_name,
    write_file_in_shard,
)
from cluster_tools.executors.batching import BatchingExecutor
from cluster_tools.output_store import FileOutputStore
from cluster_tools.schedulers import slurm
from cluster_tools.schedulers.cluster_executor import ClusterExecutor
from cluster_tools.schedulers.kube import KubernetesExecutor
from cluster_tools.schedulers.pbs import PBSExecutor
from cluster_tools.schedulers.slurm import SlurmExecutor


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(SHARD_SIZE_ENV_VAR, raising=False)
    monkeypatch.delenv(SHARD_OFFSET_ENV_VAR, raising=False)


def test_shard_size_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_shard_size() == 0
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, "")
    assert get_shard_size() == 0
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, "0")
    assert get_shard_size() == 0
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, " 250 ")
    assert get_shard_size() == 250
    for invalid in ["abc", "-1", "1.5", "1e3"]:
        monkeypatch.setenv(SHARD_SIZE_ENV_VAR, invalid)
        with pytest.raises(ValueError, match="positive integer"):
            get_shard_size()


def test_shard_offset_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    assert get_shard_offset() == 0
    monkeypatch.setenv(SHARD_OFFSET_ENV_VAR, "1234")
    assert get_shard_offset() == 1234
    monkeypatch.setenv(SHARD_OFFSET_ENV_VAR, "-1")
    with pytest.raises(ValueError, match=SHARD_OFFSET_ENV_VAR):
        get_shard_offset()


def test_default_layout_is_unchanged() -> None:
    assert get_shard_dir(".cfut", 1500) == ".cfut"
    assert SlurmExecutor.format_infile_name(
        ".cfut", "abc_1500", task_number=1500
    ) == os.path.join(".cfut", "cfut.in.abc_1500.pickle")
    assert SlurmExecutor.format_log_file_path(
        ".cfut", "42_1500", task_number=1500
    ) == os.path.join(".cfut", "slurmpy.42_1500.log.stdout")
    assert FileOutputStore(".cfut").default_key(
        "abc_1500", task_number=1500
    ) == os.path.join(".cfut", "cfut.out.abc_1500.pickle")
    assert SlurmExecutor.get_main_meta_path(
        ".cfut", "abc", task_number=1500
    ) == os.path.join(".cfut", "cfut.main_path.abc.txt")


def test_sharded_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, "100")
    # The shard depends on the task number, not on the index in the file name.
    assert SlurmExecutor.format_infile_name(
        ".cfut", "abc_0", task_number=99
    ) == os.path.join(".cfut", "shard00000", "cfut.in.abc_0.pickle")
    assert SlurmExecutor.format_infile_name(
        ".cfut", "abc_0", task_number=100
    ) == os.path.join(".cfut", "shard00001", "cfut.in.abc_0.pickle")
    assert FileOutputStore(".cfut").default_key(
        "abc_0", task_number=250
    ) == os.path.join(".cfut", "shard00002", "cfut.out.abc_0.pickle")
    assert SlurmExecutor.format_log_file_path(
        ".cfut", "42_34", task_number=1234
    ) == os.path.join(".cfut", "shard00012", "slurmpy.42_34.log.stdout")
    assert SlurmExecutor.format_log_file_path(
        ".cfut", "42_34", suffix="", task_number=1234
    ) == os.path.join(".cfut", "shard00012", "slurmpy.42_34.log")
    assert SlurmExecutor.get_main_meta_path(
        ".cfut", "abc", task_number=300
    ) == os.path.join(".cfut", "shard00003", "cfut.main_path.abc.txt")
    # Files without a task number are not sharded.
    assert SlurmExecutor.format_log_file_path(".cfut", "42") == os.path.join(
        ".cfut", "slurmpy.42.log.stdout"
    )
    assert SlurmExecutor.format_infile_name(".cfut", "abc") == os.path.join(
        ".cfut", "cfut.in.abc.pickle"
    )
    assert FileOutputStore(".cfut").default_key("abc") == os.path.join(
        ".cfut", "cfut.out.abc.pickle"
    )


def test_shard_dirs_for_task_range() -> None:
    def names(start: int, stop: int, shard_size: int) -> list[str]:
        return [
            os.path.basename(path)
            for path in get_shard_dirs_for_task_range(
                ".cfut", start=start, stop=stop, shard_size=shard_size
            )
        ]

    assert names(0, 0, 100) == []
    assert names(0, 10, 0) == []
    assert names(0, 100, 100) == ["shard00000"]
    assert names(0, 101, 100) == ["shard00000", "shard00001"]
    assert names(250, 251, 100) == ["shard00002"]
    assert names(199, 301, 100) == ["shard00001", "shard00002", "shard00003"]


def test_shard_dir_name() -> None:
    assert is_shard_dir_name("shard00000")
    assert is_shard_dir_name("shard123456")
    assert not is_shard_dir_name("shard0000")
    assert not is_shard_dir_name("shard0000a")
    assert not is_shard_dir_name(".cfut")


@pytest.mark.parametrize("executor_cls", [PBSExecutor, KubernetesExecutor])
def test_unsupported_executors_reject_sharding(
    monkeypatch: pytest.MonkeyPatch, executor_cls: type[ClusterExecutor]
) -> None:
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, "10")
    assert not executor_cls.supports_sharding
    with pytest.raises(ValueError, match=SHARD_SIZE_ENV_VAR):
        executor_cls()


def test_invalid_shard_size_is_rejected_by_slurm_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, "-5")
    with pytest.raises(ValueError, match="positive integer"):
        SlurmExecutor()


def test_write_file_in_shard_recreates_removed_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "shard00000" / "cfut.in.abc_0.pickle"
    real_open = open
    removals: list[str] = []

    # Simulates the clean up of a concurrent run removing the empty directory
    # right before the file is written.
    def racing_open(file: str, mode: str) -> Any:
        if not removals:
            os.rmdir(os.path.dirname(file))
            removals.append(file)
        return real_open(file, mode)

    monkeypatch.setattr(sharding, "open", racing_open, raising=False)
    write_file_in_shard(str(path), b"data")
    assert removals == [str(path)]
    assert path.read_bytes() == b"data"


def test_output_store_recreates_removed_shard_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, "10")
    store = FileOutputStore(tmp_path)
    key = store.default_key("abc_5", task_number=25)
    assert Path(key).parent == tmp_path / "shard00002"
    store.write(key, b"result", success=True)
    assert store.read(key) == b"result"
    assert [p.name for p in (tmp_path / "shard00002").iterdir()] == [Path(key).name]

    # Other missing directories are not created.
    with pytest.raises(FileNotFoundError):
        store.write(str(tmp_path / "missing" / "out.pickle"), b"", success=True)
    assert not (tmp_path / "missing").exists()


class _RecordingSubmitThread:
    """Stands in for the submit thread, so that nothing is submitted to slurm."""

    instances: list["_RecordingSubmitThread"] = []

    def __init__(
        self,
        scripts: list[str],
        job_sizes: list[int],  # noqa: ARG002
        futures: list[Future[str]],
        cfut_dir: str,  # noqa: ARG002
    ) -> None:
        self.scripts = scripts
        self.futures = futures
        _RecordingSubmitThread.instances.append(self)

    def start(self) -> None:
        pass

    def is_alive(self) -> bool:
        return False

    def stop(self) -> None:
        pass


@pytest.fixture
def no_submission(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Records the job scripts instead of submitting them."""
    monkeypatch.setattr(slurm, "_JobSubmitThread", _RecordingSubmitThread)
    monkeypatch.setattr(SlurmExecutor, "get_pending_tasks", lambda _: [])
    monkeypatch.setenv("SLURM_MAX_ARRAY_SIZE", "1000000")
    monkeypatch.setenv("SLURM_MAX_SUBMIT_JOBS", "1000000")
    _RecordingSubmitThread.instances = []
    yield
    _RecordingSubmitThread.instances = []


def _recorded_scripts() -> list[str]:
    return [
        script
        for instance in _RecordingSubmitThread.instances
        for script in instance.scripts
    ]


def _generate_scripts(
    cfut_dir: Path, job_count: int | None, shard_offset: int = 0
) -> tuple[list[str], list[str]]:
    """Returns the generated scripts and the shard directories that existed before the shutdown."""
    executor: Any = SlurmExecutor(cfut_dir=str(cfut_dir), job_resources={"mem": "10M"})
    try:
        executor.inner_submit(
            "python -m cluster_tools.remote slurm abc " + str(cfut_dir),
            job_name="test",
            job_count=job_count,
            shard_offset=shard_offset,
        )
        shard_dirs = sorted(p.name for p in cfut_dir.iterdir() if p.is_dir())
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    return _recorded_scripts(), shard_dirs


def _files_by_dir(cfut_dir: Path) -> dict[str, list[str]]:
    """File names (with the random worker ids replaced by `W`) per directory."""
    result: dict[str, list[str]] = {}
    for path in sorted(cfut_dir.rglob("*")):
        if path.is_file():
            directory = str(path.parent.relative_to(cfut_dir))
            name = re.sub(r"\.[A-Za-z0-9]{6,}(?=[._])", ".W", path.name)
            result.setdefault(directory, []).append(name)
    return {directory: sorted(names) for directory, names in result.items()}


@pytest.mark.usefixtures("no_submission")
def test_script_without_sharding(tmp_path: Path) -> None:
    (script,), shard_dirs = _generate_scripts(tmp_path / ".cfut", job_count=5)
    assert shard_dirs == []
    assert f"#SBATCH --output={tmp_path / '.cfut'}/slurmpy.%A_%a.log.stdout" in script
    assert f"export {SHARD_SIZE_ENV_VAR}=0" in script
    assert SHARD_OFFSET_ENV_VAR not in script
    assert "exec >" not in script
    assert "CFUT_LOG" not in script


@pytest.mark.usefixtures("no_submission")
def test_script_with_sharding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, "100")
    cfut_dir = tmp_path / ".cfut"
    (script,), shard_dirs = _generate_scripts(
        cfut_dir, job_count=250, shard_offset=1000
    )

    # The shard directories for the log files are created by the submitting process ...
    assert shard_dirs == ["shard00010", "shard00011", "shard00012"]
    # ... and removed again on shutdown, since they are empty.
    assert list(cfut_dir.iterdir()) == []

    lines = script.splitlines()
    assert "#SBATCH --output=/dev/null" in lines
    assert "#SBATCH --array=0-249" in lines
    assert f"export {SHARD_SIZE_ENV_VAR}=100" in lines
    assert f"export {SHARD_OFFSET_ENV_VAR}=1000" in lines
    assert (
        f"CFUT_LOG_DIR={cfut_dir}/$(printf 'shard%05d' $(((1000 + SLURM_ARRAY_TASK_ID) / 100)))"
        in lines
    )
    assert (
        'CFUT_LOG_FILE="${CFUT_LOG_DIR}/'
        'slurmpy.${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log.stdout"'
    ) in lines
    assert 'exec > "${CFUT_LOG_FILE}" 2>&1' in lines

    # All #SBATCH lines have to precede the first command, and the output has to be
    # redirected before the (potentially chatty) setup and the srun command.
    first_command = next(
        i
        for i, line in enumerate(lines)
        if line and not line.startswith(("#", "export"))
    )
    assert all(not line.startswith("#SBATCH") for line in lines[first_command:])
    assert first_command < next(i for i, line in enumerate(lines) if "srun" in line)

    if shutil.which("sh") is not None:
        script_path = tmp_path / "job.sh"
        script_path.write_text(script)
        subprocess.run(["sh", "-n", str(script_path)], check=True)


@pytest.mark.usefixtures("no_submission")
def test_scripts_of_split_array_jobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, "100")
    monkeypatch.setenv("SLURM_MAX_ARRAY_SIZE", "150")
    scripts, shard_dirs = _generate_scripts(
        tmp_path / ".cfut", job_count=250, shard_offset=30
    )
    # Task numbers 30-179 and 180-279. The second array starts at index 150 of the call.
    assert shard_dirs == ["shard00000", "shard00001", "shard00002"]
    assert len(scripts) == 2
    assert "$(((30 + SLURM_ARRAY_TASK_ID) / 100))" in scripts[0]
    assert "$(((180 + SLURM_ARRAY_TASK_ID) / 100))" in scripts[1]
    assert all(f"export {SHARD_OFFSET_ENV_VAR}=30" in script for script in scripts)
    assert scripts[1].splitlines()[-1].endswith(" 150")


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs sh")
@pytest.mark.usefixtures("no_submission")
def test_script_redirect_matches_log_file_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, "100")
    cfut_dir = tmp_path / "cfut dir with spaces"
    (script,), _ = _generate_scripts(cfut_dir, job_count=250, shard_offset=60)

    # Runs the script up to the srun command, which is replaced by some output.
    lines = script.splitlines()
    srun_index = next(i for i, line in enumerate(lines) if line.startswith("srun"))
    test_script = "\n".join(
        lines[:srun_index] + ["echo to-stdout", "echo to-stderr >&2"]
    )
    # The empty shard directories were removed on shutdown and are created again.
    assert list(cfut_dir.iterdir()) == []
    subprocess.run(
        ["sh", "-c", test_script],
        check=True,
        env={
            **os.environ,
            "SLURM_ARRAY_JOB_ID": "42",
            "SLURM_ARRAY_TASK_ID": "123",
        },
    )
    log_path = SlurmExecutor.format_log_file_path(
        str(cfut_dir), "42_123", task_number=60 + 123
    )
    assert log_path == str(cfut_dir / "shard00001" / "slurmpy.42_123.log.stdout")
    assert Path(log_path).read_text().splitlines() == ["to-stdout", "to-stderr"]


@pytest.mark.usefixtures("no_submission")
def test_map_to_futures_numbers_tasks_across_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, "2")
    cfut_dir = tmp_path / ".cfut"
    executor = SlurmExecutor(cfut_dir=str(cfut_dir))
    try:
        # Task numbers 0-2 and 3-4.
        executor.map_to_futures(abs, range(3))
        executor.map_to_futures(abs, range(2))
        files = _files_by_dir(cfut_dir)
        scripts = _recorded_scripts()
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    assert files == {
        "shard00000": [
            "cfut.in.W_0.pickle",
            "cfut.in.W_1.pickle",
            "cfut.in.W_function-and-metadata.pickle",
            "cfut.main_path.W.txt",
        ],
        "shard00001": [
            "cfut.in.W_0.pickle",
            "cfut.in.W_2.pickle",
            "cfut.in.W_function-and-metadata.pickle",
            "cfut.main_path.W.txt",
        ],
        "shard00002": ["cfut.in.W_1.pickle"],
    }
    assert [
        line for script in scripts for line in script.splitlines() if "OFFSET" in line
    ] == [f"export {SHARD_OFFSET_ENV_VAR}=0", f"export {SHARD_OFFSET_ENV_VAR}=3"]


@pytest.mark.usefixtures("no_submission")
def test_batching_executor_is_sharded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, "2")
    cfut_dir = tmp_path / ".cfut"
    slurm_executor = SlurmExecutor(cfut_dir=str(cfut_dir))
    try:
        # Four batches, i.e. four tasks.
        BatchingExecutor(slurm_executor, batch_size=2).map_to_futures(abs, range(7))
        files = _files_by_dir(cfut_dir)
    finally:
        slurm_executor.shutdown(wait=False, cancel_futures=True)

    # Two batches per shard and nothing at the top level, whether the batches
    # are submitted in one or in several calls.
    def batch_inputs(names: list[str]) -> list[str]:
        return [
            name for name in names if re.fullmatch(r"cfut\.in\.W_\d+\.pickle", name)
        ]

    assert sorted(files) == ["shard00000", "shard00001"]
    assert [len(batch_inputs(files[shard])) for shard in sorted(files)] == [2, 2]


@pytest.mark.usefixtures("no_submission")
def test_head_and_worker_use_the_same_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(SHARD_SIZE_ENV_VAR, "2")
    cfut_dir = tmp_path / ".cfut"
    executor = SlurmExecutor(cfut_dir=str(cfut_dir))
    with executor:
        first = executor.map_to_futures(abs, [-1, -2, -3])
        second = executor.map_to_futures(abs, [-4, -5])

        # Runs the workers like the job scripts would, with the exported variables.
        for instance, job_id in zip(_RecordingSubmitThread.instances, ["42", "43"]):
            (script,) = instance.scripts
            exports = dict(
                line.removeprefix("export ").split("=", 1)
                for line in script.splitlines()
                if line.startswith("export ")
            )
            *_, workerid, worker_cfut_dir, job_index_start = script.splitlines()[
                -1
            ].split()
            for name, value in exports.items():
                monkeypatch.setenv(name, value)
            monkeypatch.setattr(remote, "worker_id", workerid, raising=False)
            monkeypatch.setattr(remote, "cfut_dir", worker_cfut_dir, raising=False)
            array_line = next(
                line for line in script.splitlines() if "--array=0-" in line
            )
            last_array_index = int(array_line.split("--array=0-")[1])
            monkeypatch.setenv("SLURM_ARRAY_JOB_ID", job_id)
            for array_index in range(last_array_index + 1):
                monkeypatch.setenv("SLURM_JOB_ID", f"{job_id}{array_index}")
                monkeypatch.setenv("SLURM_ARRAY_TASK_ID", str(array_index))
                remote.worker(
                    SlurmExecutor,
                    workerid,
                    array_index,
                    job_index_start,
                    worker_cfut_dir,
                )
            (job_id_future,) = instance.futures
            job_id_future.set_result(job_id)

        assert [fut.result(timeout=30) for fut in first + second] == [1, 2, 3, 4, 5]

    # Everything was cleaned up, including the empty shard directories.
    assert _files_by_dir(cfut_dir) == {}
    assert list(cfut_dir.iterdir()) == []
