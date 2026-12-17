import logging
import threading
import time
from collections.abc import Iterator, Sequence
from typing import Literal

import pytest

import cluster_tools
from cluster_tools._utils.output_wait_thread import OutputWaitThread
from cluster_tools.schedulers import slurm
from cluster_tools.schedulers.cluster_executor import ClusterExecutor

JobState = Literal["failed", "ignore", "completed"]


class FakeSlurmCommands:
    """Replaces `call` in the slurm module with canned squeue/sacct output."""

    def __init__(
        self, squeue: str | None, sacct: str | None, sacct_exit_code: int = 0
    ) -> None:
        self.squeue = squeue
        self.sacct = sacct
        self.sacct_exit_code = sacct_exit_code
        self.commands: list[str] = []

    def __call__(self, command: str, stdin: str | None = None) -> tuple[str, str, int]:
        del stdin
        self.commands.append(command)
        if command.startswith("squeue"):
            if self.squeue is None:
                return "", "slurm_load_jobs error: Invalid job id specified", 1
            return self.squeue, "", 0
        if command.startswith("sacct"):
            if self.sacct is None:
                return "", "", 1
            return self.sacct, "", self.sacct_exit_code
        raise AssertionError(f"Unexpected command: {command}")

    def commands_starting_with(self, prefix: str) -> list[str]:
        return [command for command in self.commands if command.startswith(prefix)]


@pytest.fixture
def slurm_executor() -> Iterator[cluster_tools.SlurmExecutor]:
    with cluster_tools.SlurmExecutor() as executor:
        yield executor


class RecordingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def error_records() -> Iterator[list[logging.LogRecord]]:
    # caplog may see records twice once a multiprocessing executor has wrapped its
    # handler, so a separate handler is used.
    handler = RecordingHandler()
    logging.getLogger().addHandler(handler)
    try:
        yield handler.records
    finally:
        logging.getLogger().removeHandler(handler)


def test_slurm_check_job_states_queries_all_jobs_at_once(
    slurm_executor: cluster_tools.SlurmExecutor,
    monkeypatch: pytest.MonkeyPatch,
    error_records: list[logging.LogRecord],
) -> None:
    fake = FakeSlurmCommands(
        squeue="\n".join(
            [
                "100_0 RUNNING",
                "100_1 COMPLETED",
                "100_2 OUT_OF_MEMORY",
                "100_9 RUNNING",
                "101 PENDING",
                "",
            ]
        ),
        sacct="\n".join(
            [
                "100_3|COMPLETED",
                "100_3.batch|COMPLETED",
                "100_3.0|COMPLETED",
                "100_4|FAILED",
                "100_4.batch|OUT_OF_MEMORY",
                "100_5|TIMEOUT",
                "",
            ]
        ),
    )
    monkeypatch.setattr(slurm, "call", fake)

    job_ids = ["100_0", "100_1", "100_2", "100_3", "100_4", "100_5", "100_6", "101"]
    states = slurm_executor.check_job_states(job_ids)

    assert states == {
        "100_0": "ignore",
        "100_1": "completed",
        "100_2": "failed",
        "100_3": "completed",
        "100_4": "failed",
        "100_5": "failed",
        "100_6": "ignore",
        "101": "ignore",
    }
    # One squeue call for the array job ids, one sacct call for the jobs squeue
    # doesn't know anymore.
    assert fake.commands_starting_with("squeue") == [
        "squeue -j 100,101 -r -h --states=all --format='%i %T'"
    ]
    assert fake.commands_starting_with("sacct") == [
        "sacct -j 100_3,100_4,100_5,100_6 -o JobID,State -P -n"
    ]
    assert len(fake.commands) == 2
    # One error for all jobs without a state, not one per job.
    assert len(error_records) == 1
    assert "state of 1 jobs" in error_records[0].getMessage()
    assert "100_6" in error_records[0].getMessage()


def test_slurm_check_job_states_falls_back_to_sacct(
    slurm_executor: cluster_tools.SlurmExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeSlurmCommands(
        squeue=None, sacct="7_0|COMPLETED\n7_0.batch|COMPLETED\n7_1|CANCELLED\n"
    )
    monkeypatch.setattr(slurm, "call", fake)

    assert slurm_executor.check_job_states(["7_0", "7_1"]) == {
        "7_0": "completed",
        "7_1": "failed",
    }
    assert len(fake.commands_starting_with("sacct")) == 1


def test_slurm_check_job_states_without_squeue_and_sacct(
    slurm_executor: cluster_tools.SlurmExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeSlurmCommands(squeue=None, sacct=None)
    monkeypatch.setattr(slurm, "call", fake)

    assert slurm_executor.check_job_states(["7_0", "7_1"]) == {
        "7_0": "ignore",
        "7_1": "ignore",
    }


def test_slurm_check_job_states_splits_long_sacct_calls(
    slurm_executor: cluster_tools.SlurmExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeSlurmCommands(squeue="", sacct="")
    monkeypatch.setattr(slurm, "call", fake)
    monkeypatch.setattr(slurm, "SACCT_MAX_JOB_IDS_PER_CALL", 2)

    slurm_executor.check_job_states(["1_0", "1_1", "1_2", "1_3", "1_4"])

    assert fake.commands_starting_with("squeue") == [
        "squeue -j 1 -r -h --states=all --format='%i %T'"
    ]
    assert fake.commands_starting_with("sacct") == [
        "sacct -j 1_0,1_1 -o JobID,State -P -n",
        "sacct -j 1_2,1_3 -o JobID,State -P -n",
        "sacct -j 1_4 -o JobID,State -P -n",
    ]


def test_slurm_check_job_states_without_jobs(
    slurm_executor: cluster_tools.SlurmExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeSlurmCommands(squeue="", sacct="")
    monkeypatch.setattr(slurm, "call", fake)

    assert slurm_executor.check_job_states([]) == {}
    assert fake.commands == []


def test_default_check_job_states_checks_each_job() -> None:
    class Executor:
        def __init__(self) -> None:
            self.checked: list[str] = []

        def check_job_state(self, job_id_with_index: str) -> JobState:
            self.checked.append(job_id_with_index)
            return "failed" if job_id_with_index == "1_1" else "ignore"

    executor = Executor()
    states = ClusterExecutor.check_job_states(
        # pyrefly: ignore[bad-argument-type]
        executor,
        ["1_0", "1_1"],
    )

    assert states == {"1_0": "ignore", "1_1": "failed"}
    assert executor.checked == ["1_0", "1_1"]


class FakeStore:
    def __init__(self, written: set[str]) -> None:
        self.written = written
        self.lock = threading.Lock()

    def poll(self, keys: list[str]) -> set[str]:
        with self.lock:
            return self.written & set(keys)


class FakeExecutor:
    def __init__(self, store: FakeStore, states: dict[str, JobState]) -> None:
        self.output_store = store
        self.states = states
        self.calls: list[list[str]] = []

    def get_pending_tasks(self) -> list[str]:
        return ["job_pending"]

    def check_job_states(
        self, job_ids_with_index: Sequence[str]
    ) -> dict[str, JobState]:
        self.calls.append(list(job_ids_with_index))
        # The output of this job is written while the states are queried.
        with self.output_store.lock:
            self.output_store.written.add("key_written_during_query")
        return {job_id: self.states[job_id] for job_id in job_ids_with_index}

    def check_job_state(self, job_id_with_index: str) -> JobState:
        raise AssertionError(f"{job_id_with_index} must be checked in a batch.")


def test_output_wait_thread_checks_job_states_once_per_cycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(OutputWaitThread, "MAX_RETRY", 2)
    store = FakeStore(written={"key_written"})
    executor = FakeExecutor(
        store,
        states={
            "job_failed": "failed",
            "job_completed_without_output": "completed",
            "job_running": "ignore",
            "job_written_during_query": "ignore",
        },
    )
    results: dict[str, bool] = {}
    thread = OutputWaitThread(
        lambda job_id, failed_early: results.__setitem__(job_id, failed_early),
        # pyrefly: ignore[bad-argument-type]
        executor,
        interval=0,
    )
    for name in [
        "written",
        "failed",
        "completed_without_output",
        "running",
        "written_during_query",
        "pending",
    ]:
        thread.waitFor(f"key_{name}", f"job_{name}")

    thread.start()
    deadline = time.monotonic() + 10
    while "job_completed_without_output" not in results:
        assert time.monotonic() < deadline, results
        time.sleep(0.01)
    thread.stop()
    thread.join()

    assert results == {
        "job_written": False,
        "job_written_during_query": False,
        "job_failed": True,
        "job_completed_without_output": True,
    }
    # Written outputs are found before the states are queried; pending jobs are
    # never queried.
    assert executor.calls[0] == [
        "job_failed",
        "job_completed_without_output",
        "job_running",
        "job_written_during_query",
    ]
    # The completed job without output is given up after MAX_RETRY retries.
    assert executor.calls[1:3] == [
        ["job_completed_without_output", "job_running"],
        ["job_completed_without_output", "job_running"],
    ]
    assert all("job_pending" not in call for call in executor.calls)
