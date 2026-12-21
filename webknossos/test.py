# /// script
# dependencies = [
#   "requests",
# ]
# requires-python = ">=3.11"
# ///

# ruff: noqa: T201

import os
import signal
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from shutil import rmtree, unpack_archive
from time import sleep

import requests

WK_TOKEN = "1b88db86331a38c21a0b235794b9e459856490d70408bcffb767f64ade0f83d2bdb4c4e181b9a9a30cdece7cb7c65208cc43b6c1bb5987f5ece00d348b1a905502a266f8fc64f0371cd6559393d72e031d0c2d0cabad58cccf957bb258bc86f05b5dc3d4fff3d5e3d9c0389a6027d861a21e78e3222fb6c5b7944520ef21761e"
WK_URL = "http://localhost:9000"
WK_API_VERSION = 14
IS_WINDOWS = sys.platform == "win32"
L4_SAMPLE_URL = "https://static.webknossos.org/data/zarr_v3/l4_sample.zip"


def check_and_clean_datasets_folder() -> None:
    # Within the tests folder is a binaryData folder of the local running webknossos instance. This folder is cleaned up before running the tests.
    # This find command gets all directories in binaryData/Organization_X except for the l4_sample and e2006_knossos directories and deletes them.
    for dataset_path in Path("tests/binaryData/Organization_X").iterdir():
        if dataset_path.is_dir() and not (
            dataset_path.name == "l4_sample" or dataset_path.name == "e2006_knossos"
        ):
            rmtree(dataset_path)


def download_with_resume(url: str, target_path: Path, max_attempts: int = 10) -> None:
    # Interrupted transfers are resumed with HTTP range requests, also from a
    # partial file of an earlier call. The file only appears at target_path once
    # it is complete.
    partial_path = target_path.with_name(target_path.name + ".part")
    for attempt in range(1, max_attempts + 1):
        offset = partial_path.stat().st_size if partial_path.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset > 0 else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as req:
                if req.status_code != 416:
                    req.raise_for_status()
                    # 200 means the server ignored the range and sends the whole file.
                    mode = "ab" if req.status_code == 206 else "wb"
                    with open(partial_path, mode) as f:
                        for chunk in req.iter_content(chunk_size=64 * 1024):
                            f.write(chunk)
            partial_path.replace(target_path)
            return
        except requests.RequestException as e:
            backoff_seconds = min(2**attempt, 60)
            print(
                f"Download of {url} was interrupted (attempt {attempt}/{max_attempts}), "
                + f"retrying in {backoff_seconds}s: {e}",
                flush=True,
            )
            if attempt < max_attempts:
                sleep(backoff_seconds)
    raise RuntimeError(f"Could not download {url} after {max_attempts} attempts.")


def download_test_data(cache_dir: str) -> Path:
    zip_path = Path(cache_dir).expanduser() / L4_SAMPLE_URL.rsplit("/", maxsplit=1)[-1]
    if zip_path.exists():
        print(f"Using cached {zip_path}", flush=True)
    else:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        download_with_resume(L4_SAMPLE_URL, zip_path)
    return zip_path


def download_and_unpack_test_data(org_binary_data_dir: Path) -> None:
    # CI sets WK_TEST_DATA_CACHE_DIR to keep the archive in a cached directory.
    cache_dir = os.environ.get("WK_TEST_DATA_CACHE_DIR")
    if cache_dir is not None:
        unpack_archive(download_test_data(cache_dir), org_binary_data_dir)
        return

    zip_path = org_binary_data_dir / "tmp.zip"
    download_with_resume(L4_SAMPLE_URL, zip_path)
    unpack_archive(zip_path, org_binary_data_dir)
    zip_path.unlink()


def start_wk_via_docker(wk_docker_dir: Path, wk_docker_tag: str) -> None:
    print(
        f"Starting webknossos via docker compose with tag {wk_docker_tag}",
        flush=True,
    )

    # All images at once: pulled one after another by the `run` and `up` below, they
    # took ~30 s instead of ~12 s in CI.
    subprocess.check_call(
        [
            "docker",
            "compose",
            "pull",
            "--quiet",
            "webknossos",
            "postgres",
            "fossildb",
            "redis",
        ],
        cwd=wk_docker_dir,
    )

    # Create the binaryData directory and download the l4_sample dataset
    binary_data_dir = wk_docker_dir / "binaryData"
    org_binary_data_dir = binary_data_dir / "Organization_X"
    if not (org_binary_data_dir / "l4_sample").exists():
        org_binary_data_dir.mkdir(parents=True, exist_ok=True)
        download_and_unpack_test_data(org_binary_data_dir)

    # Prepare test database
    subprocess.check_call(
        ["docker", "compose", "run", "--rm", "prepare-test-db"], cwd=wk_docker_dir
    )
    # The test db may point the stores to a different port than the one webknossos serves on here.
    store_url_sql = "; ".join(
        f"UPDATE webknossos.{table} SET url = '{WK_URL}', publicUrl = '{WK_URL}'"
        for table in ("dataStores", "tracingStores")
    )
    subprocess.check_call(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "postgres",
            "psql",
            "-v",
            "ON_ERROR_STOP=1",
            "-U",
            "postgres",
            "-d",
            "webknossos",
            "-c",
            store_url_sql,
        ],
        cwd=wk_docker_dir,
    )

    # Start the webknossos server
    subprocess.check_call(
        ["docker", "compose", "up", "-d", "--no-build", "webknossos"],
        cwd=wk_docker_dir,
        env={
            **os.environ,
            "BINARY_DATA_DIR": binary_data_dir.resolve().as_posix(),
            "USER_UID": str(os.getuid()),
            "USER_GID": str(os.getgid()),
        },
    )

    # Wait for booting
    while not is_wk_healthy():
        sleep(1)


def is_wk_healthy():
    try:
        if requests.get(f"{WK_URL}/api/v{WK_API_VERSION}/health").ok:
            return True
    except requests.RequestException:
        pass
    return False


@contextmanager
def local_test_wk() -> Generator[None]:
    assert not IS_WINDOWS, "Windows is not supported for local testing"

    check_and_clean_datasets_folder()

    # Fetch current version of webknossos.org this can be replaced with a fixed version for testing
    wk_version = requests.get(
        f"https://webknossos.org/api/v{WK_API_VERSION}/buildinfo"
    ).json()["webknossos"]["version"]
    wk_docker_tag = f"master__{wk_version}"

    os.environ["DOCKER_TAG"] = wk_docker_tag
    wk_docker_dir = Path("tests")
    tear_down_wk = False

    try:
        if not is_wk_healthy():
            start_wk_via_docker(wk_docker_dir, wk_docker_tag)
            # The CI runner is discarded after the job, and stopping webknossos waits
            # ~10 s for the JVM.
            tear_down_wk = os.environ.get("CI") != "true"
        else:
            print(
                f"Using the already running webknossos at {WK_URL}. Make sure l4_sample exists and is set to public first!",
                flush=True,
            )

        # Check that the login user is set up correctly
        user_req = requests.get(
            f"{WK_URL}/api/v{WK_API_VERSION}/user", headers={"X-Auth-Token": WK_TOKEN}
        )
        if not user_req.ok or "user_a@scalableminds.com" not in user_req.text:
            print(
                """The login user user_a@scalableminds.com could not be found or changed.
Please ensure that the test-db is prepared by running this in the webknossos repo
(⚠️ this overwrites your local webknossos database):
"tools/postgres/dbtool.js prepare-test-db""",
                flush=True,
            )
            raise RuntimeError("Login user could not be found or changed.")

        # Trigger dataset import via directory scan
        requests.post(
            f"{WK_URL}/data/v{WK_API_VERSION}/triggers/checkInboxBlocking",
            headers={"X-Auth-Token": WK_TOKEN},
        )
        yield
    finally:
        if tear_down_wk:
            subprocess.check_call(["docker", "compose", "down"], cwd=wk_docker_dir)


def run_pytest(args: list[str]) -> None:
    process = subprocess.Popen(args)
    try:
        exit_code = process.wait()
    except KeyboardInterrupt:
        print("Terminating pytest", flush=True)
        if IS_WINDOWS:
            process.terminate()
        else:
            process.send_signal(signal.SIGINT)
        process.wait()
        raise
    if exit_code != 0:
        raise ValueError("pytest failed")


def main(args: list[str]) -> None:
    python_version = os.environ.get("PYTHON_VERSION", "3.13")

    # Export the necessary environment variables
    os.environ["WK_TOKEN"] = WK_TOKEN
    os.environ["WK_URL"] = WK_URL

    # Note that pytest should be executed via `python -m`, since
    # this will ensure that the current directory is added to sys.path
    # (which is standard python behavior). This is necessary so that the imports
    # refer to the checked out (and potentially modified) code.
    pytest_cmd = [
        "uv",
        "run",
        "--all-extras",
        "--python",
        python_version,
        "-m",
        "pytest",
        "--suppress-no-test-exit-code",
        "-vv",
    ]

    # Run in parallel unless the caller picked their own worker count, with one
    # worker per core: the tests share a single small process pool, so the
    # workers don't oversubscribe the cores (8 workers on 8 cores are about 30%
    # faster than 4). Work is very unevenly distributed across the suite, so
    # worksteal matters. Not in `addopts`, so a bare `pytest` stays in-process.
    if not any(a.startswith(("-n", "--numprocesses")) for a in args):
        workers = max(2, os.cpu_count() or 4)
        pytest_cmd += ["-n", str(workers), "--dist", "worksteal"]

    # --no-webknossos: don't start the local webknossos, for runs without the tests that
    # need it (these are marked skip_on_windows, because Windows can't run it).
    no_webknossos = "--no-webknossos" in args
    args = [a for a in args if a != "--no-webknossos"]

    if IS_WINDOWS or no_webknossos:
        run_pytest(pytest_cmd + args)
    else:
        with local_test_wk():
            run_pytest(pytest_cmd + args)


if __name__ == "__main__":
    snapshot_command = None
    args = sys.argv[1:]

    main(args)
