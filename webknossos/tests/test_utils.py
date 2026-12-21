import errno
import pickle
import threading
import time
from shutil import ignore_patterns
from typing import Any
from unittest.mock import Mock, patch

import pytest
from upath import UPath

from tests.utils import TestTemporaryDirectoryNonLocal
from webknossos.utils import (
    _strip_extended_path_prefix,
    call_with_retries,
    cheap_resolve,
    copytree,
    dump_path,
    enrich_path,
    get_rich_progress,
    named_partial,
)


def test_call_with_retries_success() -> None:
    """Test that a successful function call returns immediately."""
    mock_fn = Mock(return_value="success")

    result = call_with_retries(mock_fn)

    assert result == "success"
    mock_fn.call_count == 1  # Function called only once (direct success)


@patch("time.sleep")
def test_call_with_retries_success_with_retry(mock_sleep: Mock) -> None:
    """Test retry behavior when function succeeds after retryable failures."""
    mock_fn = Mock(
        side_effect=[
            Exception("Too Many Requests"),
            Exception("GatewayTimeout"),
            "success",
        ]
    )

    result = call_with_retries(mock_fn, num_retries=3, backoff_factor=2.0)

    assert result == "success"
    assert mock_fn.call_count == 3  # Called once for each try
    assert mock_sleep.call_count == 2  # Sleep called twice for retries


@patch("time.sleep")
def test_call_with_retries_failure_after_retry(mock_sleep: Mock) -> None:
    """Test retry behavior when function succeeds after retryable failures."""
    mock_fn = Mock(
        side_effect=[
            Exception("Too Many Requests"),
            Exception("GatewayTimeout"),
            "success",
        ]
    )

    with pytest.raises(Exception):
        call_with_retries(mock_fn, num_retries=2, backoff_factor=2.0)

    assert mock_fn.call_count == 2
    assert (
        mock_sleep.call_count == 1
    )  # Sleep called once after the first failure but not after the second/last failure


@patch("time.sleep")
def test_call_with_retries_direct_failure(mock_sleep: Mock) -> None:
    """Test retry behavior when function succeeds after retryable failures."""
    mock_fn = Mock(
        side_effect=[
            RuntimeError("Non Retryable Runtime Error"),
            "success",
        ]
    )

    with pytest.raises(RuntimeError):
        call_with_retries(mock_fn, num_retries=5, backoff_factor=2.0)

    assert mock_fn.call_count == 1  # Only called once, no retries
    assert mock_sleep.call_count == 0  # Sleep not called since it failed immediately


@pytest.mark.parametrize(
    "exception",
    [
        OSError(errno.EIO, "We encountered an internal error. Please try again."),
        Exception(
            "An error occurred (InternalError) when calling the PutObject operation"
        ),
    ],
)
@patch("time.sleep", new=Mock())
def test_call_with_retries_retries_s3_internal_errors(exception: Exception) -> None:
    mock_fn = Mock(side_effect=[exception, "success"])

    assert call_with_retries(mock_fn, num_retries=3) == "success"
    assert mock_fn.call_count == 2


@patch("time.sleep", new=Mock())
def test_call_with_retries_retries_s3_internal_errors_with_any_message() -> None:
    exception = OSError(errno.EIO, "Could not perform authentication/authorisation")
    exception.__cause__ = Exception(
        "An error occurred (InternalError) when calling the PutObject operation: "
        "Could not perform authentication/authorisation"
    )
    mock_fn = Mock(side_effect=[exception, "success"])

    assert call_with_retries(mock_fn, num_retries=3) == "success"
    assert mock_fn.call_count == 2


@pytest.mark.parametrize(
    "exception",
    [
        PermissionError(errno.EACCES, "Access Denied"),
        ValueError("Internal error while decoding the chunk"),
    ],
)
@patch("time.sleep", new=Mock())
def test_call_with_retries_does_not_retry_other_errors(exception: Exception) -> None:
    mock_fn = Mock(side_effect=[exception])

    with pytest.raises(type(exception)):
        call_with_retries(mock_fn, num_retries=3)
    assert mock_fn.call_count == 1


def test_cheap_resolve_normalizes_relative_and_dots(tmp_upath: UPath) -> None:
    tmp_upath = UPath(tmp_upath.resolve())

    real_dir = tmp_upath / "real"
    real_dir.mkdir()

    # relative segments and `.`/`..` are normalized away
    dotted = real_dir / ".." / "real" / "." / "sub"
    assert cheap_resolve(dotted) == real_dir / "sub"

    # a relative path is made absolute
    assert cheap_resolve(UPath("real")).is_absolute()


@pytest.mark.skip_on_windows
def test_cheap_resolve_follows_symlinks(tmp_upath: UPath) -> None:
    tmp_upath = UPath(tmp_upath.resolve())

    real_dir = tmp_upath / "real"
    real_dir.mkdir()
    (real_dir / "sub").mkdir()

    # absolute symlink target
    abs_link = tmp_upath / "abs_link"
    abs_link.symlink_to(real_dir)
    assert cheap_resolve(abs_link / "sub") == real_dir / "sub"

    # relative symlink target
    rel_link = tmp_upath / "rel_link"
    rel_link.symlink_to(UPath("real"))
    assert cheap_resolve(rel_link / "sub") == real_dir / "sub"

    # symlink reached via a `..`-containing path
    dotted = tmp_upath / "abs_link" / ".." / "abs_link" / "sub"
    assert cheap_resolve(dotted) == real_dir / "sub"

    # multi-hop symlink chain
    chained_link = tmp_upath / "chained_link"
    chained_link.symlink_to(abs_link)
    assert cheap_resolve(chained_link / "sub") == real_dir / "sub"


@pytest.mark.skip_on_windows
def test_cheap_resolve_detects_symlink_loop(tmp_upath: UPath) -> None:
    tmp_upath = UPath(tmp_upath.resolve())

    link_a = tmp_upath / "a"
    link_b = tmp_upath / "b"
    link_a.symlink_to(link_b)
    link_b.symlink_to(link_a)

    with pytest.raises(OSError):
        cheap_resolve(link_a / "sub")


def test_cheap_resolve_nonexistent_path_is_not_strict(tmp_upath: UPath) -> None:
    tmp_upath = UPath(tmp_upath.resolve())

    path = tmp_upath / "does_not_exist" / "sub"
    assert cheap_resolve(path) == path


def test_strip_extended_path_prefix() -> None:
    assert _strip_extended_path_prefix("\\\\?\\C:\\Users\\foo") == "C:\\Users\\foo"
    assert (
        _strip_extended_path_prefix("\\\\?\\UNC\\server\\share\\foo")
        == "\\\\server\\share\\foo"
    )
    assert _strip_extended_path_prefix("C:\\Users\\foo") == "C:\\Users\\foo"
    assert _strip_extended_path_prefix("/home/foo") == "/home/foo"


def test_dump_path(tmp_upath: UPath) -> None:
    tmp_upath = UPath(tmp_upath.resolve())

    # relative enclosed
    dataset_path = tmp_upath / "test_dataset"
    path = dataset_path / "test.txt"
    assert dump_path(path, dataset_path) == "./test.txt"

    # relative not enclosed
    dataset_path = tmp_upath / "test_dataset"
    path = dataset_path / ".." / "test_dataset2" / "test.txt"
    assert (
        dump_path(path, dataset_path)
        == f"{tmp_upath.as_posix()}/test_dataset2/test.txt"
    )

    # dataset path with ..
    dataset_path = tmp_upath / "test_dataset" / ".." / "test_dataset2"
    path = tmp_upath / "test_dataset" / "test.txt"
    assert (
        dump_path(path, dataset_path) == f"{tmp_upath.as_posix()}/test_dataset/test.txt"
    )

    dataset_path = tmp_upath / "test_dataset" / ".." / "test_dataset2"
    path = tmp_upath / "test_dataset2" / "test.txt"
    assert dump_path(path, dataset_path) == "./test.txt"

    # dataset path is a prefix
    dataset_path = tmp_upath / "test_dataset"
    path = tmp_upath / "test_dataset_longer" / "test.txt"
    assert (
        dump_path(path, dataset_path)
        == f"{tmp_upath.as_posix()}/test_dataset_longer/test.txt"
    )

    # s3 non relative
    dataset_path = tmp_upath / "test_dataset"
    path = UPath(
        "s3://bucket/test.txt",
        endpoint_url="https://s3.amazonaws.com",
    )
    assert dump_path(path, dataset_path) == "s3://s3.amazonaws.com/bucket/test.txt"

    # s3 relative
    dataset_path = UPath(
        "s3://bucket/test_dataset",
        endpoint_url="https://s3.amazonaws.com",
    )
    path = dataset_path / "test.txt"
    assert dump_path(path, dataset_path) == "./test.txt"

    # s3 dataset path is a prefix
    dataset_path = UPath(
        "s3://bucket/test_dataset",
        endpoint_url="https://s3.amazonaws.com",
    )
    path = (
        UPath(
            "s3://bucket/test_dataset_longer",
            endpoint_url="https://s3.amazonaws.com",
        )
        / "test.txt"
    )
    assert (
        dump_path(path, dataset_path)
        == "s3://s3.amazonaws.com/bucket/test_dataset_longer/test.txt"
    )

    # s3 with ..
    dataset_path = UPath(
        "s3://bucket/test_dataset",
        endpoint_url="https://s3.amazonaws.com",
    )
    path = dataset_path / ".." / "test_dataset2" / "test.txt"
    assert (
        dump_path(path, dataset_path)
        == "s3://s3.amazonaws.com/bucket/test_dataset2/test.txt"
    )

    path = dataset_path / ".." / "test_dataset2" / "test.txt"
    assert (
        dump_path(path, dataset_path)
        == "s3://s3.amazonaws.com/bucket/test_dataset2/test.txt"
    )

    path = dataset_path / ".." / "test_dataset" / "test.txt"
    assert dump_path(path, dataset_path) == "./test.txt"

    # s3 dataset with ..
    dataset_path = (
        UPath(
            "s3://bucket/test_dataset",
            endpoint_url="https://s3.amazonaws.com",
        )
        / ".."
        / "test_dataset2"
    )
    path = dataset_path / "test.txt"
    assert dump_path(path, dataset_path) == "./test.txt"

    path = UPath(
        "s3://bucket/test_dataset/test.txt",
        endpoint_url="https://s3.amazonaws.com",
    )
    assert (
        dump_path(path, dataset_path)
        == "s3://s3.amazonaws.com/bucket/test_dataset/test.txt"
    )

    path = (
        UPath(
            "s3://bucket/",
            endpoint_url="https://s3.amazonaws.com",
        )
        / "test_dataset2"
        / "test.txt"
    )
    assert dump_path(path, dataset_path) == "./test.txt"


def test_copytree_with_ignore() -> None:
    # use in-memory fs to demonstrate functionality with non-local UPaths
    with TestTemporaryDirectoryNonLocal() as tmp_dir:
        """
        Folder structure:
        tmp_dir/
            src/
                file1.txt
                file2.log --> X
                subdir/
                    file3.txt
                    file4.log --> X
                subdir2/ --> X
                    file5.txt
        """
        src_dir = tmp_dir / "src"
        src_dir.mkdir()

        (src_dir / "file1.txt").write_text("File 1")
        (src_dir / "file2.log").write_text("File 2")
        (src_dir / "subdir").mkdir()
        (src_dir / "subdir" / "file3.txt").write_text("File 3")
        (src_dir / "subdir" / "file4.log").write_text("File 4")
        (src_dir / "subdir2").mkdir()
        (src_dir / "subdir2" / "file5.txt").write_text("File 5")

        dst_dir = tmp_dir / "dst"

        copytree(src_dir, dst_dir, ignore=ignore_patterns("*.log", "subdir2"))

        # txt files should have been copied
        assert (dst_dir / "file1.txt").exists()
        assert (dst_dir / "subdir" / "file3.txt").exists()

        # log files should have been ignored
        assert not (dst_dir / "file2.log").exists()
        assert not (dst_dir / "subdir" / "file4.log").exists()

        # subdir2 should have been ignored entirely
        assert not (dst_dir / "subdir2").exists()


@pytest.mark.parametrize(
    "s3_path,env",
    [
        ("s3://example.com/bucket/path/to/file", "EXAMPLE_COM__BUCKET__PATH__TO__FILE"),
        ("s3://example.com/bucket/path/to/file", "EXAMPLE_COM__BUCKET__PATH__TO"),
        ("s3://example.com/bucket/path/to/file", "EXAMPLE_COM__BUCKET"),
        ("s3://example.com/bucket/path/to/file", "EXAMPLE_COM"),
        ("s3://example.com/bucket/", "EXAMPLE_COM__BUCKET"),
        ("s3://example.com/bucket/", "EXAMPLE_COM"),
        ("s3://example.com/bucket", "EXAMPLE_COM__BUCKET"),
        ("s3://example.com/bucket", "EXAMPLE_COM"),
        ("s3://localhost:5000/bucket/path/to/file", "LOCALHOST_5000"),
        (
            "s3://my-endpoint.com/my-bucket/path/to/file",
            "MY_ENDPOINT_COM__MY_BUCKET__PATH__TO__FILE",
        ),
        ("s3://my-endpoint.com/my-bucket/path/to/file", "MY_ENDPOINT_COM__MY_BUCKET"),
    ],
)
def test_enrich_path_aws_credentials(
    s3_path: str, env: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(f"AWS_ACCESS_KEY_ID__{env}", "access_key")
    monkeypatch.setenv(f"AWS_SECRET_ACCESS_KEY__{env}", "secret_key")
    upath = enrich_path(s3_path)
    assert upath.protocol == "s3"
    assert upath.storage_options["key"] == "access_key"
    assert upath.storage_options["secret"] == "secret_key"


@pytest.mark.parametrize(
    "s3_path,env",
    [
        ("s3://ex.com/bucket/path/to/file", "EXAMPLE_COM__BUCKET__PATH__TO__FILE"),
        (
            "s3://example.com/bucket/path/to/file",
            "EXAMPLE_COM__BUCKET__PATH__TO__OTHER",
        ),
        ("s3://example.com/buck/path/to/file", "EXAMPLE_COM__BUCKET"),
        ("s3://example.com/bucket/path/to/file", "EXAMPLE"),
        ("s3://example.com/bucket/", "EXAMPLE_COM__BUCK"),
        ("s3://localhost:5000/bucket/path/to/file", "LOCALHOST"),
        ("s3://localhost/bucket/path/to/file", "LOCALHOST_5000"),
        ("s3://localhost:6000/bucket/path/to/file", "LOCALHOST_5000"),
    ],
)
def test_enrich_path_aws_credentials_fail(
    s3_path: str, env: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(f"AWS_ACCESS_KEY_ID__{env}", "access_key")
    monkeypatch.setenv(f"AWS_SECRET_ACCESS_KEY__{env}", "secret_key")
    upath = enrich_path(s3_path)
    assert upath.protocol == "s3"
    assert "key" not in upath.storage_options
    assert "secret" not in upath.storage_options


def test_enrich_path_aws_credentials_missing_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID__EXAMPLE_COM__BUCKET", "access_key")
    upath = enrich_path("s3://example.com/bucket/path/to/file")
    assert upath.protocol == "s3"
    assert "key" not in upath.storage_options
    assert "secret" not in upath.storage_options


def test_enrich_path_aws_credentials_empty_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID__EXAMPLE_COM__BUCKET", "")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY__EXAMPLE_COM__BUCKET", "secret_key")
    upath = enrich_path("s3://example.com/bucket/path/to/file")
    assert upath.protocol == "s3"
    assert "key" not in upath.storage_options
    assert "secret" not in upath.storage_options


def test_enrich_path_aws_credentials_bare_missing_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "access_key")
    upath = enrich_path("s3://example.com/bucket/path/to/file")
    assert upath.protocol == "s3"
    assert "key" not in upath.storage_options
    assert "secret" not in upath.storage_options


def _add(a: int, b: int = 2) -> int:
    return a + b


def test_named_partial_is_picklable() -> None:
    partial_func = named_partial(_add, 1)
    assert partial_func.__name__ == "_add"
    assert pickle.loads(pickle.dumps(partial_func))() == 3


def test_rich_progress_is_only_rendered_in_main_thread() -> None:
    assert get_rich_progress().disable is False

    disabled_in_thread: list[bool] = []
    thread = threading.Thread(
        target=lambda: disabled_in_thread.append(get_rich_progress().disable)
    )
    thread.start()
    thread.join()
    assert disabled_in_thread == [True]


def test_rich_progress_concurrent_use_from_threads() -> None:
    """Concurrent progress bars from several threads (and the main thread) must not
    raise `rich.errors.LiveError: Only one live display may be active at once`."""
    errors: list[Exception] = []

    def run() -> None:
        try:
            with get_rich_progress() as progress:
                task = progress.add_task("test", total=5)
                for _ in range(5):
                    time.sleep(0.01)
                    progress.update(task, advance=1)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    run()
    for thread in threads:
        thread.join()

    assert errors == []


def test_enrich_path_does_not_send_token() -> None:
    from webknossos.client.context import webknossos_context

    with webknossos_context(
        url="https://wk.example.com", token="secret", api_version=14
    ):
        upath = enrich_path("https://wk.example.com/data/zarr/ds/color/1")
    assert upath.storage_options["headers"] == {}


def test_http_upath_drops_token_on_cross_origin_redirect() -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from webknossos.utils import http_upath

    received_tokens: dict[str, str | None] = {}

    class TargetHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            received_tokens[self.path] = self.headers.get("X-Auth-Token")
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args: Any, **kwargs: Any) -> None:
            pass

    class RedirectHandler(TargetHandler):
        def do_GET(self) -> None:
            header = "URI" if self.path.endswith("-uri") else "Location"
            if self.path == "/same-origin":
                location = "/target"
            elif self.path.startswith("/cross-origin"):
                location = f"http://127.0.0.1:{other_server.server_port}/target"
            else:
                return super().do_GET()
            self.send_response(302)
            self.send_header(header, location)
            self.send_header("Content-Length", "0")
            self.end_headers()

    other_server = ThreadingHTTPServer(("127.0.0.1", 0), TargetHandler)
    server = ThreadingHTTPServer(("127.0.0.1", 0), RedirectHandler)
    threads = [threading.Thread(target=s.serve_forever) for s in (other_server, server)]
    for thread in threads:
        thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}"
        for path in ("/same-origin", "/cross-origin", "/cross-origin-uri"):
            received_tokens.clear()
            assert http_upath(f"{base_url}{path}", "secret").read_bytes() == b"ok"
            assert received_tokens == {
                "/target": "secret" if path == "/same-origin" else None
            }
    finally:
        for s in (other_server, server):
            s.shutdown()
            s.server_close()
        for thread in threads:
            thread.join()


@pytest.mark.parametrize(
    ("status", "code", "retried"),
    [
        (404, "NoSuchBucket", False),
        (403, "AccessDenied", False),
        (400, "RequestTimeout", True),
        (408, "RequestTimeout", True),
        (429, "SlowDown", True),
        (503, "ServiceUnavailable", True),
    ],
)
def test_s3fs_retries_only_transient_client_errors(
    status: int, code: str, retried: bool
) -> None:
    import s3fs
    from botocore.exceptions import ClientError

    from webknossos.utils import set_s3fs_retry_settings

    with patch.object(s3fs, "set_custom_error_handler") as set_handler:
        set_s3fs_retry_settings()
    handler = set_handler.call_args.args[0]
    response: Any = {
        "Error": {"Code": code},
        "ResponseMetadata": {"HTTPStatusCode": status},
    }
    error = ClientError(response, "GetObject")
    assert handler(error) is retried
