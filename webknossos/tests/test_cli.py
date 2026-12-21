"""This module contains tests for the WEBKNOSSOS CLI."""

import json
import os
import random
import subprocess
import sys
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from math import ceil
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

import numpy as np
import pytest
import tensorstore as ts
from cluster_tools import SequentialExecutor, get_executor
from PIL import Image
from typer.testing import CliRunner
from upath import UPath

from tests.constants import (
    REMOTE_TESTOUTPUT_DIR,
    S3_PORT,
    S3_ROOT_PASSWORD,
    S3_ROOT_USER,
    TESTDATA_DIR,
)
from tests.data_fixtures import (
    write_tiffs_with_different_shapes,
)
from webknossos import BoundingBox, DataFormat, Dataset, Mag, NDBoundingBox, Vec3Int
from webknossos.cli import _utils as cli_utils
from webknossos.cli.convert_raw import convert_raw
from webknossos.cli.export_as_tiff import _apply_mapping, _make_tiff_name
from webknossos.cli.main import app
from webknossos.dataset._utils.tensorstore_helpers import (
    open_zarr3_array,
    write_zarr3_array,
)
from webknossos.dataset.dataset import PROPERTIES_FILE_NAME
from webknossos.dataset.defaults import DEFAULT_CHUNK_SHAPE
from webknossos.utils import copytree

runner = CliRunner()


@contextmanager
def tmp_cwd() -> Generator[None]:
    """Creates a temporary working directory to test side effects."""

    prev_cwd = os.getcwd()
    with TemporaryDirectory() as new_cwd:
        os.chdir(new_cwd)
        try:
            yield
        finally:
            os.chdir(prev_cwd)


pytestmark = pytest.mark.usefixtures("moto_server")


@pytest.fixture(autouse=True)
def cli_runs_jobs_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs the multiprocessing jobs of in-process CLI commands sequentially, but pickled.

    Otherwise every command starts a pool of cpu_count() processes, which each
    import webknossos first. The commands of the subprocess tests still start
    their own pool.
    """
    original = cli_utils.get_executor_for_args

    def get_executor_for_args(
        *,
        jobs: int | None,
        distribution_strategy: cli_utils.DistributionStrategy,
        job_resources: dict | None,
    ) -> AbstractContextManager:
        if (
            distribution_strategy == cli_utils.DistributionStrategy.MULTIPROCESSING
            and job_resources is None
        ):
            return get_executor("sequential_with_pickling")
        return original(
            jobs=jobs,
            distribution_strategy=distribution_strategy,
            job_resources=job_resources,
        )

    for name, module in list(sys.modules.items()):
        if name.startswith("webknossos.cli.") and hasattr(
            module, "get_executor_for_args"
        ):
            monkeypatch.setattr(module, "get_executor_for_args", get_executor_for_args)


def check_call(*args: str | int | UPath) -> None:
    try:
        subprocess.check_call([str(a) for a in args])
    except subprocess.CalledProcessError as err:
        print(f"Process failed with exit code {err.returncode}: `{args}`")
        raise err


def _tiff_cubing(out_path: UPath, data_format: DataFormat) -> None:
    in_path = TESTDATA_DIR / "tiff"

    check_call(
        "webknossos",
        "convert",
        "--jobs",
        2,
        "--no-downsample",
        "--voxel-size",
        "11.24,11.24,25",
        "--data-format",
        str(data_format),
        in_path,
        out_path,
    )

    assert (out_path / "tiff").exists()
    assert (out_path / "tiff" / "1").exists()


def test_tiff_cubing(tmp_upath: UPath) -> None:
    """Runs the installed CLI in a subprocess, which starts its own process pool."""
    _tiff_cubing(tmp_upath / "tiff_cubing", DataFormat.Zarr3)
    assert (tmp_upath / "tiff_cubing" / "tiff" / "1" / "zarr.json").exists()


def test_tiff_cubing_zarr_s3(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests zarr support when performing tiff cubing."""

    out_path = REMOTE_TESTOUTPUT_DIR / "tiff_cubing"
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", S3_ROOT_PASSWORD)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", S3_ROOT_USER)
    monkeypatch.setenv("S3_ENDPOINT_URL", f"http://localhost:{S3_PORT}")

    random.seed(1)
    _tiff_cubing(out_path, DataFormat.Zarr3)

    assert (out_path / "tiff" / "1" / "zarr.json").exists()

    json_a = json.loads((out_path / PROPERTIES_FILE_NAME).read_bytes())
    json_fixture = json.loads(
        (TESTDATA_DIR / "tiff" / "datasource-properties.zarr-fixture.json").read_bytes()
    )
    del json_a["id"]
    del json_fixture["id"]
    assert json_a == json_fixture


def test_main() -> None:
    """Tests the functionality of the webknossos command."""

    result_without_args = runner.invoke(app, [])
    # Exit code is 2 with recent typer versions
    assert result_without_args.exit_code in (0, 2)
    assert "Usage:" in result_without_args.output


def test_check_equality() -> None:
    """Tests the functionality of check_equality subcommand."""

    result_without_args = runner.invoke(app, ["check-equality"])
    assert result_without_args.exit_code == 2

    result = runner.invoke(
        app,
        [
            "check-equality",
            str(TESTDATA_DIR / "simple_wkw_dataset"),
            str(TESTDATA_DIR / "simple_wkw_dataset"),
        ],
    )
    assert result.exit_code == 0, result.stdout
    assert (
        f"The datasets {str(TESTDATA_DIR / 'simple_wkw_dataset')} and "
        f"{str(TESTDATA_DIR / 'simple_wkw_dataset')} are equal"
        in result.stdout.replace("\n", "")
    )


def test_copy_dataset(tmp_upath: UPath) -> None:
    """Tests the functionality of copy_dataset subcommand."""

    result_without_args = runner.invoke(app, ["copy-dataset"])
    assert result_without_args.exit_code == 2

    result = runner.invoke(
        app,
        [
            "copy-dataset",
            str(TESTDATA_DIR / "simple_wkw_dataset"),
            str(tmp_upath / "simple_wkw_dataset"),
            "--data-format",
            "zarr3",
        ],
    )
    assert result.exit_code == 0
    # verify that data is
    target_ds = Dataset.open(tmp_upath / "simple_wkw_dataset")
    target_layer = target_ds.get_layer("color")
    assert target_layer.data_format == DataFormat.Zarr3
    assert Mag(1) in target_layer.mags

    result = runner.invoke(
        app,
        [
            "copy-dataset",
            str(TESTDATA_DIR / "simple_wkw_dataset"),
            str(tmp_upath / "simple_wkw_dataset"),
            "--data-format",
            "zarr3",
            "--exists-ok",
        ],
    )
    assert result.exit_code == 0


def test_check_not_equal() -> None:
    """Tests that the check_equality subcommand detects differing datasets."""

    with tmp_cwd():
        tmp_upath = UPath("testdata") / "simple_wkw_dataset"

        copytree(TESTDATA_DIR / "simple_wkw_dataset", tmp_upath)
        dataset = Dataset.open(tmp_upath)
        finest_mag = dataset.get_layer("color").get_finest_mag().read()
        finest_mag[1, 5, 7, 4] += 1
        dataset.get_layer("color").get_finest_mag().write(finest_mag)

        result = runner.invoke(
            app,
            [
                "check-equality",
                str(TESTDATA_DIR / "simple_wkw_dataset"),
                str(tmp_upath),
            ],
        )
        assert result.exit_code == 1, result.stdout
        assert (
            f"The datasets {str(TESTDATA_DIR / 'simple_wkw_dataset')} and "
            f"{str(TESTDATA_DIR / 'simple_wkw_dataset')} are equal"
            not in result.stdout.replace("\n", "")
        )


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_compress() -> None:
    """Tests the functionality of compress subcommand."""

    result_without_args = runner.invoke(app, ["compress"])
    assert result_without_args.exit_code == 2

    with tmp_cwd():
        wkw_path = TESTDATA_DIR / "simple_wkw_dataset"
        copytree(wkw_path, UPath("testdata") / "simple_wkw_dataset")

        result = runner.invoke(app, ["compress", "testdata/simple_wkw_dataset"])

        assert result.exit_code == 0, result.stdout


def test_compress_with_args() -> None:
    """Tests the functionality of compress subcommand."""

    with tmp_cwd():
        wkw_path = TESTDATA_DIR / "simple_wkw_dataset"
        copytree(wkw_path, UPath("testdata") / "simple_wkw_dataset")

        result = runner.invoke(
            app,
            [
                "compress",
                "--layer-name",
                "color",
                "--mag",
                "1",
                "testdata/simple_wkw_dataset",
            ],
        )

        assert result.exit_code == 0, result.stdout

        result_with_wrong_mag = runner.invoke(
            app,
            [
                "compress",
                "--layer-name",
                "color",
                "--mag",
                "2",
                "testdata/simple_wkw_dataset",
            ],
        )

        assert result_with_wrong_mag.exit_code == 1


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_convert() -> None:
    """Tests the functionality of convert subcommand."""

    result_without_args = runner.invoke(app, ["convert"])
    assert result_without_args.exit_code == 2

    with tmp_cwd():
        origin_path = TESTDATA_DIR / "tiff"
        wkw_path = UPath("wk_from_tiff_simple")

        result = runner.invoke(
            app,
            [
                "convert",
                "--voxel-size",
                "11.0,11.0,11.0",
                str(origin_path),
                str(wkw_path),
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert (wkw_path / PROPERTIES_FILE_NAME).exists()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_convert_single_file() -> None:
    """Tests the functionality of convert subcommand when given single file instead of directory."""

    with tmp_cwd():
        origin_path = TESTDATA_DIR / "tiff" / "test.0000.tiff"
        wkw_path = UPath("wk_from_tiff_single_file")

        result = runner.invoke(
            app,
            [
                "convert",
                "--voxel-size",
                "11.0,11.0,11.0",
                str(origin_path),
                str(wkw_path),
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert (wkw_path / PROPERTIES_FILE_NAME).exists()


def test_convert_with_all_params() -> None:
    """Tests the functionality of convert subcommand."""

    with tmp_cwd():
        origin_path = write_tiffs_with_different_shapes(
            UPath("tiff_with_different_shapes")
        )
        wkw_path = UPath(f"wk_from_{origin_path.name}")
        with pytest.warns(UserWarning, match="Some images are larger than expected,"):
            result = runner.invoke(
                app,
                [
                    "convert",
                    "--voxel-size",
                    "11.0,11.0,11.0",
                    "--data-format",
                    "wkw",
                    "--name",
                    "wk_from_tiff",
                    "--compress",
                    str(origin_path),
                    str(wkw_path),
                ],
            )

        assert result.exit_code == 0, result.stdout
        assert (wkw_path / PROPERTIES_FILE_NAME).exists()


def test_convert_raw() -> None:
    """Tests the functionality of convert-raw subcommand."""

    with tmp_cwd():
        origin_path = UPath("test.raw")
        origin_path.write_bytes(
            np.array([[0.2, 0.4], [0.6, 0.8]], dtype="float32").tobytes(order="F")
        )
        out_path = UPath(f"wk_from_{origin_path.name}")
        result = runner.invoke(
            app,
            [
                "convert-raw",
                "--voxel-size",
                "11.0,11.0,11.0",
                "--shape",
                "2,2,1",
                "--dtype",
                "uint8",
                "--source-dtype",
                "float32",
                "--rescale-min-max",
                "0.2,0.8",
                str(origin_path),
                str(out_path),
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert (out_path / PROPERTIES_FILE_NAME).exists()

        out_ds = Dataset.open(out_path)
        np.testing.assert_array_equal(
            out_ds.get_layer("color").get_finest_mag().read()[0],
            np.array([[[0], [85]], [[170], [255]]], dtype="uint8"),
        )


@pytest.mark.parametrize("order", ["C", "F"])
def test_convert_raw_from_remote_path_with_flips(
    tmp_upath: UPath, order: Literal["C", "F"]
) -> None:
    # Several shards with partial extents, so boxes do not cover whole rows.
    shape = (6, 5, 3)
    data = np.arange(np.prod(shape), dtype="uint16").reshape(shape)
    source_path = UPath(f"memory:///test_cli/{uuid4().hex}/test.raw")
    source_path.write_bytes(data.tobytes(order=order))

    try:
        mag_view = convert_raw(
            source_raw_path=source_path,
            target_path=tmp_upath / "ds",
            layer_name="color",
            source_dtype=np.dtype("uint16"),
            target_dtype=np.dtype("uint16"),
            shape=Vec3Int(shape),
            data_format=DataFormat.Zarr3,
            chunk_shape=Vec3Int(2, 2, 2),
            shard_shape=Vec3Int(4, 4, 2),
            order=order,
            flip_axes=(1, 3),
            # The in-memory file system is not shared with other processes.
            executor=SequentialExecutor(),
        )
    finally:
        source_path.unlink()

    np.testing.assert_array_equal(mag_view.read()[0], data[::-1, :, ::-1])


def test_convert_raw_rescale_min_max_clips() -> None:
    with tmp_cwd():
        origin_path = UPath("test.raw")
        origin_path.write_bytes(
            np.array([[-100, 250], [600, 1000]], dtype="int16").tobytes(order="F")
        )
        out_path = UPath(f"wk_from_{origin_path.name}")
        result = runner.invoke(
            app,
            [
                "convert-raw",
                "--voxel-size",
                "11.0,11.0,11.0",
                "--shape",
                "2,2,1",
                "--dtype",
                "uint8",
                "--source-dtype",
                "int16",
                "--rescale-min-max",
                "0,500",
                str(origin_path),
                str(out_path),
            ],
        )

        assert result.exit_code == 0, result.stdout
        np.testing.assert_array_equal(
            Dataset.open(out_path).get_layer("color").get_finest_mag().read()[0],
            np.array([[[0], [127]], [[255], [255]]], dtype="uint8"),
        )


def test_convert_raw_rescale_min_max_maps_nan_to_zero() -> None:
    with tmp_cwd():
        origin_path = UPath("test.raw")
        origin_path.write_bytes(
            np.array([[np.nan, 250], [600, -np.inf]], dtype="float32").tobytes(
                order="F"
            )
        )
        out_path = UPath(f"wk_from_{origin_path.name}")
        result = runner.invoke(
            app,
            [
                "convert-raw",
                "--voxel-size",
                "11.0,11.0,11.0",
                "--shape",
                "2,2,1",
                "--dtype",
                "uint8",
                "--source-dtype",
                "float32",
                "--rescale-min-max",
                "0,500",
                str(origin_path),
                str(out_path),
            ],
        )

        assert result.exit_code == 0, result.stdout
        np.testing.assert_array_equal(
            Dataset.open(out_path).get_layer("color").get_finest_mag().read()[0],
            np.array([[[0], [127]], [[255], [0]]], dtype="uint8"),
        )


@pytest.mark.parametrize("zarr_format", ["zarr", "zarr3"])
def test_convert_zarr(zarr_format: Literal["zarr", "zarr3"]) -> None:
    """Tests the functionality of convert-zarr subcommand."""

    with tmp_cwd():
        test_data = np.arange(32 * 32 * 32, dtype="uint16").reshape(32, 32, 32)

        origin_path = UPath("test.zarr")
        metadata = (
            {
                "shape": [32, 32, 32],
                "chunk_grid": {
                    "name": "regular",
                    "configuration": {"chunk_shape": [32, 32, 32]},
                },
                "data_type": "uint16",
            }
            if zarr_format == "zarr3"
            else {
                "shape": [32, 32, 32],
                "chunks": [32, 32, 32],
                "dtype": "<u2",
            }
        )

        ts.open(
            {
                "driver": zarr_format,
                "kvstore": {"driver": "file", "path": str(origin_path)},
                "metadata": metadata,
                "create": True,
            }
        ).result().write(test_data).result()

        out_path = UPath(f"wk_from_{origin_path.name}")
        result = runner.invoke(
            app,
            [
                "convert-zarr",
                "--voxel-size",
                "11.0,11.0,11.0",
                str(origin_path),
                str(out_path),
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert (out_path / PROPERTIES_FILE_NAME).exists()

        out_ds = Dataset.open(out_path)
        np.testing.assert_array_equal(
            out_ds.get_layer("color").get_finest_mag().read()[0],
            test_data,
        )


@pytest.mark.skip_on_windows
@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:9000/datasets/Organization_X/l4_sample/",
        "http://localhost:9000/datasets/Organization_X/l4_sample/view#512,512,16,0,1.3",
    ],
)
def test_download_dataset(url: str) -> None:
    """Tests the functionality of download subcommand."""

    result = runner.invoke(app, ["download"])
    assert result.exit_code == 2, result.stdout

    with tmp_cwd():
        result = runner.invoke(
            app,
            [
                "download",
                "--bbox",
                "0,0,0,5,5,5",
                "--mag",
                "8-8-1",
                "--url",
                url,
                "testoutput/",
            ],
        )
        assert result.exit_code == 0, result.stdout
        assert (UPath("testoutput") / PROPERTIES_FILE_NAME).exists()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_downsample_and_upsample() -> None:
    """Tests the functionality of downsample subcommand."""

    result_without_args = runner.invoke(app, ["downsample"])
    assert result_without_args.exit_code == 2

    with tmp_cwd():
        wkw_path = UPath("simple_wkw_dataset")
        copytree(TESTDATA_DIR / wkw_path, wkw_path)

        result_downsample = runner.invoke(app, ["downsample", str(wkw_path)])

        assert result_downsample.exit_code == 0
        assert (wkw_path / "color" / "1" / "z0" / "y0" / "x0.wkw").exists()
        assert (wkw_path / "color" / "2" / "z0" / "y0" / "x0.wkw").exists()
        assert (wkw_path / "color" / "4" / "z0" / "y0" / "x0.wkw").exists()

        Dataset.open(wkw_path).get_layer("color").delete_mag(1)

        assert not (wkw_path / "color" / "1" / "z0" / "y0" / "x0.wkw").exists()

        result_upsample = runner.invoke(
            app, ["upsample", "--from-mag", "2", str(wkw_path)]
        )

        assert result_upsample.exit_code == 0
        assert (wkw_path / "color" / "1" / "z0" / "y0" / "x0.wkw").exists()


@pytest.mark.skip_on_windows
def test_upload() -> None:
    """Tests the functionality of upload subcommand."""

    result_without_args = runner.invoke(app, ["upload"])
    assert result_without_args.exit_code == 2

    result = runner.invoke(
        app,
        [
            "upload",
            "--dataset-name",
            "test_upload_cli",
            str(TESTDATA_DIR / "simple_wkw_dataset"),
        ],
    )
    assert result.exit_code == 0, result.stdout


@pytest.mark.skip_on_windows
def test_convert_upload_downsample() -> None:
    """Tests the functionality of convert --upload and downsample subcommand."""

    result_without_args = runner.invoke(app, ["convert", "--upload"])
    assert result_without_args.exit_code == 2

    with tmp_cwd():
        result = runner.invoke(
            app,
            [
                "convert",
                "--upload",
                "--voxel-size",
                "11.24,11.24,25",
                "--no-downsample",
                "--name",
                "test_remote_convert",
                "--transfer-mode",
                "copy",
                str(TESTDATA_DIR / "tiff"),
            ],
        )
        assert result.exit_code == 0, result.stdout

    result_without_args = runner.invoke(app, ["downsample"])
    assert result_without_args.exit_code == 2

    result = runner.invoke(
        app,
        [
            "downsample",
            "--jobs",
            "2",
            "--coarsest-mag",
            "2-2-1",
            "--transfer-mode",
            "copy",
            "http://localhost:9000/datasets/Organization_X/test_remote_convert",
        ],
    )
    assert result.exit_code == 0, result.stdout


def test_apply_mapping(tmp_path: UPath) -> None:
    """Tests the segment-to-agglomerate mapping helper."""
    # mapping[0] = 0 (background), mapping[1..4] → agglomerate IDs
    mapping_data = np.array([0, 10, 10, 20, 20], dtype=np.uint32)
    mapping_path = UPath(tmp_path) / "segment_to_agglomerate"
    write_zarr3_array(
        mapping_path,
        mapping_data,
        target_chunk_size_bytes=1024,
        target_shard_size_bytes=1024 * 1024,
    )
    mapping_array = open_zarr3_array(mapping_path)

    # normal segment IDs: 1→10, 2→10, 3→20, 4→20
    data = np.array([[[[1, 2], [3, 4]]]], dtype=np.uint32)
    result = _apply_mapping(data, mapping_array)
    np.testing.assert_array_equal(result, [[[[10, 10], [20, 20]]]])
    assert result.dtype == np.uint32

    # background (0) stays 0
    data_bg = np.array([[[[0, 1]]]], dtype=np.uint32)
    result_bg = _apply_mapping(data_bg, mapping_array)
    np.testing.assert_array_equal(result_bg, [[[[0, 10]]]])

    # out-of-bounds segment IDs map to 0
    data_oob = np.array([[[[5, 99]]]], dtype=np.uint32)
    result_oob = _apply_mapping(data_oob, mapping_array)
    np.testing.assert_array_equal(result_oob, [[[[0, 0]]]])


def test_export_tiff_stack(tmp_upath: UPath) -> None:
    """Tests export of a tiff stack."""

    source_path = TESTDATA_DIR / "simple_wkw_dataset"
    destination_path = tmp_upath / "simple_wkw_dataset_tiff"
    bbox = BoundingBox((4, 4, 10), (20, 20, 14))

    result = runner.invoke(
        app,
        [
            "export-as-tiff",
            "--layer-name",
            "color",
            "--name",
            "test_export",
            "--bbox",
            "4,4,10,20,20,14",
            "--mag",
            "1",
            str(source_path),
            str(destination_path),
        ],
    )

    assert result.exit_code == 0, result.stdout

    test_mag_view = Dataset.open(source_path).get_layer("color").get_mag("1")

    for data_slice_index in range(bbox.size.z):
        slice_bbox = BoundingBox(
            (bbox.topleft.x, bbox.topleft.y, bbox.topleft.z + data_slice_index),
            (bbox.size.x, bbox.size.y, 1),
        )
        tiff_path = destination_path / _make_tiff_name("test_export", data_slice_index)

        assert tiff_path.is_file(), f"Expected a tiff to be written at: {tiff_path}."

        with tiff_path.open("rb") as f:
            test_image = np.array(Image.open(f)).T

        correct_image = test_mag_view.read(
            absolute_offset=slice_bbox.topleft, size=slice_bbox.size
        )
        correct_image = np.squeeze(correct_image)

        np.testing.assert_array_equal(
            correct_image,
            test_image,
            f"The tiff file {tiff_path} that was written is not equal to the original wkw_file.",
        )


def test_export_tiff_stack_nd_layer(tmp_upath: UPath) -> None:
    """Tests export of a layer whose array is stored as (c, t, x, y, z)."""

    source_path = tmp_upath / "nd_dataset"
    destination_path = tmp_upath / "nd_dataset_tiff"
    nd_bbox = NDBoundingBox(
        (0, 0, 0, 0, 0),
        (1, 1, 16, 16, 8),
        axes=("c", "t", "x", "y", "z"),
        index=(0, 1, 2, 3, 4),
    )
    data = np.random.default_rng(0).integers(0, 255, (1, 1, 16, 16, 8), dtype="uint8")
    layer = Dataset(source_path, voxel_size=(11, 11, 25)).add_layer(
        "color", "color", dtype="uint8", data_format="zarr3", bounding_box=nd_bbox
    )
    layer.add_mag(1).write(data=data, absolute_bounding_box=nd_bbox)
    assert layer.get_mag(1).info.bounding_box.axes == ("c", "t", "x", "y", "z")

    result = runner.invoke(
        app,
        [
            "export-as-tiff",
            "--layer-name",
            "color",
            "--bbox",
            "2,4,1,8,10,5",
            str(source_path),
            str(destination_path),
        ],
    )

    assert result.exit_code == 0, result.stdout
    for slice_index in range(5):
        with (destination_path / _make_tiff_name("", slice_index)).open("rb") as f:
            test_image = np.array(Image.open(f)).T
        np.testing.assert_array_equal(
            test_image, data[0, 0, 2:10, 4:14, 1 + slice_index]
        )


def test_export_tiff_stack_tile_size(tmp_upath: UPath) -> None:
    """Tests the tile size support of exporting a tiff stack."""

    source_path = TESTDATA_DIR / "simple_wkw_dataset"
    destination_path = tmp_upath / "simple_wkw_dataset_tile_size"
    bbox = BoundingBox((0, 0, 0), (24, 24, 5))

    result = runner.invoke(
        app,
        [
            "export-as-tiff",
            "--layer-name",
            "color",
            "--name",
            "test_export",
            "--bbox",
            bbox.to_csv(),
            "--mag",
            "1",
            "--tile-size",
            "17,17",
            str(source_path),
            str(destination_path),
        ],
    )

    assert result.exit_code == 0, result.stdout

    tile_bbox = BoundingBox(bbox.topleft, (17, 17, 1))
    test_mag_view = Dataset.open(source_path).get_layer("color").get_mag("1")

    for data_slice_index in range(bbox.size.z):
        for y_tile_index in range(ceil(bbox.size.y / tile_bbox.size.y)):
            for x_tile_index in range(ceil(bbox.size.x / tile_bbox.size.x)):
                tiff_path = (
                    destination_path
                    / f"{data_slice_index}"
                    / f"{y_tile_index + 1}"
                    / f"{x_tile_index + 1}.tiff"
                )

                assert tiff_path.is_file(), (
                    f"Expected a tiff to be written at: {tiff_path}."
                )

                with tiff_path.open("rb") as f:
                    test_image = np.array(Image.open(f)).T

                correct_image = test_mag_view.read(
                    absolute_offset=(
                        tile_bbox.topleft.x + tile_bbox.size.x * x_tile_index,
                        tile_bbox.topleft.y + tile_bbox.size.y * y_tile_index,
                        tile_bbox.topleft.z + data_slice_index,
                    ),
                    size=tile_bbox.size,
                )

                correct_image = np.squeeze(correct_image)

                np.testing.assert_array_equal(
                    correct_image,
                    test_image,
                    f"The tiff file {tiff_path} that was written "
                    f"is not equal to the original wkw_file.",
                )


def test_export_tiff_stack_tiles_per_dimension(tmp_upath: UPath) -> None:
    """Tests the tiles per dimension support when exporting a tiff stack."""

    source_path = TESTDATA_DIR / "simple_wkw_dataset"
    destination_path = tmp_upath / "simple_wkw_dataset_tiles_per_dimension"
    bbox = BoundingBox((0, 0, 0), (24, 24, 5))

    result = runner.invoke(
        app,
        [
            "export-as-tiff",
            "--layer-name",
            "color",
            "--name",
            "test_export",
            "--bbox",
            bbox.to_csv(),
            "--mag",
            "1",
            "--tiles-per-dimension",
            "3,3",
            str(source_path),
            str(destination_path),
        ],
    )

    assert result.exit_code == 0, result.stdout

    tile_bbox = BoundingBox(bbox.topleft, (8, 8, 1))
    test_mag_view = Dataset.open(source_path).get_layer("color").get_mag("1")

    for data_slice_index in range(bbox.size.z):
        for y_tile_index in range(ceil(bbox.size.y / tile_bbox.size.y)):
            for x_tile_index in range(ceil(tile_bbox.size.x / tile_bbox.size.x)):
                tiff_path = (
                    destination_path
                    / f"{data_slice_index}"
                    / f"{y_tile_index + 1}"
                    / f"{x_tile_index + 1}.tiff"
                )

                assert tiff_path.is_file(), (
                    f"Expected a tiff to be written at: {tiff_path}."
                )

                with tiff_path.open("rb") as f:
                    test_image = np.array(Image.open(f)).T

                correct_image = test_mag_view.read(
                    absolute_offset=(
                        tile_bbox.topleft.x + tile_bbox.size.x * x_tile_index,
                        tile_bbox.topleft.y + tile_bbox.size.y * y_tile_index,
                        tile_bbox.topleft.z + data_slice_index,
                    ),
                    size=tile_bbox.size,
                )

                correct_image = np.squeeze(correct_image)

                np.testing.assert_array_equal(
                    correct_image,
                    test_image,
                    f"The tiff file {tiff_path} that was written is not equal to the original wkw_file.",
                )


@pytest.mark.parametrize("use_compression", [True, False])
def test_merge_fallback_no_fallback_layer(
    tmp_upath: UPath, use_compression: bool
) -> None:
    from zipfile import ZIP_DEFLATED, ZipFile
    from zlib import Z_BEST_SPEED

    import webknossos.annotation
    from webknossos import SEGMENTATION_CATEGORY, Annotation, Skeleton

    fallback_layer_data = np.ones((64, 64, 64), dtype=np.uint8)

    fallback_mag = (
        Dataset(tmp_upath / "fallback_dataset", (11.24, 11.24, 25))
        .add_layer(
            "fallback_layer",
            SEGMENTATION_CATEGORY,
            dtype=fallback_layer_data.dtype,
            data_format=DataFormat.WKW,
        )
        .add_mag(
            1,
            chunk_shape=DEFAULT_CHUNK_SHAPE,
            shard_shape=DEFAULT_CHUNK_SHAPE,
            compress=use_compression,
        )
    )

    fallback_mag.write(
        absolute_offset=(0,) * 3, data=fallback_layer_data, allow_resize=True
    )

    annotation_zip_path = tmp_upath / "annotation.zip"
    annotation_data = np.ones((32, 32, 32), dtype=fallback_layer_data.dtype) * 2
    voxel_size = (11.24, 11.24, 25)

    topleft = (32,) * 3

    tmp_dataset = Dataset(tmp_upath / "tmp_dataset", voxel_size)
    largest_segment_id = int(annotation_data.max())

    tmp_layer = tmp_dataset.add_layer(
        "Volume",
        SEGMENTATION_CATEGORY,
        data_format=DataFormat.WKW,
        dtype=annotation_data.dtype,
        largest_segment_id=largest_segment_id,
    )

    mag1 = tmp_layer.add_mag(
        1,
        chunk_shape=DEFAULT_CHUNK_SHAPE,
        shard_shape=DEFAULT_CHUNK_SHAPE,
        compress=True,
    )

    mag1.write(absolute_offset=topleft, data=annotation_data, allow_resize=True)

    volume_layer_zip = tmp_upath / "data_Volume.zip"

    with ZipFile(
        str(volume_layer_zip),
        mode="x",
        compression=ZIP_DEFLATED,
        compresslevel=Z_BEST_SPEED,
    ) as zf:
        for dirname, _, files in os.walk(str(tmp_layer.path)):
            arcname = str(UPath(dirname).relative_to(tmp_layer.path))
            for filename in files:
                if filename.endswith(".wkw"):
                    zf.write(
                        os.path.join(dirname, filename),
                        os.path.join(arcname, filename),
                    )

    annotation = Annotation(
        name="test_annotation",
        skeleton=Skeleton(
            voxel_size=tmp_dataset.voxel_size,
            dataset_name=fallback_mag.layer.dataset.name,
        ),
    )

    annotation._volume_layers = [
        webknossos.annotation.VolumeLayer(  # pyrefly: ignore[missing-attribute]
            id=0,
            name=tmp_layer.name,
            fallback_layer_name=fallback_mag.layer.name,
            zip=volume_layer_zip,
            segments={},
            data_format=DataFormat.WKW,
            largest_segment_id=largest_segment_id,
            voxel_size=tmp_dataset.voxel_size,
        ),
    ]

    annotation.save(annotation_zip_path)

    target_dataset_path = tmp_upath / "merged_dataset"

    result = runner.invoke(
        app,
        [
            "merge-fallback",
            str(target_dataset_path),
            str(annotation_zip_path),
            str(tmp_upath),
        ],
    )

    assert result.exit_code == 0, result.stdout

    expected_data = fallback_layer_data
    expected_data[
        tuple(slice(t, t + s) for t, s in zip(topleft, annotation_data.shape))
    ] = annotation_data

    merged_data = (
        Dataset.open(target_dataset_path)
        .get_layer(fallback_mag.layer.name)
        .get_mag(1)
        .read()
        .squeeze(0)
    )

    np.testing.assert_array_equal(merged_data, expected_data)
