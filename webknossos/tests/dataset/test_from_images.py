import importlib
import json
import warnings
from collections.abc import Iterator
from shutil import copytree
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import mrcfile
import numpy as np
import pytest
from cluster_tools import SequentialExecutor
from PIL import Image
from tifffile import TiffFile, imwrite
from upath import UPath

from tests.constants import TESTDATA_DIR
from tests.data_fixtures import (
    create_synthetic_multi_timepoint_ims,
    download_wklibs_sample_archive,
    write_zarr_v3_array,
)
from webknossos.dataset import (
    CorruptImageError,
    Dataset,
    RemoteDataset,
    UnsupportedImageDataError,
    UnsupportedImageFormatError,
)
from webknossos.dataset._image_conversion.image_source import ReadOptions
from webknossos.dataset._image_conversion.mrc_image_source import MrcImageSource
from webknossos.dataset._image_conversion.tiff_slice_reader import TiffSliceReader
from webknossos.geometry import (
    C_AXIS,
    T_AXIS,
    X_AXIS,
    Y_AXIS,
    Z_AXIS,
    BoundingBox,
    Vec3Int,
    VecInt,
)

# These modules convert whole images at a time; collecting between tests keeps
# peak memory in check on CI runners.
pytestmark = pytest.mark.usefixtures("ensure_gc")


@pytest.fixture(autouse=True, scope="function")
def ignore_warnings() -> Iterator:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", module="webknossos", message=r"\[WARNING\]")
        yield


def test_compare_tifffile(tmp_upath: UPath) -> None:
    with SequentialExecutor() as executor:
        ds = Dataset.from_images(
            TESTDATA_DIR / "tiff",
            tmp_upath,
            (1, 1, 1),
            compress=True,
            layer_name="tiff_stack",
            layer_category="segmentation",
            shard_shape=(256, 256, 256),
            map_filepath_to_layer_name=Dataset.ConversionLayerMapping.ENFORCE_SINGLE_LAYER,
            executor=executor,
        )
    assert len(ds.layers) == 1
    assert "tiff_stack" in ds.layers
    data = ds.layers["tiff_stack"].get_finest_mag().read()[0, :, :]
    for z_index in range(0, data.shape[-1]):
        with (
            (TESTDATA_DIR / "tiff" / "test.0000.tiff").open("rb") as f,
            TiffFile(f) as tif_file,
        ):
            comparison_slice = tif_file.asarray().T
        np.testing.assert_array_equal(data[:, :, z_index], comparison_slice)


def test_ZCYX_tiff(tmp_upath: UPath) -> None:
    # Y > X is required to expose the bug: with Y <= X the wrong indexing silently
    # broadcasts channel-0 data into all channels instead of raising an error.
    data = np.random.randint(0, 1000, (5, 4, 7, 6), dtype="uint16")
    tif_path = tmp_upath / "test_ZCYX.tif"
    imwrite(str(tif_path), data, imagej=True)
    assert TiffFile(str(tif_path)).series[0].axes == "ZCYX"
    assert TiffFile(str(tif_path)).series[0].shape == (5, 4, 7, 6)
    assert len(TiffFile(str(tif_path)).pages) == 5 * 4  # Z*C
    assert TiffFile(str(tif_path)).pages[0].axes == "YX"

    with SequentialExecutor() as executor:
        ds = Dataset.from_images(
            tif_path,
            tmp_upath / "ds",
            (1, 1, 1),
            data_format="zarr3",
            executor=executor,
        )
    assert len(ds.layers) == 4
    assert ds.get_color_layers()[0].bounding_box.size == Vec3Int(x=6, y=7, z=5)


def test_imagej_virtual_stack_tiff(tmp_upath: UPath) -> None:
    # ImageJ virtual stacks store all frames contiguously after a single IFD
    # (series.is_truncated=True). series.pages only exposes that 1 IFD, so
    # reading any frame beyond index 0 used to raise IndexError.
    Z, Y, X = 8, 16, 12
    data = np.arange(Z * Y * X, dtype="uint16").reshape(Z, Y, X)
    tif_path = tmp_upath / "test_virtual_stack.tif"
    imwrite(str(tif_path), data, imagej=True, truncate=True, metadata={"axes": "ZYX"})

    t = TiffFile(str(tif_path))
    assert t.series[0].is_truncated, (
        "expected an ImageJ virtual stack (truncated series)"
    )
    assert len(t.pages) == 1, "expected exactly 1 real IFD"
    assert t.series[0].shape == (Z, Y, X)

    reader = TiffSliceReader(tif_path)
    reader.bundle_axes = [Y_AXIS, X_AXIS]
    reader.iter_axes = [Z_AXIS]

    assert reader.shape == (Z, Y, X)
    assert reader.slice_shape == (Y, X)

    for z in range(Z):
        np.testing.assert_array_equal(np.array(reader[z]), data[z])

    with SequentialExecutor() as executor:
        ds = Dataset.from_images(
            tif_path,
            tmp_upath / "ds",
            (1, 1, 1),
            executor=executor,
        )
    assert ds.get_color_layers()[0].bounding_box.size == Vec3Int(x=X, y=Y, z=Z)
    result = ds.get_color_layers()[0].get_finest_mag().read()[0]
    np.testing.assert_array_equal(result, data.transpose(2, 1, 0))


def test_tiff_with_several_unknown_axes(tmp_upath: UPath) -> None:
    # tifffile names every unidentified axis "Q", so a plain 4D array
    # decodes as "QQYX". The innermost one becomes z, the other one an
    # additional axis.
    Q, Z, Y, X = 3, 5, 16, 12
    data = np.arange(Q * Z * Y * X, dtype="uint8").reshape(Q, Z, Y, X)
    tif_path = tmp_upath / "test_unknown_axes.tif"
    imwrite(str(tif_path), data)
    assert TiffFile(str(tif_path)).series[0].axes == "QQYX"

    reader = TiffSliceReader(tif_path)
    assert reader.axes == ["q", Z_AXIS, Y_AXIS, X_AXIS]

    with SequentialExecutor() as executor:
        ds = Dataset.from_images(
            tif_path,
            tmp_upath / "ds",
            (1, 1, 1),
            executor=executor,
        )
    layer = ds.get_color_layers()[0]
    assert layer.bounding_box.get_shape("q") == Q
    assert layer.bounding_box.size_xyz == Vec3Int(x=X, y=Y, z=Z)
    for q in range(Q):
        result = layer.get_finest_mag().read(
            absolute_bounding_box=layer.bounding_box.with_bounds("q", q, 1)
        )
        assert result.shape == (1, 1, X, Y, Z)
        np.testing.assert_array_equal(result[0, 0], data[q].transpose(2, 1, 0))


def test_tiled_CZYX_tiff(tmp_upath: UPath) -> None:
    import tifffile as tifffile_module

    C, Z, Y, X = 3, 2, 32, 32
    tile = (16, 16)
    data = np.arange(C * Z * Y * X, dtype="uint16").reshape(C, Z, Y, X)
    tif_path = tmp_upath / "test_tiled_CZYX.tif"
    imwrite(str(tif_path), data, tile=tile, metadata={"axes": "CZYX"})

    assert TiffFile(str(tif_path)).series[0].axes == "CZYX"
    first_page = TiffFile(str(tif_path)).pages[0]
    assert isinstance(first_page, tifffile_module.TiffPage)
    assert first_page.is_tiled
    assert first_page.chunks == tile

    # Verify that reading z=0 only accesses the C pages for z=0, not pages from other z-slices.
    # With CZYX ordering (C=3, Z=2) pages are laid out as: c=0→[pg0,pg1], c=1→[pg2,pg3], c=2→[pg4,pg5]
    # so z=0 corresponds to pages 0, 2, 4 and z=1 to pages 1, 3, 5.
    reader = TiffSliceReader(tif_path)
    reader.bundle_axes = [C_AXIS, Y_AXIS, X_AXIS]
    reader.iter_axes = [Z_AXIS]

    pages_read: list[int] = []
    original_asarray = tifffile_module.TiffPage.asarray

    def tracking_asarray(self: tifffile_module.TiffPage, **kwargs: Any) -> np.ndarray:
        pages_read.append(self.index)
        return original_asarray(self, **kwargs)

    with patch.object(tifffile_module.TiffPage, "asarray", tracking_asarray):
        slice_z0 = np.array(reader[0])

    assert pages_read == [0, 2, 4], (
        f"Expected pages [0, 2, 4] for z=0, got {pages_read}"
    )
    assert slice_z0.shape == (C, Y, X)
    np.testing.assert_array_equal(slice_z0, data[:, 0, :, :])


def test_multiple_multitiffs(tmp_upath: UPath) -> None:
    with SequentialExecutor() as executor:
        ds = Dataset.from_images(
            download_wklibs_sample_archive("various_tiff_formats"),
            tmp_upath,
            (1, 1, 1),
            data_format="zarr3",
            layer_name="tiffs",
            executor=executor,
        )
    assert len(ds.layers) == 12

    expected_dtype_channels_size_per_layer = {
        "tiffs_test_CS.tif__channel0": (
            "uint8",
            1,
            VecInt(s=3, c=1, x=128, y=128, z=64),
        ),
        "tiffs_test_CS.tif__channel1": (
            "uint8",
            1,
            VecInt(s=3, c=1, x=128, y=128, z=64),
        ),
        "tiffs_test_CS.tif__channel2": (
            "uint8",
            1,
            VecInt(s=3, c=1, x=128, y=128, z=64),
        ),
        "tiffs_test_CS.tif__channel3": (
            "uint8",
            1,
            VecInt(s=3, c=1, x=128, y=128, z=64),
        ),
        "tiffs_test_CS.tif__channel4": (
            "uint8",
            1,
            VecInt(s=3, c=1, x=128, y=128, z=64),
        ),
        "tiffs_test_C.tif__channel0": ("uint8", 1, VecInt(c=1, x=128, y=128, z=64)),
        "tiffs_test_C.tif__channel1": ("uint8", 1, VecInt(c=1, x=128, y=128, z=64)),
        "tiffs_test_C.tif__channel2": ("uint8", 1, VecInt(c=1, x=128, y=128, z=64)),
        "tiffs_test_C.tif__channel3": ("uint8", 1, VecInt(c=1, x=128, y=128, z=64)),
        "tiffs_test_C.tif__channel4": ("uint8", 1, VecInt(c=1, x=128, y=128, z=64)),
        "tiffs_test_I.tif": ("uint32", 1, VecInt(c=1, x=64, y=128, z=64)),
        "tiffs_test_S.tif": ("uint16", 1, VecInt(s=3, c=1, x=128, y=128, z=64)),
    }

    for layer_name, layer in ds.layers.items():
        dtype, channels, size = expected_dtype_channels_size_per_layer[layer_name]
        assert layer.dtype == np.dtype(dtype)
        assert layer.num_channels == channels
        assert layer.normalized_bounding_box.size == size

        # Check that the zarr.json metadata is correct
        mag1 = layer.get_finest_mag()
        array_shape = json.loads((mag1.path / "zarr.json").read_bytes())["shape"]
        shard_aligned_bottomright = layer.normalized_bounding_box.with_bottomright_xyz(
            layer.bounding_box.bottomright_xyz.ceildiv(mag1.info.shard_shape)
            * mag1.info.shard_shape
        ).bottomright
        assert array_shape == shard_aligned_bottomright.to_list()


def test_default_shard_shape_is_capped_to_small_images(tmp_upath: UPath) -> None:
    # Compressed writes rewrite whole shards, so a shard much larger than the
    # image costs memory and time for every write.
    Z, Y, X = 40, 200, 100
    data = np.arange(Z * Y * X, dtype="uint8").reshape(Z, Y, X)
    tif_path = tmp_upath / "small.tif"
    imwrite(str(tif_path), data, metadata={"axes": "ZYX"})

    with SequentialExecutor() as executor:
        ds = Dataset.from_images(
            tif_path,
            tmp_upath / "ds",
            (1, 1, 1),
            data_format="zarr3",
            executor=executor,
        )
    mag1 = ds.get_color_layers()[0].get_finest_mag()
    assert mag1.info.shard_shape == Vec3Int(x=128, y=256, z=32)
    np.testing.assert_array_equal(mag1.read()[0], data.transpose(2, 1, 0))


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_rgb_image_creates_a_single_rgb_layer(tmp_upath: UPath, mode: str) -> None:
    # from_images() passes allow_multiple_layers=True, but the RGB channels of
    # an everyday image format still belong in one layer rather than being
    # split into grayscale ones — and an alpha channel is dropped, not turned
    # into a fourth layer.
    images = tmp_upath / "images"
    images.mkdir()
    data = np.zeros((8, 16, len(mode)), dtype="uint8")
    for channel in range(len(mode)):
        data[..., channel] = channel + 1
    Image.fromarray(data, mode=mode).save(str(images / "shot.png"))

    with SequentialExecutor() as executor:
        ds = Dataset.from_images(
            images, tmp_upath / "ds", (1, 1, 1), layer_name="color", executor=executor
        )

    assert set(ds.layers.keys()) == {"color"}
    layer = ds.get_layer("color")
    assert layer.num_channels == 3
    read = layer.get_finest_mag().read()
    for channel in range(3):
        assert (read[channel] == channel + 1).all()


def test_multi_channel_ims_creates_multiple_layers(tmp_upath: UPath) -> None:
    # brain_crop3.ims has 2 channels and no explicit channel is selected, so
    # ImsImageSource.get_layer_split_options() reports {"channel": [0, 1]} and
    # from_images() (which always passes allow_multiple_layers=True) should
    # split it into one layer per channel instead of picking just the first.
    ims_path = download_wklibs_sample_archive("brain_crop3.ims")

    with SequentialExecutor() as executor:
        ds = Dataset.from_images(
            ims_path,
            tmp_upath / "ds",
            (1, 1, 1),
            layer_name="brain",
            executor=executor,
        )

    assert set(ds.layers.keys()) == {"brain__channel0", "brain__channel1"}

    channel_data = {}
    for layer_name, layer in ds.layers.items():
        assert layer.dtype == np.dtype("uint16")
        assert layer.num_channels == 1
        assert layer.bounding_box.size.to_tuple() == (673, 635, 51)
        channel_data[layer_name] = layer.get_finest_mag().read()[0]

    # Sanity check the two layers actually hold different channel data,
    # rather than both being (accidentally) the same channel duplicated.
    assert not np.array_equal(
        channel_data["brain__channel0"], channel_data["brain__channel1"]
    )


def test_multi_channel_multi_timepoint_ims_creates_multiple_layers_with_t_axis(
    tmp_upath: UPath, monkeypatch: pytest.MonkeyPatch
) -> None:
    # from_images() always passes allow_multiple_layers=True internally, so a
    # multi-channel + multi-timepoint .ims file should split into one layer
    # per channel (via get_layer_split_options()'s {"channel": [...]} report),
    # each keeping its own "t" axis for all timepoints, rather than raising
    # the "multiple timepoints and multiple channels" ValueError that firing
    # on the unpinned from_images() discovery probe would otherwise cause.
    ims_path = tmp_upath / "synthetic_multi_t_multi_c.ims"
    create_synthetic_multi_timepoint_ims(
        ims_path, num_timepoints=2, num_channels=3, z=4, y=8, x=10
    )
    ims_image_source = importlib.import_module(
        "webknossos.dataset._image_conversion.ims_image_source"
    )
    monkeypatch.setattr(
        ims_image_source,
        "_read_ims_metadata_quietly",
        lambda _path: ((2, 3, 4, 8, 10), np.dtype("uint16")),
    )

    with SequentialExecutor() as executor:
        ds = Dataset.from_images(
            ims_path,
            tmp_upath / "ds",
            (1, 1, 1),
            layer_name="multi",
            executor=executor,
        )

    assert set(ds.layers.keys()) == {
        "multi__channel0",
        "multi__channel1",
        "multi__channel2",
    }
    for c in range(3):
        layer = ds.layers[f"multi__channel{c}"]
        assert layer.bounding_box.axes == (T_AXIS, C_AXIS, X_AXIS, Y_AXIS, Z_AXIS)
        assert layer.bounding_box.size.to_tuple() == (2, 1, 10, 8, 4)
        data = layer.get_finest_mag().read()  # (t, c, x, y, z)
        for t in range(2):
            assert (data[t, 0] == t * 100 + c).all()


def _open_mrc_chunked_images(mrc_path: UPath) -> MrcImageSource:
    return MrcImageSource(mrc_path, ReadOptions())


def test_mrc_chunked_images_metadata(tmp_upath: UPath) -> None:
    Z, Y, X = 5, 16, 32
    data = np.arange(Z * Y * X, dtype="float32").reshape(Z, Y, X)
    mrc_path = tmp_upath / "test.mrc"
    with mrcfile.new(str(mrc_path), overwrite=True) as mrc:
        mrc.set_data(data)

    reader = _open_mrc_chunked_images(mrc_path)

    assert reader.dtype == np.dtype("float32")
    assert reader.num_channels == 1
    assert reader.channel is None
    assert reader.get_layer_split_options() is None
    assert reader.expected_bbox.size_xyz.to_tuple() == (X, Y, Z)
    assert reader.expected_bbox.size.c == 1


def test_mrc_chunked_images_reopens_file_per_chunk(
    tmp_upath: UPath, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each copy_chunk_to_view() call must open the file itself (rather than
    # reusing a shared/cached handle), so no file handle crosses a
    # multiprocessing boundary between parallel jobs.
    Z, Y, X = 4, 8, 8
    data = np.zeros((Z, Y, X), dtype="uint16")
    mrc_path = tmp_upath / "test_reopen.mrc"
    with mrcfile.new(str(mrc_path), overwrite=True) as mrc:
        mrc.set_data(data)

    reader = _open_mrc_chunked_images(mrc_path)

    ds = Dataset(tmp_upath / "ds", (1, 1, 1))
    layer = ds.add_layer("mrc", category="color", dtype=reader.dtype)
    layer.bounding_box = reader.expected_bbox
    mag_view = layer.add_mag(1)

    open_count = 0
    original_open = type(mrc_path).open

    def counting_open(self: UPath, *args: Any, **kwargs: Any) -> Any:
        nonlocal open_count
        if self == mrc_path:
            open_count += 1
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(type(mrc_path), "open", counting_open)
    for z in range(Z):
        bbox = BoundingBox((0, 0, z), (X, Y, 1)).normalize_axes(1)
        reader.copy_chunk_to_view(bbox, mag_view=mag_view, dtype=None)

    assert open_count == Z, (
        f"Expected the MRC file to be opened {Z} times (once per chunk), got {open_count}"
    )


@pytest.mark.parametrize("shape", [(5, 16, 32), (16, 32)])
def test_mrc_chunked_images_reads_remote_file(
    tmp_upath: UPath, shape: tuple[int, ...]
) -> None:
    data = np.arange(np.prod(shape), dtype="int16").reshape(shape)
    local_path = tmp_upath / "test.mrc"
    with mrcfile.new(str(local_path), overwrite=True) as mrc:
        mrc.set_data(data)
        mrc.set_extended_header(np.zeros(3, dtype="V40"))  # shifts the data
    remote_path = UPath(f"memory:///test_from_images/{uuid4().hex}/test.mrc")
    remote_path.write_bytes(local_path.read_bytes())

    try:
        reader = _open_mrc_chunked_images(remote_path)
        assert reader.dtype == np.dtype("int16")
        block = reader._read_source_box(
            timepoint=0, z=slice(0, 1), y=slice(3, 9), x=slice(5, 30)
        )
        expected = data[:1] if len(shape) == 3 else data[np.newaxis]
        np.testing.assert_array_equal(block[0], expected[:, 3:9, 5:30])
        # The in-memory file is writable, so this catches the reader
        # writing anything back.
        assert remote_path.read_bytes() == local_path.read_bytes()
    finally:
        remote_path.unlink()


def test_mrc_truncated_file_is_corrupt(tmp_upath: UPath) -> None:
    mrc_path = tmp_upath / "truncated.mrc"
    with mrcfile.new(str(mrc_path), overwrite=True) as mrc:
        mrc.set_data(np.zeros((4, 8, 8), dtype="uint16"))
    mrc_path.write_bytes(mrc_path.read_bytes()[:-1])

    with pytest.raises(CorruptImageError):
        _open_mrc_chunked_images(mrc_path)


def _write_mrc(path: UPath, data: np.ndarray) -> bytes:
    with mrcfile.new(str(path), overwrite=True) as mrc:
        mrc.set_data(data)
    return path.read_bytes()


@pytest.mark.parametrize("byte_order", ["<", ">"])
@pytest.mark.parametrize("dtype", ["i1", "i2", "u2", "f2", "f4", "c8"])
def test_mrc_reads_every_mode_and_byte_order(
    tmp_upath: UPath, byte_order: str, dtype: str
) -> None:
    data = (np.arange(3 * 4 * 5) % 100).astype(byte_order + dtype).reshape(3, 4, 5)
    mrc_path = tmp_upath / "test.mrc"
    _write_mrc(mrc_path, data)

    reader = _open_mrc_chunked_images(mrc_path)
    assert reader.dtype == np.dtype(dtype)
    block = reader._read_source_box(
        timepoint=0, z=slice(0, 3), y=slice(1, 3), x=slice(0, 5)
    )
    assert block.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(block[0], data[:, 1:3])


def test_mrc_wrong_machine_stamp(tmp_upath: UPath) -> None:
    data = np.arange(2 * 3 * 4, dtype=">i2").reshape(2, 3, 4)
    mrc_path = tmp_upath / "test.mrc"
    contents = bytearray(_write_mrc(mrc_path, data))
    contents[212:216] = b"\x44\x44\x00\x00"  # claims little-endian
    mrc_path.write_bytes(bytes(contents))

    reader = _open_mrc_chunked_images(mrc_path)
    block = reader._read_source_box(
        timepoint=0, z=slice(0, 2), y=slice(0, 3), x=slice(0, 4)
    )
    np.testing.assert_array_equal(block[0], data)


def test_mrc_unknown_mode_is_corrupt(tmp_upath: UPath) -> None:
    mrc_path = tmp_upath / "test.mrc"
    contents = bytearray(_write_mrc(mrc_path, np.zeros((2, 3, 4), dtype="<i2")))
    contents[12:16] = (3).to_bytes(4, "little")  # complex int16, unsupported
    mrc_path.write_bytes(bytes(contents))

    with pytest.raises(CorruptImageError):
        _open_mrc_chunked_images(mrc_path)


def test_mrc_volume_stack_is_unsupported(tmp_upath: UPath) -> None:
    mrc_path = tmp_upath / "test.mrc"
    with mrcfile.new(str(mrc_path), overwrite=True) as mrc:
        mrc.set_data(np.zeros((2, 3, 4, 5), dtype="<i2"))

    with pytest.raises(UnsupportedImageDataError):
        _open_mrc_chunked_images(mrc_path)


def test_no_slashes_in_layername(tmp_upath: UPath) -> None:
    (input_path := tmp_upath / "tiff" / "subfolder" / "tifffiles").mkdir(parents=True)
    copytree(
        str(download_wklibs_sample_archive("tiff_with_different_shapes")),
        str(input_path),
        dirs_exist_ok=True,
    )

    for strategy in Dataset.ConversionLayerMapping:
        with SequentialExecutor() as executor:
            dataset = Dataset.from_images(
                tmp_upath / "tiff",
                tmp_upath / str(strategy),
                voxel_size=(10, 10, 10),
                map_filepath_to_layer_name=strategy,
                executor=executor,
            )

            assert all("/" not in layername for layername in dataset.layers)


def test_from_images_zarr_directories_are_not_descended_into(tmp_upath: UPath) -> None:
    # A directory tree with a suffixed and a bare Zarr layer, plus a plain
    # TIFF: the two Zarr directories must each become a single input entry —
    # not be walked into for their internal chunk files, and not silently
    # dropped either (the old plain-glob walk did the latter, since none of a
    # Zarr array's own chunk files carry a recognized extension).
    input_dir = tmp_upath / "input"
    input_dir.mkdir(parents=True)

    suffixed = np.arange(4 * 8 * 8, dtype="uint8").reshape(4, 8, 8)
    write_zarr_v3_array(
        input_dir / "layer_a.zarr", suffixed, dimension_names=[Z_AXIS, Y_AXIS, X_AXIS]
    )
    bare = np.arange(4 * 8 * 8, dtype="uint8").reshape(4, 8, 8) + 1
    write_zarr_v3_array(
        input_dir / "layer_b", bare, dimension_names=[Z_AXIS, Y_AXIS, X_AXIS]
    )
    tiff_data = np.arange(8 * 8, dtype="uint8").reshape(8, 8).astype("uint8")
    imwrite(str(input_dir / "layer_c.tif"), tiff_data)

    with SequentialExecutor() as executor:
        ds = Dataset.from_images(
            input_dir,
            tmp_upath / "ds",
            voxel_size=(1, 1, 1),
            map_filepath_to_layer_name=Dataset.ConversionLayerMapping.ENFORCE_LAYER_PER_FILE,
            executor=executor,
        )

    assert set(ds.layers.keys()) == {"layer_a.zarr", "layer_b", "layer_c.tif"}
    np.testing.assert_array_equal(
        ds.layers["layer_a.zarr"].get_finest_mag().read()[0],
        suffixed.transpose(2, 1, 0),
    )
    np.testing.assert_array_equal(
        ds.layers["layer_b"].get_finest_mag().read()[0], bare.transpose(2, 1, 0)
    )
    np.testing.assert_array_equal(
        ds.layers["layer_c.tif"].get_finest_mag().read()[0, :, :, 0], tiff_data.T
    )


def test_from_images_input_path_is_itself_a_store_directory(tmp_upath: UPath) -> None:
    # Pointing from_images() directly at a chunked store's root — rather than
    # at a parent directory containing it — must still work: input_upath
    # cannot be walked with _iter_convertible_paths, which only recognizes a
    # store directory among another directory's children, never the root it
    # was called with.
    data = np.arange(4 * 8 * 8, dtype="uint8").reshape(4, 8, 8)
    zarr_path = tmp_upath / "test.zarr"
    write_zarr_v3_array(zarr_path, data, dimension_names=[Z_AXIS, Y_AXIS, X_AXIS])

    with SequentialExecutor() as executor:
        ds = Dataset.from_images(
            zarr_path,
            tmp_upath / "ds",
            voxel_size=(1, 1, 1),
            executor=executor,
        )

    assert set(ds.layers.keys()) == {"test.zarr"}
    np.testing.assert_array_equal(
        ds.layers["test.zarr"].get_finest_mag().read()[0], data.transpose(2, 1, 0)
    )


def test_valid_chunked_image_source_extensions_include_zarr_and_n5() -> None:
    from webknossos.dataset._image_conversion.image_source_registry import (
        get_valid_chunked_image_source_extensions,
    )

    extensions = get_valid_chunked_image_source_extensions()
    assert "zarr" in extensions
    assert "n5" in extensions


def test_remote_dataset_from_images() -> None:
    """Test that RemoteDataset.from_images converts images and calls upload."""
    mock_remote_ds = MagicMock(spec=RemoteDataset)

    with patch.object(Dataset, "upload", return_value=mock_remote_ds) as mock_upload:
        with SequentialExecutor() as executor:
            result = RemoteDataset.from_images(
                TESTDATA_DIR / "tiff",
                voxel_size=(1, 1, 1),
                name="test_remote",
                compress=True,
                layer_name="tiff_layer",
                layer_category="segmentation",
                shard_shape=(256, 256, 256),
                map_filepath_to_layer_name=Dataset.ConversionLayerMapping.ENFORCE_SINGLE_LAYER,
                executor=executor,
                url="http://localhost:9000",
                token="test_token",
            )

    assert result is mock_remote_ds
    mock_upload.assert_called_once_with(
        new_dataset_name="test_remote",
        folder=None,
    )


def test_optional_reader_extensions_match_supported_file_extensions() -> None:
    # _OPTIONAL_SLICE_READERS_AND_IMAGE_SOURCES has to restate each reader's
    # extensions, because a
    # reader whose dependency is missing never imports and so cannot report
    # its own supported_file_extensions(). Whenever a reader *is* importable,
    # the two must agree — otherwise the missing-dependency hint names the
    # wrong formats, or silently stops covering one. Covers both strategies:
    # slice readers are just as optional as chunked ones now that tifffile is
    # not in the base install.
    from webknossos.dataset._image_conversion.chunked_image_source import (
        ChunkedImageSource,
    )
    from webknossos.dataset._image_conversion.image_source_registry import (
        _OPTIONAL_SLICE_READERS_AND_IMAGE_SOURCES,
        _chunked_image_source_classes,
        _slice_reader_classes,
        get_unavailable_extensions,
    )
    from webknossos.dataset._image_conversion.slice_reader import SliceReader

    # Annotated because the two lists' only common base is ABC, which does
    # not declare supported_file_extensions(); the union does.
    registered: dict[str, type[SliceReader] | type[ChunkedImageSource]] = {
        cls.__name__: cls for cls in _slice_reader_classes()
    }
    registered.update({cls.__name__: cls for cls in _chunked_image_source_classes()})
    # The test env installs every extra except czi on Python 3.15+, since
    # pylibCZIrw ships no wheel there.
    unavailable_extras = set(get_unavailable_extensions().values())
    for reader in _OPTIONAL_SLICE_READERS_AND_IMAGE_SOURCES:
        if reader.extra in unavailable_extras:
            continue
        assert reader.class_name in registered, (
            f"{reader.class_name} is declared optional but did not register"
        )
        assert registered[reader.class_name].supported_file_extensions() == set(
            reader.extensions
        ), (
            f"declared extensions for {reader.class_name} are out of sync "
            "with its supported_file_extensions()"
        )


def test_from_images_names_missing_optional_dependency(
    tmp_upath: UPath, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With an extra uninstalled its reader never registers, so its formats are
    # simply absent from the "supported extensions" list and the failure gives
    # no hint that a dependency is missing.
    # The test env installs every extra, so simulate the missing one on both
    # sides: its extension drops out of the supported set and shows up as
    # unavailable, exactly as it would with the reader unimportable.
    image_conversion = importlib.import_module(
        "webknossos.dataset._image_conversion.image_conversion"
    )
    available = image_conversion.get_valid_extensions()
    monkeypatch.setattr(
        image_conversion,
        "get_valid_extensions",
        lambda: available - {"ims"},
    )
    monkeypatch.setattr(
        image_conversion,
        "get_unavailable_extensions",
        lambda: {"ims": "ims"},
    )
    (tmp_upath / "a.ims").write_bytes(b"stand-in for an ims file")

    with pytest.raises(
        UnsupportedImageFormatError, match=r"pip install webknossos\[ims\]"
    ) as excinfo:
        Dataset.from_images(tmp_upath, tmp_upath / "ds", voxel_size=(1, 1, 1))
    assert ".ims" in str(excinfo.value)
    # A non-empty missing_extras is how downstream tells "install this" apart
    # from "this format cannot be converted at all".
    assert excinfo.value.missing_extras == ("ims",)
    assert excinfo.value.found_file_extensions == ("ims",)


def test_from_images_error_unchanged_when_nothing_is_missing(
    tmp_upath: UPath,
) -> None:
    # The hint must not appear when every reader imported fine.
    (tmp_upath / "a.unsupported").write_bytes(b"x")
    with pytest.raises(
        UnsupportedImageFormatError, match="Could not find any supported image data"
    ) as excinfo:
        Dataset.from_images(tmp_upath, tmp_upath / "ds", voxel_size=(1, 1, 1))
    error = excinfo.value
    assert error.missing_extras == ()
    # The input is a directory, so there is no single offending extension.
    assert error.file_extension is None
    # …but the extensions it does contain are named, so that a caller can say
    # what was wrong with the input instead of only what would have worked.
    assert error.found_file_extensions == ("unsupported",)
    assert ".unsupported" in str(error)
    assert error.path == tmp_upath
    assert "tif" in error.supported_file_extensions


def test_from_images_directory_names_found_extensions(tmp_upath: UPath) -> None:
    # The extensions of a directory are reported most common first, so the
    # dominant format comes first in a message built from them.
    for i in range(3):
        (tmp_upath / f"scan{i}.dcm").write_bytes(b"x")
    (tmp_upath / "notes.txt").write_bytes(b"x")
    (tmp_upath / "no_extension").write_bytes(b"x")
    (tmp_upath / "nested").mkdir()
    (tmp_upath / "nested" / "scan3.dcm").write_bytes(b"x")

    with pytest.raises(UnsupportedImageFormatError) as excinfo:
        Dataset.from_images(tmp_upath, tmp_upath / "ds", voxel_size=(1, 1, 1))
    error = excinfo.value
    assert error.found_file_extensions == ("dcm", "txt")
    assert "Found .dcm, .txt files" in str(error)


def test_from_images_empty_directory(tmp_upath: UPath) -> None:
    empty = tmp_upath / "empty"
    empty.mkdir()
    with pytest.raises(
        UnsupportedImageFormatError, match="Could not find any supported image data"
    ) as excinfo:
        Dataset.from_images(empty, tmp_upath / "ds", voxel_size=(1, 1, 1))
    assert excinfo.value.found_file_extensions == ()


def test_from_images_single_unsupported_file(tmp_upath: UPath) -> None:
    # Passing a single file that no reader handles used to raise an
    # UnboundLocalError, because input_files was only assigned for files with a
    # supported extension.
    unsupported = tmp_upath / "scan.dcm"
    unsupported.write_bytes(b"\x00" * 132)

    with pytest.raises(
        UnsupportedImageFormatError, match="Could not find any supported image data"
    ) as excinfo:
        Dataset.from_images(unsupported, tmp_upath / "ds", voxel_size=(1, 1, 1))
    error = excinfo.value
    assert error.file_extension == "dcm"
    assert error.found_file_extensions == ("dcm",)
    assert error.path == unsupported
    assert error.missing_extras == ()
    # Subclassing ValueError keeps `except ValueError` callers working.
    assert isinstance(error, ValueError)
