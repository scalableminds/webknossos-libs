import importlib.util
import os
import sys
import warnings

import numpy as np
import pytest
from cluster_tools import get_executor
from upath import UPath

from tests.data_fixtures import download_wklibs_sample_archive
from tests.dataset._dataset_helpers import (
    DATA_FORMATS_AND_OUTPUT_PATHS,
    assure_exported_properties,
    copy_simple_dataset,
)
from webknossos import COLOR_CATEGORY, BoundingBox, Dataset, Mag, Vec3Int
from webknossos.dataset.defaults import DEFAULT_CHUNK_SHAPE, DEFAULT_SHARD_SHAPE
from webknossos.dataset.layer import _downsampling_utils
from webknossos.dataset.layer._downsampling_utils import (
    InterpolationModes,
    _mode,
    calculate_default_coarsest_mag,
    calculate_mags_to_downsample,
    calculate_mags_to_upsample,
    determine_downsample_buffer_shape,
    downsample_cube,
    downsample_cube_job,
    non_linear_filter_3d,
)
from webknossos.dataset.sampling_modes import SamplingModes
from webknossos.dataset_properties import DataFormat
from webknossos.geometry import NDBoundingBox

rng = np.random.default_rng(1234)

HAS_NUMBA = importlib.util.find_spec("numba") is not None

BUFFER_SHAPE = Vec3Int.full(256)

pytestmark = [
    pytest.mark.skipif(sys.platform == "win32", reason="too slow on windows"),
    pytest.mark.usefixtures("moto_server"),
]


def test_downsample_cube() -> None:
    buffer = np.zeros(BUFFER_SHAPE, dtype=np.uint8)
    buffer[:, :, :] = np.arange(0, BUFFER_SHAPE.x)

    output = downsample_cube(buffer, [2, 2, 2], InterpolationModes.MODE)

    assert np.all(output.shape == (BUFFER_SHAPE.to_np() // 2))
    assert buffer[0, 0, 0] == 0
    assert buffer[0, 0, 1] == 1
    assert np.all(output[:, :, :] == np.arange(0, BUFFER_SHAPE.x, 2))


def test_downsample_mode() -> None:
    a = np.array([[1, 3, 4, 2, 2, 7], [5, 2, 2, 1, 4, 1], [3, 3, 2, 2, 1, 1]])

    result = _mode(a)
    expected_result = np.array([1, 3, 2, 2, 2, 1])

    assert np.all(result == expected_result)


def test_downsample_median() -> None:
    a = np.array([[1, 3, 4, 2, 2, 7], [5, 2, 2, 1, 4, 1], [3, 3, 2, 2, 1, 1]])

    result = np.median(a, axis=0)
    expected_result = np.array([3, 3, 2, 2, 2, 1])

    assert np.all(result == expected_result)


def reference_downsample(
    data: np.ndarray, factors: list[int], interpolation_mode: InterpolationModes
) -> np.ndarray:
    """Straightforward reference for the non-linear filters, independent of numba.

    Within a block the elements are ordered `dy + fy * dx + fx * fy * dz`, which is the
    order `non_linear_filter_3d` produces and which decides how ties are broken.
    """
    fx, fy, fz = factors
    target = np.empty(
        (data.shape[0] // fx, data.shape[1] // fy, data.shape[2] // fz),
        dtype=data.dtype,
    )
    for x in range(target.shape[0]):
        for y in range(target.shape[1]):
            for z in range(target.shape[2]):
                block = [
                    data[x * fx + dx, y * fy + dy, z * fz + dz]
                    for dz in range(fz)
                    for dx in range(fx)
                    for dy in range(fy)
                ]
                if interpolation_mode == InterpolationModes.MODE:
                    counts = [block.count(value) for value in block]
                    target[x, y, z] = block[counts.index(max(counts))]
                else:
                    target[x, y, z] = np.median(np.array(block)).astype(data.dtype)
    return target


@pytest.mark.parametrize("dtype", ["uint8", "uint16", "uint32", "uint64", "int32"])
@pytest.mark.parametrize(
    "factors", [[2, 2, 2], [2, 2, 1], [4, 4, 1], [1, 2, 4], [3, 1, 1]]
)
@pytest.mark.parametrize(
    "interpolation_mode", [InterpolationModes.MEDIAN, InterpolationModes.MODE]
)
@pytest.mark.parametrize(
    "with_numba",
    [
        pytest.param(
            True,
            marks=pytest.mark.skipif(not HAS_NUMBA, reason="numba is not installed"),
        ),
        False,
    ],
)
def test_downsample_cube_matches_non_linear_filter(
    dtype: str,
    factors: list[int],
    interpolation_mode: InterpolationModes,
    with_numba: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both the numba and the numpy implementation must stay bit-identical to
    non_linear_filter_3d, including the tie-breaking of the mode filter."""
    if not with_numba:
        monkeypatch.setattr(
            _downsampling_utils, "_get_downsampling_numba", lambda: None
        )
    rng = np.random.default_rng(42)
    shape = tuple(6 * factor for factor in factors)
    # A narrow value range provokes ties, a wide one yields distinct values.
    for high in (4, 60000):
        buffer = np.asfortranarray(
            rng.integers(0, high, size=shape).astype(np.dtype(dtype))
        )
        expected = reference_downsample(buffer, factors, interpolation_mode)
        result = downsample_cube(buffer, factors, interpolation_mode)
        assert result.dtype == buffer.dtype
        assert result.shape == expected.shape
        assert np.array_equal(result, expected), (
            f"mismatch for {dtype}, {factors}, {interpolation_mode}, high={high}"
        )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "with_numba",
    [
        pytest.param(
            True,
            marks=pytest.mark.skipif(not HAS_NUMBA, reason="numba is not installed"),
        ),
        False,
    ],
)
def test_downsample_cube_float(
    dtype: str, with_numba: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Float layers must produce the same result with and without numba."""
    if not with_numba:
        monkeypatch.setattr(
            _downsampling_utils, "_get_downsampling_numba", lambda: None
        )
    rng = np.random.default_rng(7)
    buffer = np.asfortranarray(rng.integers(0, 5, size=(16, 16, 16)).astype(dtype))
    for interpolation_mode in (InterpolationModes.MEDIAN, InterpolationModes.MODE):
        expected = reference_downsample(buffer, [2, 2, 2], interpolation_mode)
        result = downsample_cube(buffer, [2, 2, 2], interpolation_mode)
        assert result.dtype == buffer.dtype
        assert np.array_equal(result, expected)


def test_missing_numba_warns_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_downsampling_utils, "_get_downsampling_numba", lambda: None)
    monkeypatch.delenv("WEBKNOSSOS_SHOWED_MISSING_NUMBA_WARNING", raising=False)
    buffer = np.zeros((4, 4, 4), dtype=np.uint8)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            downsample_cube(buffer, [2, 2, 2], InterpolationModes.MODE)
    assert len([w for w in caught if "numba" in str(w.message)]) == 1
    # The flag lives in the environment so that worker processes inherit it.
    assert os.environ["WEBKNOSSOS_SHOWED_MISSING_NUMBA_WARNING"] == "True"


@pytest.mark.parametrize(
    ("interpolation_mode", "dtype", "warns_without_numba"),
    [
        (InterpolationModes.MODE, "uint32", True),
        (InterpolationModes.MODE, "float32", True),
        (InterpolationModes.MEDIAN, "uint8", True),
        # numba does not speed up the median of floating point data.
        (InterpolationModes.MEDIAN, "float32", False),
    ],
)
def test_missing_numba_warning_conditions(
    interpolation_mode: InterpolationModes,
    dtype: str,
    warns_without_numba: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("WEBKNOSSOS_SHOWED_MISSING_NUMBA_WARNING", raising=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _downsampling_utils.warn_if_numba_is_missing(
            interpolation_mode, np.dtype(dtype)
        )
    expected = 1 if warns_without_numba and not HAS_NUMBA else 0
    assert len([w for w in caught if "numba" in str(w.message)]) == expected


def test_non_linear_filter_reshape() -> None:
    a = np.array([[[1, 3], [1, 4]], [[4, 2], [3, 1]]], dtype=np.uint8)

    a_filtered = non_linear_filter_3d(a, [2, 2, 2], _mode)
    assert a_filtered.dtype == np.uint8
    expected_result = [1]
    assert np.all(expected_result == a_filtered)

    a = np.array([[[1, 3], [1, 4]], [[4, 3], [3, 1]]], np.uint32)

    a_filtered = non_linear_filter_3d(a, [2, 2, 1], _mode)
    assert a_filtered.dtype == np.uint32
    expected_result = [1, 3]
    assert np.all(expected_result == a_filtered)


def downsample_test_helper(
    tmp_upath: UPath, use_compress: bool, chunk_shape: Vec3Int
) -> None:
    source_path = download_wklibs_sample_archive("WT1_wkw")
    target_path = tmp_upath / "WT1_wkw"

    source_ds = Dataset.open(source_path)
    source_layer = source_ds.get_layer("color")
    target_ds = Dataset(target_path, voxel_size=source_ds.voxel_size)
    target_layer = target_ds.add_layer(
        "color", COLOR_CATEGORY, dtype=source_layer.dtype
    )
    mag1 = target_layer.add_mag(
        "1", chunk_shape=chunk_shape, shard_shape=chunk_shape * 16
    )
    # Only the region that is downsampled below is copied.
    copy_offset, copy_size = (4096, 4096, 0), (504, 504, 512)
    mag1.write(
        absolute_offset=copy_offset,
        data=source_layer.get_mag("1").read(
            absolute_offset=copy_offset, size=copy_size
        ),
        allow_resize=True,
    )

    # The bounding box has to be set here explicitly because the downsampled data is written to a different dataset.
    target_layer.bounding_box = source_ds.get_layer("color").bounding_box

    mag2 = target_layer._initialize_mag_from_other_mag("2", mag1, use_compress)

    # The actual size of mag1 is (4600, 4600, 512).
    # To keep this test case fast, we are only downsampling a small part
    offset = (4096, 4096, 0)
    size = (504, 504, 512)
    source_buffer = mag1.read(
        absolute_offset=offset,
        size=size,
    )[0]
    assert np.any(source_buffer != 0)

    downsample_cube_job(
        (
            mag1.get_view(absolute_offset=offset, size=size),
            mag2.get_view(
                absolute_offset=offset,
                size=size,
            ),
            0,
        ),
        Vec3Int(2, 2, 2),
        InterpolationModes.MAX,
        Vec3Int.full(128),
    )

    assert np.any(source_buffer != 0)

    target_buffer = mag2.read(absolute_offset=offset, size=size)[0]
    assert np.any(target_buffer != 0)

    assert np.all(
        target_buffer
        == downsample_cube(source_buffer, [2, 2, 2], InterpolationModes.MAX)
    )


def test_downsample_cube_job(tmp_upath: UPath) -> None:
    downsample_test_helper(tmp_upath, False, Vec3Int.full(16))


def test_compressed_downsample_cube_job(tmp_upath: UPath) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error")  # This escalates the warning to an error
        downsample_test_helper(tmp_upath, True, Vec3Int.full(32))


def test_downsample_multi_channel(tmp_upath: UPath) -> None:
    num_channels = 3
    size = (32, 32, 10)
    source_data = (
        128 * np.random.randn(num_channels, size[0], size[1], size[2])
    ).astype("uint8")

    ds = Dataset(tmp_upath / "multi-channel-test", (1, 1, 1))
    print("writing source_data shape", source_data.shape)
    assert np.any(source_data != 0)
    layer = ds.write_layer("color", COLOR_CATEGORY, data=source_data, downsample=False)

    mag2 = layer._initialize_mag_from_other_mag("2", layer.get_mag("1"), False)

    downsample_cube_job(
        (layer.get_mag("1").get_view(), layer.get_mag("2").get_view(), 0),
        Vec3Int(2, 2, 2),
        InterpolationModes.MAX,
        BUFFER_SHAPE,
    )

    channels = [
        downsample_cube(source_data[channel_index], [2, 2, 2], InterpolationModes.MAX)
        for channel_index in range(num_channels)
    ]
    joined_buffer = np.stack(channels)

    target_buffer = mag2.read()
    assert np.any(target_buffer != 0)
    assert np.all(target_buffer == joined_buffer)


@pytest.mark.parametrize(
    "voxel_size, finest_mag, coarsest_mag, scheme",
    [
        # Anisotropic
        (
            (10.5, 10.5, 24),  # voxel_size
            (1, 1, 1),  # from_mag
            16,  # max_mag
            [
                (1, 1, 1),
                (2, 2, 1),
                (4, 4, 2),
                (8, 8, 4),
                (16, 16, 8),
            ],  # expected scheme
        ),
        (
            (10.5, 10.5, 24),
            (1, 1, 1),
            (16, 16, 8),
            [(1, 1, 1), (2, 2, 1), (4, 4, 2), (8, 8, 4), (16, 16, 8)],
        ),
        (
            (10.5, 10.5, 24),
            (1, 1, 1),
            (16, 16, 4),
            [(1, 1, 1), (2, 2, 1), (4, 4, 2), (8, 8, 4), (16, 16, 4)],
        ),
        (
            (10.5, 10.5, 35),
            (1, 1, 1),
            (16, 16, 16),
            [(1, 1, 1), (2, 2, 1), (4, 4, 1), (8, 8, 2), (16, 16, 4)],
        ),
        (
            (10.5, 10.5, 10.5),
            (1, 1, 1),
            (16, 16, 16),
            [(1, 1, 1), (2, 2, 2), (4, 4, 4), (8, 8, 8), (16, 16, 16)],
        ),
        (
            (10.5, 10.5, 10.5),
            (1, 1, 1),
            (8, 8, 16),
            [(1, 1, 1), (2, 2, 2), (4, 4, 4), (8, 8, 8), (8, 8, 16)],
        ),
        (
            (1, 1, 2),
            (2, 2, 1),
            (16, 16, 8),
            [(2, 2, 1), (4, 4, 2), (8, 8, 4), (16, 16, 8)],
        ),
        (
            (1, 1, 2),
            (2, 2, 2),
            (16, 16, 8),
            [(2, 2, 2), (4, 4, 2), (8, 8, 4), (16, 16, 8)],
        ),
        (
            (1, 1, 4),
            (1, 1, 1),
            (16, 16, 2),
            [(1, 1, 1), (2, 2, 1), (4, 4, 1), (8, 8, 2), (16, 16, 2)],
        ),
        # Constant Z
        (
            None,
            (1, 1, 1),
            (16, 16, 1),
            [(1, 1, 1), (2, 2, 1), (4, 4, 1), (8, 8, 1), (16, 16, 1)],
        ),
        # Isotropic
        (None, (1, 1, 1), (8, 8, 8), [(1, 1, 1), (2, 2, 2), (4, 4, 4), (8, 8, 8)]),
        (
            None,
            (1, 1, 1),
            (16, 16, 8),
            [(1, 1, 1), (2, 2, 2), (4, 4, 4), (8, 8, 8), (16, 16, 8)],
        ),
        (None, (2, 2, 1), (8, 8, 4), [(2, 2, 1), (4, 4, 2), (8, 8, 4)]),
        (None, (2, 2, 1), (8, 8, 8), [(2, 2, 1), (4, 4, 2), (8, 8, 4)]),
    ],
)
def test_mag_calculation(
    voxel_size: tuple[float, float, float] | None,
    finest_mag: tuple[int, int, int],
    coarsest_mag: tuple[int, int, int],
    scheme: list[tuple[int, int, int]],
) -> None:
    # This test does not test the exact input of the user:
    # If a user does not specify a max_mag, then a default is calculated.
    # Therefore, max_mag=None is not covered in this test case.
    # The same applies for `voxel_size`:
    # This is either extracted from the properties or set to comply with a specific sampling mode.

    sampling_scheme = [Mag(m) for m in scheme]

    assert sampling_scheme[1:] == calculate_mags_to_downsample(
        Mag(finest_mag), Mag(coarsest_mag), None, voxel_size
    ), "The calculated downsampling scheme is wrong."

    assert list(reversed(sampling_scheme[:-1])) == calculate_mags_to_upsample(
        Mag(coarsest_mag), Mag(finest_mag), None, voxel_size
    ), "The calculated upsampling scheme is wrong."


@pytest.mark.parametrize(
    "voxel_size, finest_mag, coarsest_mag",
    [
        # Anisotropic
        (
            (10.5, 10.5, 24),
            (2, 2, 2),
            (16, 16, 2),
        ),
        (
            (10.5, 10.5, 24),  # voxel_size
            (1, 1, 1),  # from_mag
            (1, 1, 2),  # max_mag
        ),
        (
            (10.5, 10.5, 24),
            (1, 1, 1),
            (4, 4, 16),
        ),
    ],
)
@pytest.mark.timeout(1)
def test_invalid_mag_calculation(
    voxel_size: tuple[float, float, float] | None,
    finest_mag: tuple[int, int, int],
    coarsest_mag: tuple[int, int, int],
) -> None:
    # This test does not test the exact input of the user:
    # If a user does not specify a max_mag, then a default is calculated.
    # Therefore, max_mag=None is not covered in this test case.
    # The same applies for `voxel_size`:
    # This is either extracted from the properties or set to comply with a specific sampling mode.

    with pytest.raises(RuntimeError):
        calculate_mags_to_downsample(
            Mag(finest_mag), Mag(coarsest_mag), None, voxel_size
        )


def test_default_max_mag() -> None:
    assert calculate_default_coarsest_mag(dataset_size=(65536, 65536, 65536)) == Mag(
        1024
    )
    assert calculate_default_coarsest_mag(dataset_size=(4096, 4096, 4096)) == Mag(64)
    assert calculate_default_coarsest_mag(dataset_size=(131072, 262144, 262144)) == Mag(
        4096
    )
    assert calculate_default_coarsest_mag(dataset_size=(32768, 32768, 32768)) == Mag(
        512
    )
    assert calculate_default_coarsest_mag(dataset_size=(16384, 65536, 65536)) == Mag(
        1024
    )
    assert calculate_default_coarsest_mag(dataset_size=(16384, 65536, 16384)) == Mag(
        1024
    )
    assert calculate_default_coarsest_mag(dataset_size=(256, 256, 256)) == Mag(
        [4, 4, 4]
    )


def test_default_parameter(tmp_upath: UPath) -> None:
    target_path = tmp_upath / "downsaple_default"

    ds = Dataset(target_path, voxel_size=(1, 1, 1))
    layer = ds.add_layer("color", COLOR_CATEGORY, dtype="uint8", num_channels=3)
    mag = layer.add_mag("2")
    mag.write(
        data=rng.integers(0, 256, (3, 10, 20, 30), dtype=np.uint8), allow_resize=True
    )
    layer.downsample()

    # The max_mag is Mag(4) in this case (see test_default_max_mag)
    assert sorted(layer.mags.keys()) == [Mag("2"), Mag("4")]


def test_default_anisotropic_voxel_size(tmp_upath: UPath) -> None:
    ds = Dataset(tmp_upath / "default_anisotropic_voxel_size", voxel_size=(85, 85, 346))
    layer = ds.add_layer("color", COLOR_CATEGORY)
    mag = layer.add_mag(1)
    mag.write(
        data=rng.integers(0, 256, (10, 20, 30), dtype=np.uint8), allow_resize=True
    )

    layer.downsample(from_mag=Mag(1), interpolation_mode="median", compress=True)
    assert sorted(layer.mags.keys()) == [Mag("1"), Mag("2-2-1"), Mag("4-4-1")]


def test_downsample_mag_list(tmp_upath: UPath) -> None:
    ds = Dataset(tmp_upath / "downsample_mag_list", voxel_size=(1, 1, 2))
    layer = ds.add_layer("color", COLOR_CATEGORY)
    mag = layer.add_mag(1)
    mag.write(
        data=rng.integers(0, 256, (10, 20, 30), dtype=np.uint8), allow_resize=True
    )

    target_mags = [Mag([4, 4, 8]), Mag(2), Mag([32, 32, 8]), Mag(32)]  # unsorted list

    layer.downsample_mag_list(from_mag=Mag(1), target_mags=target_mags)

    for m in target_mags:
        assert m in layer.mags


def test_downsample_mag_list_with_only_setup_mags(tmp_upath: UPath) -> None:
    ds = Dataset(tmp_upath / "downsample_mag_list", voxel_size=(1, 1, 2))
    layer = ds.add_layer("color", COLOR_CATEGORY)
    mag = layer.add_mag(1)
    mag.write(
        data=rng.integers(0, 256, (10, 20, 30), dtype=np.uint8), allow_resize=True
    )

    target_mags = [Mag([4, 4, 8]), Mag(2), Mag([32, 32, 8]), Mag(32)]  # unsorted list

    layer.downsample_mag_list(
        from_mag=Mag(1), target_mags=target_mags, only_setup_mags=True
    )

    for m in target_mags:
        assert np.all(layer.get_mag(m).read() == 0), "The mags should be empty."

    layer.downsample_mag_list(
        from_mag=Mag(1), target_mags=target_mags, allow_overwrite=True
    )

    for m in target_mags:
        assert m in layer.mags


def test_downsample_with_invalid_mag_list(tmp_upath: UPath) -> None:
    ds = Dataset(tmp_upath / "downsample_mag_list", voxel_size=(1, 1, 2))
    layer = ds.add_layer("color", COLOR_CATEGORY)
    mag = layer.add_mag(1)
    mag.write(
        data=rng.integers(0, 256, (10, 20, 30), dtype=np.uint8), allow_resize=True
    )

    with pytest.raises(AssertionError):
        layer.downsample_mag_list(
            from_mag=Mag(1),
            target_mags=[Mag(1), Mag([1, 1, 2]), Mag([2, 2, 1]), Mag(2)],
        )


def test_downsample_compressed(tmp_upath: UPath) -> None:
    ds = Dataset(tmp_upath / "downsample_compressed", voxel_size=(1, 1, 2))
    layer = ds.add_layer("color", COLOR_CATEGORY)
    mag = layer.add_mag(1, chunk_shape=8, shard_shape=64, compress=False)
    mag.write(
        data=rng.integers(0, 256, (80, 240, 15), dtype=np.uint8), allow_resize=True
    )

    assert not mag._is_compressed()
    mag.compress()
    assert mag._is_compressed()

    layer.downsample(
        from_mag=Mag(1),
        coarsest_mag=Mag(
            4
        ),  # Setting max_mag to "4" covers an edge case because the z-dimension (15) has to be rounded
    )

    # Note: this test does not check if the data is correct. This is already covered by other test cases.

    assert len(layer.mags) == 3
    assert Mag("1") in layer.mags.keys()
    assert Mag("2-2-1") in layer.mags.keys()
    assert Mag("4-4-2") in layer.mags.keys()


def test_downsample_2d(tmp_upath: UPath) -> None:
    ds = Dataset(tmp_upath / "downsample_compressed", voxel_size=(1, 1, 2))
    layer = ds.add_layer("color", COLOR_CATEGORY)
    mag = layer.add_mag(1, chunk_shape=8, shard_shape=64)
    # write 2D data with all values set to "123"
    mag.write(data=(np.ones((100, 100, 1)) * 123).astype(np.uint8), allow_resize=True)
    with pytest.warns(Warning):
        # This call produces a warning because only the mode "CONSTANT_Z" makes sense for 2D data.
        layer.downsample(
            from_mag=Mag(1),
            coarsest_mag=Mag(2),
            sampling_mode=SamplingModes.ISOTROPIC,  # this mode is intentionally not "CONSTANT_Z" for this test
        )
    assert Mag("2-2-1") in layer.mags
    assert np.all(layer.get_mag(Mag("2-2-1")).read() == 123)  # The data is not darkened


def test_downsample_nd_dataset(tmp_upath: UPath) -> None:
    source_path = download_wklibs_sample_archive("4D_v2") / "4D_series_zarr3"
    target_path = tmp_upath / "downsample_test"

    source_ds = Dataset.open(source_path)
    target_ds = Dataset(target_path, voxel_size=(10, 10, 10))
    source_layer = source_ds.get_layer("color")
    target_layer = target_ds.add_layer(
        "color",
        COLOR_CATEGORY,
        bounding_box=source_layer.bounding_box,
        data_format="zarr3",
        dtype="int8",
    )

    source_mag = source_layer.get_mag("1")

    target_layer.add_mag_as_copy(source_mag)
    target_layer.downsample(coarsest_mag=Mag(2))

    source_data = source_layer.get_mag("2").read()
    target_data = target_layer.get_mag("2").read()

    assert np.all(source_data == target_data)


def test_downsample_single_channel_nd_layer(tmp_upath: UPath) -> None:
    """Regression test: a single-channel layer with an additional axis (e.g. "t")
    has no "c" axis in its bounding box at all, since num_channels=1 layers don't
    get one. `downsample_cube_job` used to look up the channel count via
    `target_view.info.bounding_box.size.c`, which raised
    `KeyError: 'The vector does not have an c component.'` in that case.
    """
    ds = Dataset(tmp_upath / "nd_single_channel", voxel_size=(1, 1, 1))
    layer = ds.add_layer(
        "color",
        COLOR_CATEGORY,
        data_format="zarr3",
        bounding_box=NDBoundingBox(
            topleft=(0, 0, 0, 0), size=(16, 16, 4, 2), axes=("x", "y", "z", "t")
        ),
    )
    layer.add_mag(1).write(
        data=np.arange(16 * 16 * 4 * 2, dtype=np.uint8).reshape(16, 16, 4, 2),
        absolute_bounding_box=layer.bounding_box,
    )

    layer.downsample(coarsest_mag=Mag(2))

    assert Mag(2) in layer.mags
    assert layer.get_mag(2).read().shape == (8, 8, 2, 2)


def test_downsample_default_shard_shapes(tmp_upath: UPath) -> None:
    """Downsampled mags should use the correct default shard shapes per format."""
    from webknossos.dataset_properties import DataFormat

    # Zarr3 volumetric: the default shard shape is used
    ds = Dataset(tmp_upath / "zarr3_volumetric", voxel_size=(1, 1, 1))
    layer = ds.add_layer("color", COLOR_CATEGORY, data_format=DataFormat.Zarr3)
    mag1 = layer.add_mag(1, chunk_shape=32, shard_shape=1024)
    mag1.write(
        data=rng.integers(0, 256, (64, 64, 64), dtype=np.uint8), allow_resize=True
    )
    with get_executor("sequential") as executor:
        layer.downsample(from_mag=Mag(1), coarsest_mag=Mag(2), executor=executor)
    assert layer.get_mag(2).info.chunk_shape.xyz == DEFAULT_CHUNK_SHAPE
    assert layer.get_mag(2).info.shard_shape.xyz == DEFAULT_SHARD_SHAPE

    # Zarr3 flat (z <= 32): default shard shape is (4096, 4096, 32)
    ds_flat = Dataset(tmp_upath / "zarr3_flat", voxel_size=(1, 1, 1))
    layer_flat = ds_flat.add_layer(
        "color", COLOR_CATEGORY, data_format=DataFormat.Zarr3
    )
    mag1_flat = layer_flat.add_mag(1, chunk_shape=32, shard_shape=1024)
    mag1_flat.write(
        data=rng.integers(0, 256, (64, 64, 10), dtype=np.uint8), allow_resize=True
    )
    with get_executor("sequential") as executor:
        layer_flat.downsample(from_mag=Mag(1), coarsest_mag=Mag(2), executor=executor)
    assert layer_flat.get_mag(2).info.chunk_shape.xyz == Vec3Int.full(32)
    assert layer_flat.get_mag(2).info.shard_shape.xyz == Vec3Int(4096, 4096, 32)

    # Zarr: no sharding, shard shape equals chunk shape (32, 32, 32)
    ds_zarr = Dataset(tmp_upath / "zarr", voxel_size=(1, 1, 1))
    layer_zarr = ds_zarr.add_layer("color", COLOR_CATEGORY, data_format=DataFormat.Zarr)
    mag1_zarr = layer_zarr.add_mag(1)
    mag1_zarr.write(
        data=rng.integers(0, 256, (64, 64, 64), dtype=np.uint8), allow_resize=True
    )
    with get_executor("sequential") as executor:
        layer_zarr.downsample(from_mag=Mag(1), coarsest_mag=Mag(2), executor=executor)
    assert layer_zarr.get_mag(2).info.chunk_shape.xyz == Vec3Int.full(32)
    assert layer_zarr.get_mag(2).info.shard_shape.xyz == Vec3Int.full(32)


def test_downsample_custom_chunk_and_shard_shapes(tmp_upath: UPath) -> None:
    """Custom chunk_shape and shard_shape are forwarded to downsampled mags."""
    from webknossos.dataset_properties import DataFormat

    ds = Dataset(tmp_upath / "custom_shapes", voxel_size=(1, 1, 1))
    layer = ds.add_layer("color", COLOR_CATEGORY, data_format=DataFormat.Zarr3)
    mag1 = layer.add_mag(1, chunk_shape=32, shard_shape=1024)
    mag1.write(
        data=rng.integers(0, 256, (64, 64, 64), dtype=np.uint8), allow_resize=True
    )

    with get_executor("sequential") as executor:
        layer.downsample(
            from_mag=Mag(1),
            coarsest_mag=Mag(4),
            chunk_shape=64,
            shard_shape=512,
            executor=executor,
        )

    assert layer.get_mag(2).info.chunk_shape.xyz == Vec3Int.full(64)
    assert layer.get_mag(2).info.shard_shape.xyz == Vec3Int.full(512)
    assert layer.get_mag(4).info.chunk_shape.xyz == Vec3Int.full(64)
    assert layer.get_mag(4).info.shard_shape.xyz == Vec3Int.full(512)


def test_determine_downsample_buffer_shape(tmp_upath: UPath) -> None:
    """The buffer shape (in the target mag) is chosen so that the source read
    stays within 1024³ vx, also for mag factors larger than 2."""
    ds = Dataset(tmp_upath / "buffer_shape", voxel_size=(1, 1, 1))
    layer = ds.add_layer("color", COLOR_CATEGORY, data_format=DataFormat.Zarr3)
    info = layer.add_mag(1, chunk_shape=32, shard_shape=1024).info

    # common isotropic case, results in isotropic buffer
    assert determine_downsample_buffer_shape(info, Vec3Int.full(2)) == Vec3Int.full(512)
    # anisotropic factors shrink the buffer along the affected axis
    assert determine_downsample_buffer_shape(info, Vec3Int(2, 2, 16)) == Vec3Int(
        512, 512, 64
    )
    # factors beyond 1024 still yield a positive shape
    assert determine_downsample_buffer_shape(info, Vec3Int(1, 1, 2048)) == Vec3Int(
        512, 512, 1
    )
    # the buffer never exceeds the target shard shape
    small_info = layer.add_mag(2, chunk_shape=32, shard_shape=(256, 256, 32)).info
    assert determine_downsample_buffer_shape(small_info, Vec3Int.full(2)) == Vec3Int(
        256, 256, 32
    )


def test_downsample_anisotropic_mag_read_size(
    tmp_upath: UPath, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Downsampling from 8-8-1 to 16 at an isotropic voxel size uses mag factors
    (2, 2, 16). The source read per tile must not scale with the factors (#1545)."""
    from webknossos.dataset.layer.view import View

    ds = Dataset(tmp_upath / "aniso", voxel_size=(8, 8, 8))
    layer = ds.add_layer(
        "color", COLOR_CATEGORY, dtype="uint16", data_format=DataFormat.Zarr3
    )
    # Large bounding box, but no data is written, so nothing is on disk.
    layer.bounding_box = BoundingBox((0, 0, 0), (18520, 18712, 36764))
    layer.add_mag(Mag("8-8-1"), chunk_shape=(32, 32, 32), shard_shape=(4096, 4096, 32))

    read_sizes: list[Vec3Int] = []

    class _Stop(Exception):
        pass

    def spy(self: View, **kwargs: object) -> None:
        bbox = kwargs["absolute_bounding_box"]
        assert isinstance(bbox, NDBoundingBox)
        read_sizes.append(bbox.in_mag(self.mag).size_xyz)
        raise _Stop

    monkeypatch.setattr(View, "read_cxyz", spy)

    with get_executor("sequential") as executor, pytest.raises(_Stop):
        layer.downsample(
            from_mag=Mag("8-8-1"),
            coarsest_mag=Mag(16),
            shard_shape=1024,
            executor=executor,
        )

    # Previously (512, 512, 64) * (2, 2, 16) -> (1024, 1024, 8192) = 16 GiB of uint16.
    assert read_sizes == [Vec3Int(1024, 1024, 1024)]


@pytest.mark.parametrize("data_format,output_path", DATA_FORMATS_AND_OUTPUT_PATHS)
def test_downsampling(data_format: DataFormat, output_path: UPath) -> None:
    ds_path = copy_simple_dataset(data_format, output_path, "downsampling")

    color_layer = Dataset.open(ds_path).get_layer("color")
    with get_executor("sequential") as executor:
        color_layer.downsample(executor=executor)

    assert (ds_path / "color" / "2").exists()
    assert (ds_path / "color" / "4").exists()

    if data_format == DataFormat.Zarr:
        assert (ds_path / "color" / "2" / ".zarray").exists()
        assert (ds_path / "color" / "4" / ".zarray").exists()
    elif data_format == DataFormat.Zarr3:
        assert (ds_path / "color" / "2" / "zarr.json").exists()
        assert (ds_path / "color" / "4" / "zarr.json").exists()
    else:
        assert (ds_path / "color" / "2" / "header.wkw").exists()
        assert (ds_path / "color" / "4" / "header.wkw").exists()

    assure_exported_properties(color_layer.dataset)


@pytest.mark.parametrize("data_format,output_path", DATA_FORMATS_AND_OUTPUT_PATHS)
def test_aligned_downsampling(data_format: DataFormat, output_path: UPath) -> None:
    ds_path = copy_simple_dataset(data_format, output_path, "aligned_downsampling")
    dataset = Dataset.open(ds_path)
    input_layer = dataset.get_layer("color")
    input_layer.downsample(coarsest_mag=Mag(2))
    test_layer = dataset.add_layer(
        layer_name="color_2",
        category="color",
        dtype="uint8",
        num_channels=3,
        data_format=input_layer.data_format,
    )

    shard_shape = None
    if data_format == DataFormat.Zarr3:
        # Writing compressed zarr with large shard shape is slow
        # compare https://github.com/scalableminds/webknossos-libs/issues/964
        shard_shape = (128, 128, 128)

    test_mag = test_layer.add_mag("1", shard_shape=shard_shape)
    test_mag.write(
        absolute_offset=(0, 0, 0),
        # assuming the layer has 3 channels:
        data=rng.integers(0, 256, (3, 24, 24, 24), dtype=np.uint8),
        allow_resize=True,
    )
    test_layer.downsample(coarsest_mag=Mag(2))

    assert (ds_path / "color_2" / "1").exists()
    assert (ds_path / "color_2" / "2").exists()

    if data_format == DataFormat.Zarr:
        assert (ds_path / "color_2" / "1" / ".zarray").exists()
        assert (ds_path / "color_2" / "2" / ".zarray").exists()
    elif data_format == DataFormat.Zarr3:
        assert (ds_path / "color_2" / "1" / "zarr.json").exists()
        assert (ds_path / "color_2" / "2" / "zarr.json").exists()
    else:
        assert (ds_path / "color_2" / "1" / "header.wkw").exists()
        assert (ds_path / "color_2" / "2" / "header.wkw").exists()

    assure_exported_properties(dataset)


@pytest.mark.parametrize("data_format,output_path", DATA_FORMATS_AND_OUTPUT_PATHS)
def test_guided_downsampling(data_format: DataFormat, output_path: UPath) -> None:
    ds_path = copy_simple_dataset(data_format, output_path, "guided_downsampling")

    input_dataset = Dataset.open(ds_path)
    input_layer = input_dataset.get_layer("color")

    shard_shape = None
    if data_format == DataFormat.Zarr3:
        # Writing compressed zarr with large shard shape is slow
        # compare https://github.com/scalableminds/webknossos-libs/issues/964
        shard_shape = (128, 128, 128)

    # Adding additional mags to the input dataset for testing
    input_layer.add_mag("2-2-1", shard_shape=shard_shape)
    input_layer.redownsample()
    assert len(input_layer.mags) == 2
    # Use the mag with the best resolution
    finest_input_mag = input_layer.get_finest_mag()

    # Creating an empty dataset for testing
    output_ds_path = ds_path.parent / (ds_path.name + "_output")
    output_dataset = Dataset(output_ds_path, voxel_size=input_dataset.voxel_size)
    output_layer = output_dataset.add_layer(
        layer_name="color",
        category="color",
        dtype=input_layer.dtype,
        num_channels=input_layer.num_channels,
        data_format=input_layer.data_format,
    )
    # Create the same mag in the new output dataset
    output_mag = output_layer.add_mag(finest_input_mag.mag, shard_shape=shard_shape)
    # Copying some data into the output dataset
    input_data = finest_input_mag.read(absolute_offset=(0, 0, 0), size=(24, 24, 24))
    output_mag.write(absolute_offset=(0, 0, 0), data=input_data, allow_resize=True)
    # Downsampling the layer to the magnification used in the input dataset
    output_layer.downsample(
        from_mag=output_mag.mag,
        coarsest_mag=Mag("4-4-2"),
        align_with_other_layers=input_dataset,
    )
    for mag in input_layer.mags:
        assert output_layer.get_mag(mag)

    assert (output_ds_path / "color" / "1").exists()
    assert (output_ds_path / "color" / "2-2-1").exists()
    assert (output_ds_path / "color" / "4-4-2").exists()

    if data_format == DataFormat.Zarr:
        assert (output_ds_path / "color" / "1" / ".zarray").exists()
        assert (output_ds_path / "color" / "2-2-1" / ".zarray").exists()
        assert (output_ds_path / "color" / "4-4-2" / ".zarray").exists()
    elif data_format == DataFormat.Zarr3:
        assert (output_ds_path / "color" / "1" / "zarr.json").exists()
        assert (output_ds_path / "color" / "2-2-1" / "zarr.json").exists()
        assert (output_ds_path / "color" / "4-4-2" / "zarr.json").exists()
    else:
        assert (output_ds_path / "color" / "1" / "header.wkw").exists()
        assert (output_ds_path / "color" / "2-2-1" / "header.wkw").exists()
        assert (output_ds_path / "color" / "4-4-2" / "header.wkw").exists()

    assure_exported_properties(input_dataset)


@pytest.mark.parametrize(
    "interpolation_mode", ["median", "mode", "nearest", "bilinear", "max", "min"]
)
def test_downsampling_does_not_mix_in_data_outside_of_bbox(
    tmp_upath: UPath, interpolation_mode: str
) -> None:
    # A thin layer in z whose bounding box is not aligned with the coarser mags in
    # any axis. The area outside of the bounding box must not darken the coarse mags.
    value = 200
    bbox = BoundingBox((3, 5, 0), (250, 200, 7))
    ds = Dataset(tmp_upath / "ds", voxel_size=(10, 10, 10))
    layer = ds.add_layer("color", COLOR_CATEGORY, dtype="uint8", bounding_box=bbox)
    layer.add_mag(1, chunk_shape=32, shard_shape=32).write(
        np.full(bbox.size.to_tuple(), value, dtype="uint8"),
        absolute_offset=bbox.topleft,
    )

    layer.downsample(
        coarsest_mag=Mag(32),
        interpolation_mode=interpolation_mode,
        sampling_mode=SamplingModes.ISOTROPIC,
        chunk_shape=32,
        shard_shape=32,
    )

    assert set(layer.mags.keys()) == {Mag(m) for m in (1, 2, 4, 8, 16, 32)}
    for mag, mag_view in layer.mags.items():
        data = mag_view.read(absolute_bounding_box=bbox.align_with_mag(mag, ceil=True))
        assert np.all(data == value), f"Mag {mag} contains values != {value}"
