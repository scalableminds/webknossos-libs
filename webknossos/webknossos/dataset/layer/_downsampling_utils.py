import logging
import math
import warnings
from collections.abc import Callable
from enum import Enum
from functools import cache
from itertools import product
from os import environ
from types import ModuleType
from typing import TYPE_CHECKING, Union

import numpy as np

if TYPE_CHECKING:
    from webknossos.dataset.dataset import Dataset, RemoteDataset

from webknossos.dataset_properties import LayerCategoryType
from webknossos.geometry import (
    C_AXIS,
    Mag,
    NormalizedBoundingBox,
    Vec3FloatLike,
    Vec3Int,
    Vec3IntLike,
)

from .view import ArrayInfo, View


@cache
def _get_downsampling_numba() -> ModuleType | None:
    # Imported lazily, because numba is slow to import.
    try:
        from . import _downsampling_numba
    except ImportError:
        return None
    return _downsampling_numba


logger = logging.getLogger(__name__)


class InterpolationModes(Enum):
    MEDIAN = 0
    MODE = 1
    NEAREST = 2
    BILINEAR = 3
    BICUBIC = 4
    MAX = 5
    MIN = 6


def determine_downsample_buffer_shape(
    array_info: ArrayInfo, mag_factors: Vec3Int
) -> Vec3Int:
    # This is the shape of the data in the downsampling target magnification. It is
    # chosen so that the data that is read is up to 1024³ vx in the source magnification,
    # regardless of the mag factors (which can exceed 2 per axis for anisotropic mag
    # ladders). Using larger shapes uses a lot of RAM, especially for segmentation
    # layers which use the mode filter.
    # See https://scm.slack.com/archives/CMBMU5684/p1749771929954699 for more context.
    return (
        (Vec3Int.full(1024) // mag_factors)
        .pairmax(Vec3Int.ones())
        .pairmin(Vec3Int.full(512))
        .pairmin(array_info.shard_shape)
    )


def determine_upsample_buffer_shape(array_info: ArrayInfo) -> Vec3Int:
    # This is the shape of the data in the upsampling target magnification.
    return array_info.shard_shape


def calculate_mags_to_downsample(
    from_mag: Mag,
    coarsest_mag: Mag,
    dataset_to_align_with: Union["Dataset", "RemoteDataset"] | None,
    voxel_size: Vec3FloatLike | None,
) -> list[Mag]:
    assert np.all(from_mag.to_np() <= coarsest_mag.to_np())
    mags = []
    current_mag = from_mag
    if dataset_to_align_with is None:
        mags_to_align_with = set()
    else:
        mags_to_align_with = set(
            mag
            for layer in dataset_to_align_with.layers.values()
            for mag in layer.mags.keys()
        )
    mags_to_align_with_by_max_dim = {mag.max_dim: mag for mag in mags_to_align_with}
    assert len(mags_to_align_with) == len(mags_to_align_with_by_max_dim), (
        "Some layers contain different values for the same mag, this is not allowed."
    )
    while current_mag < coarsest_mag:
        if current_mag.max_dim * 2 in mags_to_align_with_by_max_dim:
            current_mag = mags_to_align_with_by_max_dim[current_mag.max_dim * 2]
            if current_mag > coarsest_mag:
                warnings.warn(
                    "[INFO] The mag taken from another layer is larger in some dimensions than `coarsest_mag`."
                )
        elif voxel_size is None:
            # In case the sampling mode is CONSTANT_Z or ISOTROPIC:
            current_mag = Mag(np.minimum(current_mag.to_np() * 2, coarsest_mag.to_np()))
        else:
            # In case the sampling mode is ANISOTROPIC:
            current_size = current_mag.to_np() * np.array(voxel_size)
            min_value = np.min(current_size)
            min_value_bitmask = np.array(current_size == min_value)
            factor = min_value_bitmask + 1

            # Calculate the two potential magnifications.
            # Either, double all components or only double the smallest component.
            all_voxel_sized = current_size * 2
            min_voxel_sized = (
                current_size * factor
            )  # only multiply the smallest dimension

            all_voxel_sized_ratio = np.max(all_voxel_sized) / np.min(all_voxel_sized)
            min_voxel_sized_ratio = np.max(min_voxel_sized) / np.min(min_voxel_sized)

            # The smaller the ratio between the smallest dimension and the largest dimension, the better.
            if all_voxel_sized_ratio < min_voxel_sized_ratio:
                # Multiply all dimensions with "2"
                new_mag = Mag(np.minimum(current_mag.to_np() * 2, coarsest_mag.to_np()))
            else:
                # Multiply only the minimal dimension by "2".
                new_mag = Mag(
                    np.minimum(current_mag.to_np() * factor, coarsest_mag.to_np())
                )
                # In case of isotropic resolution but anisotropic mag we need to ensure unique max dims.
                # current mag: 4-4-2, voxel_size: 1,1,1 -> new_mag: 4-4-4, therefore we skip this entry.
                if new_mag.max_dim == current_mag.max_dim and new_mag != current_mag:
                    current_mag = new_mag
                    continue
            if new_mag == current_mag:
                raise RuntimeError(
                    f"The coarsest mag {coarsest_mag} can not be reached from {current_mag} with voxel_size {voxel_size}!"
                )
            current_mag = new_mag

        mags += [current_mag]

    return mags


def calculate_mags_to_upsample(
    from_mag: Mag,
    finest_mag: Mag,
    dataset_to_align_with: Union["Dataset", "RemoteDataset"] | None,
    voxel_size: Vec3FloatLike | None,
) -> list[Mag]:
    return list(
        reversed(
            calculate_mags_to_downsample(
                finest_mag, from_mag, dataset_to_align_with, voxel_size
            )
        )
    )[1:] + [finest_mag]


def calculate_default_coarsest_mag(dataset_size: Vec3IntLike) -> Mag:
    dataset_size = Vec3Int(dataset_size)
    # The coarsest mag should have a size of ~ 100vx**2 per slice
    coarsest_x_y = max(dataset_size[0], dataset_size[1])
    # highest power of 2 larger (or equal) than coarsest_x_y divided by 100
    # The calculated factor will be used for x, y and z here. If anisotropic downsampling takes place,
    # the dimensions can still be downsampled independently according to the voxel_size.
    return Mag(max(2 ** math.ceil(math.log(coarsest_x_y / 100, 2)), 4))  # at least 4


def parse_interpolation_mode(
    interpolation_mode: str, layer_category: LayerCategoryType
) -> InterpolationModes:
    if interpolation_mode.upper() == "DEFAULT":
        return (
            InterpolationModes.MODE
            if layer_category == "segmentation"
            else InterpolationModes.MEDIAN
        )
    else:
        return InterpolationModes[interpolation_mode.upper()]


def linear_filter_3d(data: np.ndarray, factors: list[int], order: int) -> np.ndarray:
    from scipy.ndimage import zoom

    factors_np = np.array(factors)

    return zoom(
        data,
        1 / factors_np,
        output=data.dtype,
        # 0: nearest
        # 1: bilinear
        # 2: bicubic
        order=order,
        # this does not mean nearest interpolation,
        # it corresponds to how the borders are treated.
        mode="nearest",
        prefilter=True,
    )


def non_linear_filter_3d(
    data: np.ndarray, factors: list[int], func: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    ds = data.shape
    assert not any(d % factor > 0 for (d, factor) in zip(ds, factors))
    data = data.reshape((ds[0], factors[1], ds[1] // factors[1], ds[2]), order="F")
    data = data.swapaxes(0, 1)
    data = data.reshape(
        (
            factors[0] * factors[1],
            ds[0] * ds[1] // (factors[0] * factors[1]),
            factors[2],
            ds[2] // factors[2],
        ),
        order="F",
    )
    data = data.swapaxes(2, 1)
    data = data.reshape(
        (
            factors[0] * factors[1] * factors[2],
            (ds[0] * ds[1] * ds[2]) // (factors[0] * factors[1] * factors[2]),
        ),
        order="F",
    )
    data = func(data)
    data = data.reshape(
        (ds[0] // factors[0], ds[1] // factors[1], ds[2] // factors[2]), order="F"
    )
    return data


def _max(x: np.ndarray) -> np.ndarray:
    return np.max(x, axis=0)


def _min(x: np.ndarray) -> np.ndarray:
    return np.min(x, axis=0)


def _median(x: np.ndarray) -> np.ndarray:
    return np.median(x, axis=0).astype(x.dtype)


def _mode(x: np.ndarray) -> np.ndarray:
    # Each row counts only the matches that follow it, so the first occurrence of a
    # value carries its full count and ties are won by the earliest row.
    best = np.array(x[0])
    # The counter must hold the number of elements per block, which is the number of
    # rows. A uint16 would wrap for the large factors of a multi-mag step.
    counter_dtype = np.min_scalar_type(x.shape[0])
    best_count = np.ones(x.shape[1], dtype=counter_dtype)
    for j in range(1, x.shape[0]):
        best_count += x[0] == x[j]
    count = np.empty_like(best_count)
    # The last row always has a count of 1 and can never win.
    for i in range(1, x.shape[0] - 1):
        count[...] = 1
        for j in range(i + 1, x.shape[0]):
            count += x[i] == x[j]
        wins = count > best_count
        np.copyto(best, x[i], where=wins)
        np.copyto(best_count, count, where=wins)
    return best


def _supports_fast_path(data: np.ndarray, factors: list[int]) -> bool:
    # Numba rejects arrays with a non-native byte order, so those keep using numpy.
    return data.ndim == 3 and len(factors) == 3 and data.dtype.isnative


def _warn_once_about_missing_numba() -> None:
    if environ.get("WEBKNOSSOS_SHOWED_MISSING_NUMBA_WARNING", "False") == "False":
        environ["WEBKNOSSOS_SHOWED_MISSING_NUMBA_WARNING"] = "True"
        warnings.warn(
            "[INFO] Downsampling uses the numpy implementation, which is slow. "
            "Install the optional numba dependency with "
            "'pip install webknossos[numba]' for a faster implementation.",
            category=UserWarning,
            stacklevel=2,
        )


def warn_if_numba_is_missing(
    interpolation_mode: InterpolationModes, dtype: np.dtype
) -> None:
    # The median filter of floating point data uses numpy either way.
    if (
        interpolation_mode == InterpolationModes.MODE
        or (interpolation_mode == InterpolationModes.MEDIAN and dtype.kind in "iu")
    ) and _get_downsampling_numba() is None:
        _warn_once_about_missing_numba()


def _downsample_median(data: np.ndarray, factors: list[int]) -> np.ndarray:
    # Floating point data uses the numpy implementation, because np.median
    # accumulates in the input dtype for float32 and has its own NaN semantics.
    if _supports_fast_path(data, factors) and data.dtype.kind in "iu":
        if (downsampling_numba := _get_downsampling_numba()) is not None:
            return downsampling_numba.median_downsample(data, factors)
        _warn_once_about_missing_numba()
    return non_linear_filter_3d(data, factors, _median)


def _downsample_mode(data: np.ndarray, factors: list[int]) -> np.ndarray:
    if _supports_fast_path(data, factors):
        if (downsampling_numba := _get_downsampling_numba()) is not None:
            return downsampling_numba.mode_downsample(data, factors)
        _warn_once_about_missing_numba()
    return non_linear_filter_3d(data, factors, _mode)


def downsample_cube(
    cube_buffer: np.ndarray, factors: list[int], interpolation_mode: InterpolationModes
) -> np.ndarray:
    if interpolation_mode == InterpolationModes.MODE:
        return _downsample_mode(cube_buffer, factors)
    elif interpolation_mode == InterpolationModes.MEDIAN:
        return _downsample_median(cube_buffer, factors)
    elif interpolation_mode == InterpolationModes.NEAREST:
        return linear_filter_3d(cube_buffer, factors, 0)
    elif interpolation_mode == InterpolationModes.BILINEAR:
        return linear_filter_3d(cube_buffer, factors, 1)
    elif interpolation_mode == InterpolationModes.BICUBIC:
        return linear_filter_3d(cube_buffer, factors, 2)
    elif interpolation_mode == InterpolationModes.MAX:
        return non_linear_filter_3d(cube_buffer, factors, _max)
    elif interpolation_mode == InterpolationModes.MIN:
        return non_linear_filter_3d(cube_buffer, factors, _min)
    else:
        raise Exception(f"Invalid interpolation mode: {interpolation_mode}")


def downsample_cube_job(
    args: tuple[View, View, int],
    mag_factors: Vec3Int,
    interpolation_mode: InterpolationModes,
    buffer_shape: Vec3Int,
    valid_source_bbox: NormalizedBoundingBox | None = None,
) -> None:
    """Downsamples the data of `source_view` into `target_view`.

    Source voxels outside of `valid_source_bbox` (in mag 1, aligned with the source
    mag) are not read. Instead, the valid data is mirrored into that region, so that
    the area outside of the layer's bounding box doesn't darken the border voxels of
    the target mag.
    """
    (source_view, target_view, _i) = args
    source_mag = source_view.mag.to_vec3_int()

    # Outside the try, since the error log below needs it.
    target_bbox = target_view.normalized_bounding_box
    try:
        source_bbox = source_view.normalized_bounding_box
        num_channels = target_view.num_channels
        target_bbox_in_mag = target_bbox.in_mag(target_view.mag)
        shape = target_bbox_in_mag.size.to_tuple()
        shape_xyz = target_bbox_in_mag.size_xyz
        file_buffer = np.zeros(shape, target_view.get_dtype(), order="F")

        tiles = product(
            *(
                list(range(0, math.ceil(length / buffer_edge_len)))
                for length, buffer_edge_len in zip(shape_xyz, buffer_shape)
            )
        )

        for tile in tiles:
            target_offset = Vec3Int(tile) * buffer_shape
            source_offset = target_offset * target_view.mag
            source_size = source_bbox.size_xyz
            source_size = (buffer_shape * target_view.mag).pairmin(
                source_size - source_offset
            )

            bbox = source_bbox.offset(source_offset).with_size_xyz(source_size)

            if valid_source_bbox is None:
                valid_topleft = bbox.topleft_xyz
                valid_bottomright = bbox.bottomright_xyz
            else:
                valid_topleft = bbox.topleft_xyz.pairmax(valid_source_bbox.topleft_xyz)
                valid_bottomright = bbox.bottomright_xyz.pairmin(
                    valid_source_bbox.bottomright_xyz
                )

            if (
                valid_topleft == bbox.topleft_xyz
                and valid_bottomright == bbox.bottomright_xyz
            ):
                cube_buffer_channels = source_view.read_cxyz(
                    absolute_bounding_box=bbox,
                )
            else:
                cube_buffer_channels = source_view.read_cxyz(
                    absolute_bounding_box=bbox.with_topleft_xyz(
                        valid_topleft
                    ).with_size_xyz(valid_bottomright - valid_topleft),
                )
                # Mirroring keeps a representative mix of the valid values, also when
                # the padding is wider than the valid data (e.g. for large mag factors).
                pad_before = (valid_topleft - bbox.topleft_xyz) // source_mag
                pad_after = (bbox.bottomright_xyz - valid_bottomright) // source_mag
                cube_buffer_channels = np.pad(
                    cube_buffer_channels,
                    [(0, 0)] + list(zip(pad_before, pad_after)),
                    mode="symmetric",
                )

            for channel_index in range(num_channels):
                cube_buffer = cube_buffer_channels[channel_index]

                if cube_buffer.any():
                    # Downsample the buffer
                    data_cube = downsample_cube(
                        cube_buffer,
                        mag_factors.to_list(),
                        interpolation_mode,
                    )

                    buffer_bbox = target_bbox.with_topleft_xyz(
                        target_offset
                    ).with_size_xyz(data_cube.shape)
                    if C_AXIS in buffer_bbox.axes:
                        buffer_bbox = buffer_bbox.with_bounds(C_AXIS, new_size=1)

                    # Add missing axes to the data_cube if bbox is nd
                    data_cube = buffer_bbox.xyz_array_to_bbox_shape(data_cube)

                    slices: list[int | slice] = list(buffer_bbox.to_slices_xyz())
                    if C_AXIS in buffer_bbox.axes:
                        slices[buffer_bbox.index.c] = channel_index

                    file_buffer[tuple(slices)] = data_cube

        # Write the downsampled buffer to target
        target_view.write(file_buffer, absolute_bounding_box=target_bbox)

    except Exception as exc:
        logger.exception(f"Downsampling of target {target_bbox} failed with {exc}")
        raise exc
