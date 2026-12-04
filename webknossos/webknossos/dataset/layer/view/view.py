import warnings
from collections.abc import Callable, Generator, Iterator
from typing import (
    TYPE_CHECKING,
    Any,
)

import numpy as np
from cluster_tools import Executor
from upath import UPath

from .... import utils
from ....dataset_properties import DataFormat
from ....geometry import (
    BoundingBox,
    Mag,
    NDBoundingBox,
    NormalizedBoundingBox,
    Vec3Int,
    Vec3IntLike,
    VecInt,
)
from ....geometry.constants import C_AXIS, CXYZ_AXES, X_AXIS, XYZ_AXES, Y_AXIS, Z_AXIS
from ....geometry.vec_int import VecIntLike
from ....utils import (
    count_defined_values,
    get_rich_progress,
    wait_and_ensure_success,
    warn_deprecated,
)
from ._array import ArrayInfo, BaseArray, Zarr2Array, Zarr3Array

if TYPE_CHECKING:
    from ..._utils.buffered_slice_reader import BufferedSliceReader
    from ..._utils.buffered_slice_writer import BufferedSliceWriter


def _assert_check_equality(args: tuple["View", "View", int]) -> None:
    view_a, view_b, _ = args
    assert np.all(view_a.read() == view_b.read())


class View:
    """A View represents a bounding box to a region of a specific StorageBackend with additional functionality.

    The View class provides a way to access and manipulate a specific region of data within a dataset.
    Write operations are restricted to the defined bounding box. Views are designed to be easily passed
    around as parameters and can be used to efficiently work with subsets of larger datasets.

    Examples:
        ```python
        from webknossos.dataset import Dataset, View
        dataset = Dataset.open("path/to/dataset")

        # Get a view for a specific layer at mag 1
        layer = dataset.get_layer("color")
        view = layer.get_mag("1").get_view(size=(100, 100, 10))

        # Read data from the view
        data = view.read()

        # Write data to the view (if not read_only)
        import numpy as np
        view.write(np.zeros(view.bounding_box.in_mag(view.mag).size))
        ```
    """

    _path: UPath
    _data_format: DataFormat
    _normalized_bounding_box: NormalizedBoundingBox | None
    _read_only: bool
    _cached_array: BaseArray | None
    _mag: Mag

    def __init__(
        self,
        path_to_mag_view: UPath,
        bounding_box: NormalizedBoundingBox
        | None,  # in mag 1, absolute coordinates, optional only for mag_view since it overwrites the bounding_box property
        mag: Mag,
        data_format: DataFormat,
        read_only: bool = False,
        cached_array: BaseArray | None = None,
        dimension_names: tuple[str, ...] | None = None,
    ):
        """Initialize a View instance for accessing and manipulating dataset regions.

        Note: Do not use this constructor manually. Instead use `View.get_view()`
        (also available on a `MagView`) to get a `View`.

        Args:
            path_to_mag_view (Path): Path to the magnification view directory.
            bounding_box (NDBoundingBox | None): The bounding box in mag 1 absolute coordinates.
                Optional only for mag_view since it overwrites the bounding_box property.
            mag (Mag): Magnification level of the view.
            read_only (bool, optional): Whether the view is read-only. Defaults to False.

        Examples:
            ```python
            # The recommended way to create a View is through get_view():
            layer = dataset.get_layer("color")
            mag_view = layer.get_mag("1")
            view = mag_view.get_view(size=(100, 100, 10))
            ```
        """
        from .mag_view import MagView

        if not isinstance(self, MagView) and bounding_box is None:
            raise ValueError("Please provide a bounding box when creating a View.")

        self._path = path_to_mag_view
        self._data_format = data_format
        self._normalized_bounding_box = bounding_box
        self._read_only = read_only
        self._cached_array = cached_array
        self._dimension_names = dimension_names
        self._mag = mag

    @property
    def data_format(self) -> DataFormat:
        """The data format that this view reads and writes.

        Usually this is the `data_format` of the layer. For remote mags it depends on
        how the mag is accessed, e.g. zarr streaming always serves `DataFormat.Zarr`.
        """
        return self._data_format

    @property
    def info(self) -> ArrayInfo:
        """Get information about the array structure and properties.

        Returns:
            ArrayInfo: Object containing array metadata such as data type,
                bounding box, and other array-specific information.

        Examples:
            ```python
            view = layer.get_mag("1").get_view(size=(100, 100, 10))
            array_info = view.info
            print(f"Data type: {array_info.data_type}")
            print(f"Shape: {array_info.bounding_box.size}")
            ```
        """
        return self._array.info

    @property
    def bounding_box(self) -> NDBoundingBox:
        """Gets the bounding box of this view.

        The bounding box defines the region of interest within the dataset in absolute
        coordinates at magnification level 1. It specifies both the position and size
        of the view's data.

        Returns:
            NDBoundingBox: A bounding box object representing the view's boundaries
                in absolute coordinates at magnification level 1.

        Examples:
            ```python
            view = layer.get_mag("1").get_view(size=(100, 100, 10))
            bbox = view.bounding_box
            print(f"Top-left corner: {bbox.topleft}")
            print(f"Size: {bbox.size}")
            ```
        """
        return self.normalized_bounding_box.denormalize()

    @property
    def normalized_bounding_box(self) -> NormalizedBoundingBox:
        """Gets the bounding box with axes normalized to include the channel dimension.

        Returns:
            NormalizedBoundingBox: Bounding box with channel axis included
        """
        assert self._normalized_bounding_box is not None, (
            "Invalid state. Non-MagView views must have a bounding box."
        )
        return self._normalized_bounding_box

    @property
    def num_channels(self) -> int:
        """Gets the number of channels in this view.

        Returns:
            int: Number of channels
        """
        return self.normalized_bounding_box.size.get(C_AXIS, 1)

    @property
    def mag(self) -> Mag:
        """Gets the magnification level of this view.

        The magnification level determines the resolution at which the data is accessed.
        A higher magnification number means lower resolution (e.g., mag 2 means every
        second voxel, mag 4 means every fourth voxel, etc.).

        Returns:
            Mag: The magnification level of this view.

        Examples:
            ```python
            view = layer.get_mag("1").get_view(size=(100, 100, 10))
            print(f"Current magnification: {view.mag}")
            ```
        """
        return self._mag

    @property
    def read_only(self) -> bool:
        """Indicates whether this view is read-only.

        When a view is read-only, write operations are not permitted. This property
        helps prevent accidental modifications to the dataset.

        Returns:
            bool: True if the view is read-only, False if write operations are allowed.

        Examples:
            ```python
            view = layer.get_mag("1").get_view(size=(100, 100, 10))
            if not view.read_only:
                view.write(data)
            else:
                print("Cannot modify read-only view")
            ```
        """
        return self._read_only

    def _normalize_axes_with_channel_start(
        self, bbox: NDBoundingBox
    ) -> NormalizedBoundingBox:
        normalized_bbox = bbox.normalize_axes(self.num_channels)
        if (
            C_AXIS not in bbox.axes
            and C_AXIS in normalized_bbox.axes
            and C_AXIS in self.normalized_bounding_box.axes
        ):
            # Start at the view's first channel, which is non-zero for
            # layers with a `channelIndex`.
            normalized_bbox = normalized_bbox.with_bounds(
                C_AXIS, self.normalized_bounding_box.topleft.c, self.num_channels
            )
        return normalized_bbox

    def _get_mag1_bbox(
        self,
        *,
        abs_mag1_bbox: NDBoundingBox | None = None,
        rel_mag1_bbox: NDBoundingBox | None = None,
        abs_mag1_offset: Vec3IntLike | None = None,
        rel_mag1_offset: Vec3IntLike | None = None,
        mag1_size: Vec3IntLike | None = None,
        current_mag_size: Vec3IntLike | None = None,
    ) -> NormalizedBoundingBox:
        num_bboxes = count_defined_values([abs_mag1_bbox, rel_mag1_bbox])
        num_offsets = count_defined_values([abs_mag1_offset, rel_mag1_offset])
        num_sizes = count_defined_values([mag1_size, current_mag_size])
        if num_bboxes == 0:
            assert num_offsets != 0, "You must supply an offset or a bounding box."
            assert num_sizes != 0, (
                "When supplying an offset, you must also supply a size. Alternatively, supply a bounding box."
            )
            assert num_offsets == 1, "Only one offset can be supplied."
            assert num_sizes == 1, "Only one size can be supplied."
        else:
            assert num_bboxes == 1, "Only one bounding-box can be supplied."
            assert num_offsets == 0, (
                "A bounding-box was supplied, you cannot also supply an offset."
            )
            assert num_sizes == 0, (
                "A bounding-box was supplied, you cannot also supply a size."
            )

        if abs_mag1_bbox is not None:
            return self._normalize_axes_with_channel_start(abs_mag1_bbox)

        if rel_mag1_bbox is not None:
            return self._normalize_axes_with_channel_start(rel_mag1_bbox).offset(
                self.bounding_box.topleft
            )

        mag_vec = self._mag.to_vec3_int()
        if rel_mag1_offset is not None:
            abs_mag1_offset = self.bounding_box.topleft_xyz + Vec3Int(rel_mag1_offset)

        if current_mag_size is not None:
            mag1_size = Vec3Int(current_mag_size) * mag_vec

        assert abs_mag1_offset is not None, "No offset was supplied."
        assert mag1_size is not None, "No size was supplied."

        assert {X_AXIS, Y_AXIS, Z_AXIS} <= set(self.bounding_box.axes), (
            "The delivered offset and size require the view to have x, y and z axes."
        )

        return self.normalized_bounding_box.with_topleft_xyz(
            abs_mag1_offset
        ).with_size_xyz(mag1_size)

    def _normalize_bbox(
        self,
        bbox: BoundingBox | NDBoundingBox | None,
        relative: bool = False,
    ) -> NDBoundingBox | None:
        if not isinstance(bbox, BoundingBox):
            return bbox
        view_bbox = self.normalized_bounding_box
        if relative:
            return (
                view_bbox.with_topleft(VecInt.zeros(view_bbox.axes))
                .with_topleft_xyz(bbox.topleft)
                .with_size_xyz(bbox.size)
            )
        return view_bbox.with_topleft_xyz(bbox.topleft).with_size_xyz(bbox.size)

    def write(
        self,
        data: np.ndarray,
        *,
        allow_unaligned: bool = False,
        relative_offset: Vec3IntLike | None = None,  # in mag1
        absolute_offset: Vec3IntLike | None = None,  # in mag1
        relative_bounding_box: NDBoundingBox | None = None,  # in mag1
        absolute_bounding_box: NDBoundingBox | None = None,  # in mag1
    ) -> None:
        """Write data to the view at a specified location.

        This method writes array data to the view's region. If no position parameters
        are provided, data is written to the view's bounding box. The write location
        can be specified using either offset parameters or bounding boxes.

        Args:
            data (np.ndarray): The data to write. For 3D data, shape should
                be (x, y, z). For multi-channel 3D data, shape should be (channels, x, y, z).
                For n-dimensional data, the axes must match the bounding box axes of the layer.
                Shape must match the target region size.
            allow_unaligned (bool, optional): If True, allows writing data to without
                being aligned to the shard shape. Defaults to False.
            relative_offset (Vec3IntLike | None, optional): Offset relative to view's
                position in Mag(1) coordinates. Defaults to None.
            absolute_offset (Vec3IntLike | None, optional): Absolute offset in Mag(1)
                coordinates. Defaults to None.
            relative_bounding_box (NDBoundingBox | None, optional): Bounding box relative
                to view's position in Mag(1) coordinates. Defaults to None.
            absolute_bounding_box (NDBoundingBox | None, optional): Absolute bounding box
                in Mag(1) coordinates. Defaults to None.

        Raises:
            AssertionError: If:
                - View is read-only
                - Data dimensions don't match the target region
                - Number of channels doesn't match the dataset
                - Write region is outside the view's bounding box
                - Multiple positioning parameters are provided
            ValueError: If the data shape doesn't match the size of the target region.

        Examples:
            ```python
            import numpy as np
            from webknossos.dataset import Dataset, View

            # Write to entire view's region
            view = layer.get_mag("1").get_view(size=(100, 100, 10))
            data = np.zeros(view.bounding_box.in_mag(view.mag).size)
            view.write(data)

            # Write with relative offset
            data = np.ones((50, 50, 5))  # Smaller region
            view.write(data, relative_offset=(10, 10, 0))

            # Write multi-channel data
            rgb_data = np.zeros((3, 100, 100, 10))  # 3 channels
            rgb_view = color_layer.get_mag("1").get_view(size=(100, 100, 10))
            rgb_view.write(rgb_data)

            # Write with absolute bounding box
            bbox = BoundingBox((0, 0, 0), (100, 100, 10))
            view.write(data, absolute_bounding_box=bbox)
            ```

        Note:
            - Only one positioning parameter (offset or bounding_box) should be used
            - For compressed data, writes should align with shards
            - For segmentation layers, call refresh_largest_segment_id() after writing
            - The view's magnification affects the actual data resolution
            - Data shape must match the target region size
        """
        if self.read_only:
            raise RuntimeError("Cannot write data to an read_only View")

        if all(
            i is None
            for i in [
                absolute_offset,
                relative_offset,
                absolute_bounding_box,
                relative_bounding_box,
            ]
        ):
            if len(data.shape) == len(self.bounding_box):
                shape_in_current_mag = data.shape
            elif len(data.shape) + 1 == len(self.bounding_box):
                shape_in_current_mag = (1,) + data.shape
            else:
                shape_in_current_mag = data.shape[1:]

            absolute_bounding_box = (
                self.bounding_box.with_size(shape_in_current_mag)
                .from_mag_to_mag1(self._mag)
                .with_topleft(self.bounding_box.topleft)
            )

        if (absolute_bounding_box or relative_bounding_box) is not None:
            data_shape = None
        else:
            data_shape = Vec3Int(data.shape[-3:])

        self_bbox = self.normalized_bounding_box
        if self_bbox.axes == CXYZ_AXES:
            if len(data.shape) == 3:
                assert self_bbox.size.c == 1, (
                    f"The number of channels of the dataset ({self_bbox.size.c}) does not match the number of channels of the passed data (1)"
                )
                data = np.expand_dims(data, axis=0)
            elif len(data.shape) == 4:
                assert self_bbox.size.c == data.shape[self_bbox.index.c], (
                    f"The number of channels of the dataset ({self_bbox.size.c}) does not match the number of channels of the passed data ({data.shape[self_bbox.index.c]})"
                )
            else:
                raise ValueError(
                    f"The passed data has to have the dimensions (c, x, y, z) or (x, y, z), got shape {data.shape}"
                )
        else:
            if C_AXIS in self_bbox.axes:
                assert self_bbox.size.c == data.shape[self_bbox.index.c], (
                    f"The number of channels of the dataset ({self_bbox.size.c}) does not match the number of channels of the passed data ({data.shape[self_bbox.index.c]})"
                )
            assert len(data.shape) == len(self_bbox.axes), (
                f"The passed data has to have the dimensions {self_bbox.axes}, got shape {data.shape}"
            )

        mag1_bbox = self._get_mag1_bbox(
            rel_mag1_offset=relative_offset,
            abs_mag1_offset=absolute_offset,
            rel_mag1_bbox=relative_bounding_box,
            abs_mag1_bbox=absolute_bounding_box,
            current_mag_size=data_shape,
        )
        assert self_bbox.contains_bbox(mag1_bbox), (
            f"The bounding box to write {mag1_bbox} is larger than the view's bounding box {self_bbox}"
        )

        current_mag_bbox = mag1_bbox.in_mag(self._mag)

        self._check_write_shape(data, mag1_bbox)

        if not allow_unaligned:
            if self._data_format == DataFormat.WKW and not self._is_compressed():
                try:
                    self._check_shard_alignment(current_mag_bbox)
                except ValueError:
                    shard_shape = self.info.shard_shape
                    warnings.warn(
                        f"[WARNING] The bounding box to write {current_mag_bbox} is not aligned with the shard shape {shard_shape}. "
                        "This was supported for uncompressed WKW datasets, but is deprecated now because of issues with performance and concurrent writes. "
                        "Either, ensure that you write shard-aligned chunks OR pass allow_unaligned=True. When using the latter, take care to not write concurrently."
                    )
            else:
                self._check_shard_alignment(current_mag_bbox)

        if self._is_compressed():
            for current_mag_bbox, chunked_data in self._prepare_compressed_write(
                current_mag_bbox, data
            ):
                self._array.write(current_mag_bbox, chunked_data)
        else:
            self._array.write(current_mag_bbox, data)

    def _check_write_shape(
        self, data: np.ndarray, mag1_bbox: NormalizedBoundingBox
    ) -> None:
        current_mag_bbox = mag1_bbox.in_mag(self._mag)
        c_index = current_mag_bbox.index.c if C_AXIS in current_mag_bbox.axes else None
        expected_shape = tuple(current_mag_bbox.size)
        data_shape = tuple(data.shape)
        if c_index is not None and len(data_shape) + 1 == len(expected_shape):
            # data without channel axis
            data_shape = data_shape[:c_index] + (1,) + data_shape[c_index:]
        # the number of channels is validated separately
        if len(data_shape) != len(expected_shape) or any(
            actual != expected
            for i, (actual, expected) in enumerate(zip(data_shape, expected_shape))
            if i != c_index
        ):
            raise ValueError(
                f"The shape of the passed data {data.shape} does not match the size "
                f"of the bounding box to write {expected_shape} "
                f"(axes {current_mag_bbox.axes}, in {self._mag})."
            )

    def _resolve_cxyz_write(
        self,
        data: np.ndarray,
        relative_offset: Vec3IntLike | None,
        absolute_offset: Vec3IntLike | None,
        relative_bounding_box: NDBoundingBox | None,
        absolute_bounding_box: NDBoundingBox | None,
    ) -> tuple[np.ndarray, dict]:
        """Reorder cxyz data to storage order and build write location kwargs.

        For standard axes the original positioning args are returned unchanged;
        for non-standard axes the bbox is resolved to an absolute_bounding_box.
        """
        self_bbox = self.normalized_bounding_box
        if self_bbox.axes in (CXYZ_AXES, XYZ_AXES):
            return View._reorder_cxyz_to_storage(data, self_bbox.axes), dict(
                relative_offset=relative_offset,
                absolute_offset=absolute_offset,
                relative_bounding_box=relative_bounding_box,
                absolute_bounding_box=absolute_bounding_box,
            )
        assert (relative_bounding_box is not None) or (
            absolute_bounding_box is not None
        ), (
            "write_cxyz with non-standard axis ordering requires an explicit "
            "relative_bounding_box or absolute_bounding_box"
        )
        mag1_bbox = self._get_mag1_bbox(
            rel_mag1_bbox=relative_bounding_box,
            abs_mag1_bbox=absolute_bounding_box,
        )
        return View._reorder_cxyz_to_storage(data, mag1_bbox.axes), dict(
            absolute_bounding_box=mag1_bbox,
        )

    def write_cxyz(
        self,
        data: np.ndarray,
        *,
        allow_unaligned: bool = False,
        relative_offset: Vec3IntLike | None = None,  # in mag1
        absolute_offset: Vec3IntLike | None = None,  # in mag1
        relative_bounding_box: NDBoundingBox | None = None,  # in mag1
        absolute_bounding_box: NDBoundingBox | None = None,  # in mag1
    ) -> None:
        """Write data from a (c, x, y, z) ordered array to the view.

        Accepts data always in ``(c, x, y, z)`` axis order regardless of the
        underlying storage axis ordering, reordering axes internally as needed.

        Args:
            data (np.ndarray): 4D array in ``(c, x, y, z)`` order.
            allow_unaligned (bool, optional): If True, allows writing data without
                being aligned to the shard shape. Defaults to False.
            relative_offset (Vec3IntLike | None, optional): Offset relative to view's
                position in Mag(1) coordinates. Defaults to None.
            absolute_offset (Vec3IntLike | None, optional): Absolute offset in Mag(1)
                coordinates. Defaults to None.
            relative_bounding_box (NDBoundingBox | None, optional): Bounding box relative
                to view's position in Mag(1) coordinates. Defaults to None.
            absolute_bounding_box (NDBoundingBox | None, optional): Absolute bounding box
                in Mag(1) coordinates. Defaults to None.
        """
        assert len(data.shape) == 4, (
            f"write_cxyz expects a 4D (c, x, y, z) array, got shape {data.shape}"
        )
        absolute_bounding_box = self._normalize_bbox(
            absolute_bounding_box, relative=False
        )
        relative_bounding_box = self._normalize_bbox(
            relative_bounding_box, relative=True
        )

        data, write_loc = self._resolve_cxyz_write(
            data,
            relative_offset,
            absolute_offset,
            relative_bounding_box,
            absolute_bounding_box,
        )
        self.write(data, allow_unaligned=allow_unaligned, **write_loc)

    @staticmethod
    def _reorder_cxyz_to_storage(
        data: np.ndarray, storage_axes: tuple[str, ...]
    ) -> np.ndarray:
        """Reorder a 4D ``(c, x, y, z)`` array to the given storage axis order.

        Cxyz axes absent from ``storage_axes`` are squeezed (they must have size 1).
        Extra non-cxyz axes in ``storage_axes`` are inserted as size-1 dimensions.
        """
        # validate: cxyz axes absent from storage must be size 1 in input
        for i, axis in enumerate(CXYZ_AXES):
            if axis not in storage_axes:
                assert data.shape[i] == 1, (
                    f"Cannot write '{axis}' axis (size {data.shape[i]}) "
                    f"to a layer that has no '{axis}' axis"
                )
        # squeeze missing cxyz axes from the input
        axes_to_squeeze = tuple(
            i for i, a in enumerate(CXYZ_AXES) if a not in storage_axes
        )
        if axes_to_squeeze:
            data = data.squeeze(axis=axes_to_squeeze)
        # remaining axes in data are the cxyz axes present in storage, in cxyz order
        remaining = [a for a in CXYZ_AXES if a in storage_axes]
        # extra storage axes (non-cxyz) get new size-1 dimensions appended
        extra = [a for a in storage_axes if a not in set(CXYZ_AXES)]
        for _ in extra:
            data = np.expand_dims(data, axis=-1)
        # reorder from [remaining..., extra...] to storage order
        all_current = remaining + extra
        src = [all_current.index(a) for a in storage_axes]
        return np.moveaxis(data, src, list(range(len(storage_axes))))

    def _check_shard_alignment(self, bbox: NormalizedBoundingBox) -> None:
        """Check that the bounding box is aligned with the shard grid"""
        shard_shape = self.info.shard_shape
        shard_bbox = bbox.align_with_mag(shard_shape, ceil=True)
        self_bbox = self.normalized_bounding_box
        if shard_bbox.intersected_with(self_bbox.in_mag(self._mag)) != bbox:
            raise ValueError(
                f"The bounding box to write {bbox} is not aligned with the shard shape {shard_shape}. "
                + "This is disallowed because of issues with performance and concurrent writes. "
                + "Either, ensure that you write shard-aligned chunks OR pass allow_unaligned=True. "
                + f"When using the latter, take care to not write concurrently. Bounding box: {self_bbox}"
            )

    def _prepare_compressed_write(
        self,
        current_mag_bbox: NormalizedBoundingBox,
        data: np.ndarray,
    ) -> Iterator[tuple[NormalizedBoundingBox, np.ndarray]]:
        """This method takes an arbitrary sized chunk of data with an accompanying bbox,
        divides these into chunks of shard_shape size and delegates
        the preparation to _prepare_compressed_write_chunk."""

        chunked_bboxes = current_mag_bbox.chunk(
            self._array.info.shard_shape,
            chunk_border_alignments=self._array.info.shard_shape,
        )
        for chunked_bbox in chunked_bboxes:
            source_slice = chunked_bbox.offset(-current_mag_bbox.topleft).to_slices()
            yield self._prepare_compressed_write_chunk(chunked_bbox, data[source_slice])

    def _prepare_compressed_write_chunk(
        self,
        current_mag_bbox: NormalizedBoundingBox,
        data: np.ndarray,
    ) -> tuple[NormalizedBoundingBox, np.ndarray]:
        """This method takes an arbitrary sized chunk of data with an accompanying bbox
        (ideally not larger than a shard) and enlarges that chunk to fit the shard it
        resides in (by reading the entire shard data and writing the passed data ndarray
        into the specified volume). That way, the returned data can be written as a whole
        shard which is a requirement for compressed WKW writes. For Zarr and Zarr3,
        chunks matching the shard grid intersected with the view's bounding box are
        returned without reading the shard."""

        shard_shape = self._array.info.shard_shape
        aligned_bbox = current_mag_bbox.align_with_mag(shard_shape, ceil=True)

        if (
            self._data_format in (DataFormat.Zarr, DataFormat.Zarr3)
            and aligned_bbox.intersected_with(
                self.normalized_bounding_box.in_mag(self._mag)
            )
            == current_mag_bbox
        ):
            # Tensorstore merges partial shard writes and keeps the existing data
            # outside of the written region.
            if current_mag_bbox != aligned_bbox:
                # Border chunks are cast like a numpy assignment would cast them.
                data = data.astype(self._array.info.voxel_type, copy=False)
            return current_mag_bbox, data

        if current_mag_bbox != aligned_bbox:
            # The data bbox should either be aligned or match the dataset's bounding box:
            aligned_data = self._read_without_checks(aligned_bbox)

            index_slice = current_mag_bbox.offset(-aligned_bbox.topleft).to_slices()
            # overwrite the specified data
            aligned_data[index_slice] = data
            return aligned_bbox, aligned_data

        return current_mag_bbox, data

    def read(
        self,
        size: Vec3IntLike
        | None = None,  # usually in mag1, in current mag if offset is given
        *,
        relative_offset: Vec3IntLike | None = None,  # in mag1
        absolute_offset: Vec3IntLike | None = None,  # in mag1
        relative_bounding_box: NDBoundingBox | None = None,  # in mag1
        absolute_bounding_box: NDBoundingBox | None = None,  # in mag1
    ) -> np.ndarray:
        """Read data from the view at a specified location.

        This method provides flexible ways to read data from the view's region. If no
        parameters are provided, it reads the entire view's bounding box. The region
        to read can be specified using either offset+size combinations or bounding boxes.

        Args:
            size (Vec3IntLike | None, optional): Size of region to read. Specified in
                Mag(1) coordinates. Defaults to None.
            relative_offset (Vec3IntLike | None, optional): Offset relative to the view's
                position in Mag(1) coordinates. Must be used with size. Defaults to None.
            absolute_offset (Vec3IntLike | None, optional): Absolute offset in Mag(1)
                coordinates. Must be used with size. Defaults to None.
            relative_bounding_box (NDBoundingBox | None, optional): Bounding box relative
                to the view's position in Mag(1) coordinates. Defaults to None.
            absolute_bounding_box (NDBoundingBox | None, optional): Absolute bounding box
                in Mag(1) coordinates. Defaults to None.

        Returns:
            np.ndarray: The requested data as a numpy array. The shape will be
                (channels, x, y, z). Areas outside the dataset are zero-padded.

        Raises:
            AssertionError: If incompatible parameters are provided (e.g., both
                offset+size and bounding_box) or if the requested region is empty.

        Examples:
            ```python
            # Read entire view's data
            view = layer.get_mag("1").get_view(size=(100, 100, 10))
            data = view.read()  # Returns (1, x, y, z) array for single-channel data

            # Read with relative offset and size
            data = view.read(
                relative_offset=(10, 10, 0),  # Offset from view's position
                size=(50, 50, 10)            # Size in Mag(1) coordinates
            )

            # Read with absolute bounding box
            bbox = BoundingBox((0, 0, 0), (100, 100, 10))
            data = view.read(absolute_bounding_box=bbox)

            # Read from multi-channel data
            view = color_layer.get_mag("1").get_view(size=(100, 100, 10))
            data = view.read()  # Returns (channels, x, y, z) array
            ```

        Note:
            - Use only one method to specify the region (offset+size or bounding_box)
            - All coordinates are in Mag(1)
            - The returned array always has the shape (C, X, Y, Z), even for single channel data
            - Regions outside the dataset are automatically zero-padded
            - The view's magnification affects the actual data resolution
            - Data shape must match the target region size
        """
        mag1_bbox = self._resolve_read_bbox(
            size,
            relative_offset,
            absolute_offset,
            relative_bounding_box,
            absolute_bounding_box,
            "read",
        )
        return self._read_without_checks(mag1_bbox.in_mag(self._mag))

    def _resolve_read_bbox(
        self,
        size: Vec3IntLike | None,
        relative_offset: Vec3IntLike | None,
        absolute_offset: Vec3IntLike | None,
        relative_bounding_box: NDBoundingBox | None,
        absolute_bounding_box: NDBoundingBox | None,
        method_name: str,
    ) -> NormalizedBoundingBox:
        current_mag_size: Vec3IntLike | None
        mag1_size: Vec3IntLike | None
        if absolute_bounding_box is None and relative_bounding_box is None:
            if size is None:
                assert relative_offset is None and absolute_offset is None, (
                    "You must supply size, when reading with an offset."
                )
                absolute_bounding_box = self.bounding_box
                current_mag_size = None
                mag1_size = None
            else:
                if relative_offset is None and absolute_offset is None:
                    offset_param = (
                        "relative_offset" if type(self) is View else "absolute_offset"
                    )
                    warnings.warn(
                        f"[DEPRECATION] Using view.{method_name}(size=my_vec) only with a size is deprecated. "
                        + f"Please use view.{method_name}({offset_param}=(0, 0, 0), size=size_vec * view.mag.to_vec3_int()) instead.",
                        DeprecationWarning,
                    )
                    current_mag_size = size
                    mag1_size = None
                else:
                    current_mag_size = None
                    mag1_size = size

            if all(
                i is None
                for i in [absolute_offset, relative_offset, absolute_bounding_box]
            ):
                relative_offset = Vec3Int.zeros()
        else:
            assert size is None, (
                f"Cannot supply a size when using bounding_box in view.{method_name}()"
            )
            current_mag_size = None
            mag1_size = None

        mag1_bbox = self._get_mag1_bbox(
            rel_mag1_offset=relative_offset,
            abs_mag1_offset=absolute_offset,
            rel_mag1_bbox=relative_bounding_box,
            abs_mag1_bbox=absolute_bounding_box,
            current_mag_size=current_mag_size,
            mag1_size=mag1_size,
        )
        assert not mag1_bbox.is_empty(), (
            f"The size ({mag1_bbox.size} in mag1) contains a zero. "
            + "All dimensions must be strictly larger than '0'."
        )
        assert mag1_bbox.topleft.get(C_AXIS, 0) >= 0, (
            f"The channel offset ({mag1_bbox.topleft.c}) must not be negative."
        )
        return mag1_bbox

    def read_xyz(
        self,
        *,
        relative_bounding_box: NDBoundingBox | None = None,
        absolute_bounding_box: NDBoundingBox | None = None,
    ) -> np.ndarray:
        """Read n-dimensional data and convert it to 3D XYZ format.

        This method is designed for handling n-dimensional data (n > 3) and converting
        it to strictly 3D data ordered as (X, Y, Z). It is primarily used internally
        by operations that require 3D data like downsampling, upsampling, and compression.

        When provided with a BoundingBox where additional dimensions (beyond X, Y, Z)
        have a shape of 1, it returns an array containing only the 3D spatial data.
        This ensures compatibility with operations that expect purely 3-dimensional input.

        Args:
            relative_bounding_box (NDBoundingBox | None, optional): Bounding box relative
                to view's position in Mag(1) coordinates. Defaults to None.
            absolute_bounding_box (NDBoundingBox | None, optional): Absolute bounding box
                in Mag(1) coordinates. Defaults to None.

        Returns:
            np.ndarray: The requested data as a numpy array with dimensions ordered as
                (channels, X, Y, Z) data. Areas outside the dataset are zero-padded.

        Examples:
            ```python
            # Read entire view's data in XYZ order
            view = layer.get_mag("1").get_view(size=(100, 100, 10))
            xyz_data = view.read_xyz()  # Returns (X, Y, Z) array

            # Read with relative bounding box
            bbox = NDBoundingBox((10, 10, 0), (50, 50, 10), axis=("x", "y", "z"), index=(1, 2, 3))
            xyz_data = view.read_xyz(relative_bounding_box=bbox)
            ```

        Note:
            - If no bounding box is provided, reads the entire view's region
            - Only one bounding box parameter should be specified
            - The returned array's axes are ordered differently from read()
            - All coordinates are in Mag(1)
        """
        warn_deprecated("read_xyz", "read_cxyz")
        mag1_bbox = self._get_mag1_bbox(
            rel_mag1_bbox=relative_bounding_box,
            abs_mag1_bbox=absolute_bounding_box,
        )

        data = self._read_without_checks(mag1_bbox.in_mag(self._mag))
        # transform data to xyz order
        if C_AXIS in mag1_bbox.axes:
            data = np.moveaxis(
                data,
                (mag1_bbox.index.c,) + mag1_bbox.index_xyz.to_tuple(),
                [0, 1, 2, 3],
            )
        else:
            data = np.expand_dims(data, axis=0)
            data = np.moveaxis(
                data,
                mag1_bbox.index_xyz.to_tuple(),
                [1, 2, 3],
            )
        # all additional axes have been moved to the end; they must all be size 1
        extra_axes = [a for a in mag1_bbox.axes if a not in CXYZ_AXES]
        for i, axis in enumerate(extra_axes):
            size = data.shape[4 + i]
            if size != 1:
                raise ValueError(
                    f"Cannot read into (c, x, y, z) format: extra axis '{axis}' "
                    f"has size {size} > 1. Use read() and handle the extra axis manually."
                )
        data = data.squeeze(axis=tuple(range(4, len(data.shape))))
        return data

    def read_cxyz(
        self,
        size: Vec3IntLike
        | None = None,  # usually in mag1, in current mag if offset is given
        *,
        relative_offset: Vec3IntLike | None = None,  # in mag1
        absolute_offset: Vec3IntLike | None = None,  # in mag1
        relative_bounding_box: NDBoundingBox | None = None,  # in mag1
        absolute_bounding_box: NDBoundingBox | None = None,  # in mag1
    ) -> np.ndarray:
        """Read data from the view and return it in ``(c, x, y, z)`` axis order.

        Equivalent to :meth:`read` but always returns a 4-D array ordered as
        ``(channels, x, y, z)`` regardless of the underlying storage axis ordering.
        If the array does not have a channel axis, one of size 1 is added.

        Args:
            size (Vec3IntLike | None, optional): Size of region to read in Mag(1)
                coordinates. Defaults to None.
            relative_offset (Vec3IntLike | None, optional): Offset relative to the
                view's position in Mag(1) coordinates. Defaults to None.
            absolute_offset (Vec3IntLike | None, optional): Absolute offset in Mag(1)
                coordinates. Defaults to None.
            relative_bounding_box (NDBoundingBox | None, optional): Bounding box
                relative to the view's position in Mag(1) coordinates. Defaults to None.
            absolute_bounding_box (NDBoundingBox | None, optional): Absolute bounding
                box in Mag(1) coordinates. Defaults to None.

        Returns:
            np.ndarray: Data as a 4-D numpy array with shape ``(c, x, y, z)``.
                Areas outside the dataset are zero-padded.

        Examples:
            ```python
            # Read entire view's data in cxyz order
            view = layer.get_mag("1").get_view(size=(100, 100, 10))
            data = view.read_cxyz()  # Always returns (c, x, y, z) array

            # Read with relative offset and size
            data = view.read_cxyz(relative_offset=(10, 10, 0), size=(50, 50, 10))
            ```
        """
        absolute_bounding_box = self._normalize_bbox(
            absolute_bounding_box, relative=False
        )
        relative_bounding_box = self._normalize_bbox(
            relative_bounding_box, relative=True
        )

        mag1_bbox = self._resolve_read_bbox(
            size,
            relative_offset,
            absolute_offset,
            relative_bounding_box,
            absolute_bounding_box,
            "read_cxyz",
        )
        data = self._read_without_checks(mag1_bbox.in_mag(self._mag))
        # reorder to (c, x, y, z), inserting a size-1 axis for each missing cxyz axis
        storage_axes = mag1_bbox.axes
        source_positions = []
        next_appended = len(storage_axes)
        for axis in CXYZ_AXES:
            if axis in storage_axes:
                source_positions.append(storage_axes.index(axis))
            else:
                data = np.expand_dims(data, axis=-1)
                source_positions.append(next_appended)
                next_appended += 1
        data = np.moveaxis(data, source_positions, [0, 1, 2, 3])
        # squeeze any extra non-cxyz axes that were moved to positions 4+;
        # they must all be size 1 or the data can't be collapsed to (c, x, y, z)
        extra_axes = [a for a in storage_axes if a not in CXYZ_AXES]
        for i, axis in enumerate(extra_axes):
            size = data.shape[4 + i]
            if size != 1:
                raise ValueError(
                    f"Cannot read into (c, x, y, z) format: extra axis '{axis}' "
                    f"has size {size} > 1. Use read() and handle the extra axis manually."
                )
        data = data.squeeze(axis=tuple(range(4, len(data.shape))))
        return data

    def _read_without_checks(
        self,
        current_mag_bbox: NormalizedBoundingBox,
    ) -> np.ndarray:
        data = self._array.read(current_mag_bbox)
        return data

    def get_view(
        self,
        size: Vec3IntLike | None = None,
        *,
        relative_offset: Vec3IntLike | None = None,  # in mag1
        absolute_offset: Vec3IntLike | None = None,  # in mag1
        relative_bounding_box: NDBoundingBox | None = None,  # in mag1
        absolute_bounding_box: NDBoundingBox | None = None,  # in mag1
        read_only: bool | None = None,
    ) -> "View":
        """Create a new view restricted to a specified region.

        This method returns a new View instance that represents a subset of the current
        view's data. The new view can be specified using various coordinate systems
        and can optionally be made read-only.

        Args:
            size (Vec3IntLike | None, optional): Size of the new view. Must be specified
                when using any offset parameter. Defaults to None.
            relative_offset (Vec3IntLike | None, optional): Offset relative to current
                view's position in Mag(1) coordinates. Must be used with size. Defaults to None.
            absolute_offset (Vec3IntLike | None, optional): Absolute offset in Mag(1)
                coordinates. Must be used with size. Defaults to None.
            relative_bounding_box (NDBoundingBox | None, optional): Bounding box relative
                to current view's position in Mag(1) coordinates. Defaults to None.
            absolute_bounding_box (NDBoundingBox | None, optional): Absolute bounding box
                in Mag(1) coordinates. Defaults to None.
            read_only (bool | None, optional): Whether the new view should be read-only.
                If None, inherits from parent view. Defaults to None.

        Returns:
            View: A new View instance representing the specified region.

        Raises:
            AssertionError: If:
                - Multiple positioning parameters are provided
                - Size is missing when using offset parameters
                - Non-read-only subview requested from read-only parent
                - Non-read-only subview extends beyond parent's bounds

        Examples:
            ```python
            # Create view from MagView
            mag1 = layer.get_mag("1")
            view = mag1.get_view(absolute_offset=(10, 20, 30), size=(100, 200, 300))

            # Create subview within bounds
            sub_view = view.get_view(
                relative_offset=(50, 60, 70),
                size=(10, 120, 230)
            )

            # Create read-only subview (can extend beyond bounds)
            large_view = view.get_view(
                relative_offset=(50, 60, 70),
                size=(999, 120, 230),
                read_only=True
            )

            # Use bounding box instead of offset+size
            bbox = BoundingBox((10, 10, 0), (50, 50, 10))
            bbox_view = view.get_view(relative_bounding_box=bbox)
            ```

        Note:
            - Use only one method to specify the region (offset+size or bounding_box)
            - All coordinates are in Mag(1)
            - Non-read-only views must stay within parent view's bounds
            - Read-only views can extend beyond parent view's bounds
            - The view's magnification affects the actual data resolution
        """
        if read_only is None:
            read_only = self.read_only
        else:
            assert read_only or not self.read_only, (
                "Failed to get subview. The calling view is read_only. Therefore, the subview also has to be read_only."
            )

        current_mag_size: Vec3IntLike | None
        mag1_size: Vec3IntLike | None
        if relative_bounding_box is None and absolute_bounding_box is None:
            if size is None:
                assert relative_offset is None and absolute_offset is None, (
                    "You must supply a size, when using get_view with an offset."
                )
                current_mag_size = None
                mag1_size = self.bounding_box.size
            else:
                if relative_offset is None and absolute_offset is None:
                    if type(self) is View:
                        offset_param = "relative_offset"
                    else:
                        offset_param = "absolute_offset"
                    warnings.warn(
                        "[DEPRECATION] Using view.get_view(size=my_vec) only with a size is deprecated. "
                        + f"Please use view.get_view({offset_param}=(0, 0, 0), size=size_vec * view.mag.to_vec3_int()) instead.",
                        DeprecationWarning,
                    )
                    current_mag_size = size
                    mag1_size = None
                else:
                    current_mag_size = None
                    mag1_size = size

            if relative_offset is None and absolute_offset is None:
                relative_offset = Vec3Int.zeros()
        else:
            assert size is None, (
                "Cannot supply a size when using bounding_box in view.get_view()"
            )
            current_mag_size = None
            mag1_size = None

        mag1_bbox = self._get_mag1_bbox(
            abs_mag1_bbox=absolute_bounding_box,
            rel_mag1_bbox=relative_bounding_box,
            rel_mag1_offset=relative_offset,
            abs_mag1_offset=absolute_offset,
            current_mag_size=current_mag_size,
            mag1_size=mag1_size,
        )
        if not self.bounding_box.is_empty():
            assert not mag1_bbox.is_empty(), (
                f"The size ({mag1_bbox.size} in mag1) contains a zero. "
                + "All dimensions must be strictly larger than '0'."
            )
        assert mag1_bbox.topleft.is_positive(), (
            f"The offset ({mag1_bbox.topleft} in mag1) must not contain negative dimensions."
        )

        if not read_only:
            assert self.normalized_bounding_box.contains_bbox(mag1_bbox), (
                f"The bounding box of the new subview {mag1_bbox} is larger than the view's bounding box {self.bounding_box}. "
                + "This is only allowed for read-only views."
            )

            shard_shape = self._array.info.shard_shape
            current_mag_bbox = mag1_bbox.in_mag(self._mag)
            current_mag_aligned_bbox = current_mag_bbox.align_with_mag(
                shard_shape, ceil=True
            )
            # The data bbox should either be aligned or match the dataset's bounding box:
            current_mag_view_bbox = self.normalized_bounding_box.in_mag(self._mag)
            if current_mag_bbox != current_mag_view_bbox.intersected_with(
                current_mag_aligned_bbox, dont_assert=True
            ):
                bbox_str = str(current_mag_bbox)
                if self._mag != Mag(1):
                    bbox_str += f" ({mag1_bbox} in Mag 1)"
                warnings.warn(
                    "[WARNING] get_view() was called without shard alignment. "
                    + f"The requested bounding box {bbox_str} is not aligned with the shard shape {shard_shape}. "
                    + "Please only use sequentially, parallel access across such views is error-prone.",
                    UserWarning,
                )

        return View(
            self._path,
            bounding_box=mag1_bbox,
            mag=self._mag,
            data_format=self._data_format,
            read_only=read_only,
            cached_array=self._cached_array,
            dimension_names=self._get_dimension_names(),
        )

    def get_buffered_slice_writer(
        self,
        buffer_size: int | None = None,
        dimension: str | int = Z_AXIS,
        *,
        relative_offset: Vec3IntLike | None = None,  # in mag1
        absolute_offset: Vec3IntLike | None = None,  # in mag1
        relative_bounding_box: NDBoundingBox | None = None,  # in mag1
        absolute_bounding_box: NDBoundingBox | None = None,  # in mag1
        use_logging: bool = False,
        allow_unaligned: bool = False,
    ) -> "BufferedSliceWriter":
        """Get a buffered writer for efficiently writing data slices.

        Creates a BufferedSliceWriter that allows efficient writing of data slices by
        buffering multiple slices before performing the actual write operation.

        Args:
            buffer_size (int): Number of slices to buffer before performing a write.
                Defaults to the size of the shard in the `dimension`.
            dimension (str | int): Axis along which to write slices (0=x, 1=y, 2=z).
                Defaults to "z".
            relative_offset (Vec3IntLike | None): Offset in mag1 coordinates, relative
                to the current view's position. Mutually exclusive with absolute_offset.
                Defaults to None.
            absolute_offset (Vec3IntLike | None): Offset in mag1 coordinates in
                absolute dataset coordinates. Mutually exclusive with relative_offset.
                Defaults to None.
            relative_bounding_box (NDBoundingBox | None): Bounding box in mag1
                coordinates, relative to the current view's offset. Mutually exclusive
                with absolute_bounding_box. Defaults to None.
            absolute_bounding_box (NDBoundingBox | None): Bounding box in mag1
                coordinates in absolute dataset coordinates. Mutually exclusive with
                relative_bounding_box. Defaults to None.
            use_logging (bool): Whether to enable logging of write operations.
                Defaults to False.
            allow_unaligned (bool): Whether to allow unaligned writes. Defaults to False.

        Returns:
            BufferedSliceWriter: A writer object for buffered slice writing.

        Examples:
            ```python
            view = layer.get_mag("1").get_view(size=(100, 100, 10))

            # Create a buffered writer with default settings
            with view.get_buffered_slice_writer() as writer:
                # Write slices efficiently
                for z in range(10):
                    slice_data = np.zeros((100, 100))  # Your slice data
                    writer.send(slice_data)

            # Create a writer with custom buffer size and offset
            with view.get_buffered_slice_writer(
                buffer_size=5,
                relative_offset=(10, 10, 0)
            )
            ```

        Note:
            - Larger buffer sizes can improve performance but use more memory
            - Remember to use the writer in a context manager
            - Only one positioning parameter should be specified
        """
        from ..._utils.buffered_slice_writer import (
            BufferedSliceWriter,
            _parse_dimension,
        )

        assert not self._read_only, (
            "Cannot get a buffered slice writer on a read-only view."
        )

        dimension = _parse_dimension(dimension)
        if buffer_size is None:
            buffer_size = self.info.shard_shape.get(dimension)

        return BufferedSliceWriter(
            view=self,
            buffer_size=buffer_size,
            dimension=dimension,
            relative_offset=relative_offset,
            absolute_offset=absolute_offset,
            relative_bounding_box=relative_bounding_box,
            absolute_bounding_box=absolute_bounding_box,
            use_logging=use_logging,
            allow_unaligned=allow_unaligned,
        )

    def get_buffered_slice_reader(
        self,
        buffer_size: int | None = None,
        dimension: str | int = Z_AXIS,
        *,
        relative_bounding_box: NDBoundingBox | None = None,  # in mag1
        absolute_bounding_box: NDBoundingBox | None = None,  # in mag1
        use_logging: bool = False,
    ) -> "BufferedSliceReader":
        """Get a buffered reader for efficiently reading data slices.

        Creates a BufferedSliceReader that allows efficient reading of data slices by
        buffering multiple slices in memory. This is particularly useful when reading
        large datasets slice by slice.

        Args:
            buffer_size (int): Number of slices to read per request and to buffer
                in memory at once. Defaults to the chunk size in the `dimension`.
            dimension (str | int): Axis along which to read slices (0=x, 1=y, 2=z).
                Defaults to "z".
            relative_bounding_box (NDBoundingBox | None): Bounding box in mag1 coordinates,
                relative to the current view's offset. Mutually exclusive with
                absolute_bounding_box. Defaults to None.
            absolute_bounding_box (NDBoundingBox | None): Bounding box in mag1 coordinates
                in absolute dataset coordinates. Mutually exclusive with
                relative_bounding_box. Defaults to None.
            use_logging (bool): Whether to enable logging of read operations.

        Returns:
            BufferedSliceReader: A reader object that yields data slices.

        Examples:
            ```python
            view = layer.get_mag("1").get_view(size=(100, 100, 10))

            # Create a reader with default settings (z-slices)
            with view.get_buffered_slice_reader() as reader:
                for slice_data in reader:
                    process_slice(slice_data)

            # Read y-slices with custom buffer size
            with view.get_buffered_slice_reader(
                buffer_size=10,
                dimension="y",
                relative_offset=(10, 0, 0)
            ) as reader:
            ```

        Note:
            - Larger buffer sizes reduce the number of requests but use more memory
            - Choose dimension based on your data access pattern
            - Only one positioning parameter should be specified
            - The reader can be used as an iterator
        """
        from ..._utils.buffered_slice_reader import BufferedSliceReader
        from ..._utils.buffered_slice_writer import _parse_dimension

        dimension = _parse_dimension(dimension)
        if buffer_size is None:
            buffer_size = self.info.chunk_shape.get(dimension)

        return BufferedSliceReader(
            view=self,
            buffer_size=buffer_size,
            dimension=dimension,
            relative_bounding_box=relative_bounding_box,
            absolute_bounding_box=absolute_bounding_box,
            use_logging=use_logging,
        )

    def for_each_chunk(
        self,
        func_per_chunk: Callable[[tuple["View", int]], None],
        *,
        chunk_shape: Vec3IntLike | None = None,  # in Mag(1)
        executor: Executor | None = None,
        progress_desc: str | None = None,
    ) -> None:
        """Process each chunk of the view with a given function.

        Divides the view into chunks and applies a function to each chunk, optionally in parallel.
        This is useful for processing large datasets in manageable pieces, with optional
        progress tracking and parallel execution.

        Args:
            func_per_chunk (Callable[[tuple[View, int]], None]): Function to apply to each chunk.
                Takes a tuple of (chunk_view, chunk_index) as argument. The chunk_index can be
                used for progress tracking or logging.
            chunk_shape (Vec3IntLike | None, optional): Size of each chunk in Mag(1) coordinates.
                If None, uses one chunk per file based on the dataset's file dimensions.
                Defaults to None.
            executor (Executor | None, optional): Executor for parallel processing.
                If None, processes chunks sequentially. Defaults to None.
            progress_desc (str | None, optional): Description for progress bar.
                If None, no progress bar is shown. Defaults to None.

        Examples:
            ```python
            from webknossos.utils import named_partial

            # Define processing function
            def process_chunk(args: tuple[View, int], threshold: float) -> None:
                chunk_view, chunk_idx = args
                data = chunk_view.read()
                # Process data...
                chunk_view.write(processed_data)
                print(f"Processed chunk {chunk_idx}")

            # Sequential processing with progress bar
            view.for_each_chunk(
                named_partial(process_chunk, threshold=0.5),
                chunk_shape=(64, 64, 64),
                progress_desc="Processing chunks"
            )
            ```

        Note:
            - Each chunk is processed independently, making this suitable for parallel execution
            - For non-read-only views, chunks must align with file boundaries
            - Progress tracking shows total volume processed
            - Memory usage depends on chunk_shape and parallel execution settings
            - When using an executor, ensure thread/process safety in func_per_chunk
            - The view's magnification affects the actual data resolution
        """
        if chunk_shape is None:
            chunk_shape = self._get_file_dimensions_mag1()
        else:
            chunk_shape = Vec3Int(chunk_shape)
            self._check_chunk_shape(chunk_shape, read_only=self.read_only)

        job_args = []
        for i, chunk in enumerate(self.bounding_box.chunk(chunk_shape, chunk_shape)):
            chunk_view = self.get_view(absolute_bounding_box=chunk)
            job_args.append((chunk_view, i))

        # execute the work for each chunk
        if executor is None:
            if progress_desc is None:
                for args in job_args:
                    func_per_chunk(args)
            else:
                with get_rich_progress() as progress:
                    task = progress.add_task(
                        progress_desc, total=self.bounding_box.volume()
                    )
                    for args in job_args:
                        func_per_chunk(args)
                        current_view: View = args[0]
                        progress.update(
                            task, advance=current_view.bounding_box.volume()
                        )
        else:
            wait_and_ensure_success(
                executor.map_to_futures(func_per_chunk, job_args),
                executor=executor,
                progress_desc=progress_desc,
            )

    def map_chunk(
        self,
        func_per_chunk: Callable[["View"], Any],
        *,
        chunk_shape: Vec3IntLike | None = None,  # in Mag(1)
        executor: Executor | None = None,
        progress_desc: str | None = None,
    ) -> list[Any]:
        """Process each chunk of the view and collect results.

        Similar to for_each_chunk(), but collects and returns the results from each chunk.
        Useful for parallel data analysis or feature extraction where results need to be
        aggregated.

        Args:
            func_per_chunk (Callable[[View], Any]): Function to apply to each chunk.
                Takes a chunk view as argument and returns a result of any type.
            chunk_shape (Vec3IntLike | None, optional): Size of each chunk in Mag(1) coordinates.
                If None, uses one chunk per file based on the dataset's file dimensions.
                Defaults to None.
            executor (Executor | None, optional): Executor for parallel processing.
                If None, processes chunks sequentially. Defaults to None.
            progress_desc (str | None, optional): Description for progress bar.
                If None, no progress bar is shown. Defaults to None.

        Returns:
            list[Any]: List of results from processing each chunk, in chunk order.

        Examples:
            ```python
            from webknossos.utils import named_partial

            # Calculate statistics per chunk
            def chunk_statistics(view: View, min_value: float) -> dict[str, float]:
                data = view.read()
                return {
                    "mean": data[data > min_value].mean(),
                    "std": data[data > min_value].std(),
                    "volume": view.bounding_box.volume()
                }

            # Sequential processing
            stats = view.map_chunk(
                named_partial(chunk_statistics, min_value=0.1),
                chunk_shape=(128, 128, 128)
            )

            # Aggregate results
            total_volume = sum(s["volume"] for s in stats)
            mean_values = [s["mean"] for s in stats]
            ```

        Note:
            - Results are collected in memory, consider memory usage for large datasets
            - Each chunk is processed independently, suitable for parallel execution
            - For non-read-only views, chunks must align with file boundaries
            - When using an executor, ensure thread/process safety in func_per_chunk
            - Results maintain chunk order regardless of execution order
        """
        if chunk_shape is None:
            chunk_shape = self._get_file_dimensions_mag1()
        else:
            chunk_shape = Vec3Int(chunk_shape)
            self._check_chunk_shape(chunk_shape, read_only=self.read_only)

        job_args = []
        for chunk in self.bounding_box.chunk(chunk_shape, chunk_shape):
            chunk_view = self.get_view(absolute_bounding_box=chunk)
            job_args.append(chunk_view)

        # execute the work for each chunk
        with utils.wrap_executor(executor) as executor:
            results = wait_and_ensure_success(
                executor.map_to_futures(func_per_chunk, job_args),
                executor=executor,
                progress_desc=progress_desc,
            )

        return results

    def chunk(
        self,
        chunk_shape: VecIntLike,
        *,
        chunk_border_alignments: VecIntLike | None = None,
        read_only: bool | None = None,
    ) -> Generator["View", None, None]:
        """Generate a sequence of sub-views by chunking the current view.

        Divides the view into smaller, regularly-sized chunks that can be processed
        independently. This is useful for parallel processing or when working with
        large datasets that don't fit in memory.

        Args:
            chunk_shape (VecIntLike): Size of each chunk in Mag(1) coordinates.
            chunk_border_alignments (VecIntLike | None, optional): Alignment of chunk
                borders in Mag(1) coordinates. If None, aligns to (0, 0, 0).
                Defaults to None.
            read_only (bool, optional): Whether the generated chunks should be read-only.
                Defaults to self.read_only.

        Yields:
            View: Sub-views representing each chunk of the original view.

        Examples:
        ```python
        # let 'mag1' be a `MagView`
        chunks = mag1.chunk(chunk_shape=(100, 100, 100), chunk_border_alignments=(50, 50, 50))
        ```
        """
        if read_only is None:
            read_only = self.read_only

        for chunk in self.bounding_box.chunk(chunk_shape, chunk_border_alignments):
            yield self.get_view(absolute_bounding_box=chunk, read_only=read_only)

    def for_zipped_chunks(
        self,
        func_per_chunk: Callable[[tuple["View", "View", int]], None],
        target_view: "View",
        *,
        source_chunk_shape: Vec3IntLike | None = None,  # in Mag(1)
        target_chunk_shape: Vec3IntLike | None = None,  # in Mag(1)
        executor: Executor | None = None,
        progress_desc: str | None = None,
    ) -> None:
        """Process paired chunks from source and target views simultaneously.

        Chunks both the source (self) and target views, then applies a function to each
        corresponding pair of chunks. This is particularly useful for operations that
        transform data between views of different magnifications, like downsampling.

        Args:
            func_per_chunk (Callable[[tuple[View, View, int]], None]): Function to apply
                to each chunk pair. Takes (source_chunk, target_chunk, index) as arguments.
            target_view (View): The target view to write transformed data to.
            source_chunk_shape (Vec3IntLike | None, optional): Size of source chunks
                in Mag(1). If None, uses maximum of source and target file dimensions.
                Defaults to None.
            target_chunk_shape (Vec3IntLike | None, optional): Size of target chunks
                in Mag(1). If None, uses maximum of source and target file dimensions.
                Defaults to None.
            executor (Executor | None, optional): Executor for parallel processing.
                If None, processes chunks sequentially. Defaults to None.
            progress_desc (str | None, optional): Description for progress bar.
                If None, no progress bar is shown. Defaults to None.

        Examples:
            ```python
            # Downsample data from Mag(1) to Mag(2)
            def downsample_chunk(args: tuple[View, View, int]) -> None:
                source_chunk, target_chunk, idx = args
                data = source_chunk.read()
                downsampled = downsample_data(data)  # Your downsampling function
                target_chunk.write(downsampled)
                print(f"Processed chunk pair {idx}")

            # Process with default chunk sizes
            mag1_view.for_zipped_chunks(
                downsample_chunk,
                mag2_view,
                progress_desc="Downsampling data"
            )

            ```

        Note:
            - Source/target view size ratios must match chunk size ratios
            - Target chunks must align with file boundaries to avoid concurrent writes
            - Both views are chunked with matching strides
            - Progress tracks total volume processed
            - Memory usage depends on chunk sizes and parallel execution
        """
        if source_chunk_shape is None or target_chunk_shape is None:
            assert source_chunk_shape is None and target_chunk_shape is None, (
                "Either both source_chunk_shape and target_chunk_shape must be given or none."
            )
            source_chunk_shape = self._get_file_dimensions_mag1().pairmax(
                target_view._get_file_dimensions_mag1()
            )
            target_chunk_shape = source_chunk_shape
        else:
            source_chunk_shape = Vec3Int(source_chunk_shape)
            target_chunk_shape = Vec3Int(target_chunk_shape)
            self._check_chunk_shape(source_chunk_shape, read_only=self.read_only)
            target_view._check_chunk_shape(
                target_chunk_shape, read_only=target_view.read_only
            )

        if self.bounding_box.is_empty() or target_view.bounding_box.is_empty():
            return

        assert np.array_equal(
            self.bounding_box.size_xyz.to_np()
            / target_view.bounding_box.size_xyz.to_np(),
            source_chunk_shape.to_np() / target_chunk_shape.to_np(),
        ), (
            "Calling 'for_zipped_chunks' failed because the ratio of the view sizes "
            + f"(source size = {self.bounding_box.size}, target size = {target_view.bounding_box.size}) "
            + "must be equal to the ratio of the chunk sizes "
            + f"(source_chunk_shape in Mag(1) = {source_chunk_shape}, target_chunk_shape in Mag(1) = {target_chunk_shape})"
        )

        source_views = self.chunk(
            source_chunk_shape, chunk_border_alignments=source_chunk_shape
        )
        target_views = target_view.chunk(
            target_chunk_shape, chunk_border_alignments=target_chunk_shape
        )

        job_args = (
            (source_view, target_view, i)
            for i, (source_view, target_view) in enumerate(
                zip(source_views, target_views)
            )
        )

        # execute the work for each pair of chunks
        if executor is None:
            if progress_desc is None:
                for args in job_args:
                    func_per_chunk(args)
            else:
                with get_rich_progress() as progress:
                    task = progress.add_task(
                        progress_desc, total=self.bounding_box.volume()
                    )
                    for args in job_args:
                        func_per_chunk(args)
                        progress.update(task, advance=args[0].bounding_box.volume())
        else:
            wait_and_ensure_success(
                executor.map_to_futures(func_per_chunk, job_args),
                executor=executor,
                progress_desc=progress_desc,
            )

    def content_is_equal(
        self,
        other: "View",
        *,
        executor: Executor | None = None,
        progress_desc: str | None = None,
        chunk_shape: Vec3IntLike | None = None,
    ) -> bool:
        """Compare the content of this view with another view.

        Performs a chunk-by-chunk comparison of the data in both views. This is more
        memory efficient than reading entire views at once for large datasets.

        Args:
            other (View): The view to compare against.
            executor (Executor | None, optional): Executor for parallel comparison.
                If None, compares sequentially. Defaults to None.
            progress_desc (str | None, optional): Description for progress bar.
                If None, no progress bar is shown. Defaults to None.

        Returns:
            bool: True if the content of both views is identical, False otherwise.

        Examples:
            ```python
            # Compare views sequentially
            if view1.content_is_equal(view2):
                print("Views are identical")
            ```

        Note:
            - Comparison is done chunk by chunk to manage memory usage
            - Views must have the same shape and data type
            - Returns False immediately if shapes or types don't match
            - Progress tracks total volume compared
            - Parallel execution can speed up comparison of large views
        """
        if self.bounding_box.size != other.bounding_box.size:
            return False
        with utils.wrap_executor(executor) as executor:
            # read-only views are required for more flexible chunk shapes
            # otherwise, shard-aligned chunk shapes would be required
            read_only_self = self.get_view(read_only=True)
            read_only_other = other.get_view(read_only=True)
            try:
                read_only_self.for_zipped_chunks(
                    _assert_check_equality,
                    read_only_other,
                    executor=executor,
                    progress_desc=progress_desc or "Comparing contents",
                    source_chunk_shape=chunk_shape,
                    target_chunk_shape=chunk_shape,
                )
            except AssertionError:
                return False
        return True

    def _is_compressed(self) -> bool:
        return self._array.info.compression_mode

    def get_dtype(self) -> np.dtype:
        """
        Returns the dtype per channel of the data. For example `uint8`.
        """
        return self._array.info.voxel_type

    def __repr__(self) -> str:
        return f"View({repr(self._path)}, bounding_box={self.bounding_box})"

    def _check_chunk_shape(self, chunk_shape: Vec3Int, read_only: bool) -> None:
        assert chunk_shape.is_positive(strictly_positive=True), (
            f"The passed parameter 'chunk_shape' {chunk_shape} contains at least one 0. This is not allowed."
        )

        divisor = self.mag.to_vec3_int() * self._array.info.chunk_shape
        if not read_only:
            divisor *= self._array.info.chunks_per_shard
        assert chunk_shape % divisor == Vec3Int.zeros(), (
            f"The chunk_shape {chunk_shape} must be a multiple of "
            + f"mag*chunk_shape{'*chunks_per_shard' if not read_only else ''} of the view, "
            + f"which is {divisor})."
        )

    def _get_file_dimensions(self) -> Vec3Int:
        return self._array.info.shard_shape

    def _get_file_dimensions_mag1(self) -> Vec3Int:
        return Vec3Int(self._get_file_dimensions() * self.mag.to_vec3_int())

    def _get_dimension_names(self) -> tuple[str, ...] | None:
        return self._dimension_names

    @property
    def _array(self) -> BaseArray:
        if self._cached_array is None:
            array_class = BaseArray.get_class(self._data_format)
            dimension_names = self._get_dimension_names()
            if dimension_names is not None and issubclass(
                array_class, (Zarr3Array, Zarr2Array)
            ):
                self._cached_array = array_class.open(self._path, dimension_names)
            else:
                self._cached_array = array_class.open(self._path)
        return self._cached_array

    @_array.deleter
    def _array(self) -> None:
        if self._cached_array is not None:
            self._cached_array.close()
            self._cached_array = None

    def __del__(self) -> None:
        if hasattr(self, "_cached_array"):
            del self._cached_array

    def __getstate__(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        del d["_cached_array"]
        return d

    def __setstate__(self, d: dict[str, Any]) -> None:
        d["_cached_array"] = None
        self.__dict__ = d
