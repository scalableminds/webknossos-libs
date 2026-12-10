import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from importlib.metadata import PackageNotFoundError, version
from logging import getLogger
from typing import (
    Any,
    Literal,
    NotRequired,
    Self,
    TypedDict,
)

import numpy as np
import tensorstore
import wkw
from packaging.version import InvalidVersion, Version
from upath import UPath

from webknossos.dataset._utils.tensorstore_helpers import TS_CONTEXT, _make_kvstore
from webknossos.dataset._utils.tinywkw import TinyWkwArray
from webknossos.dataset_properties import DataFormat
from webknossos.geometry import (
    C_AXIS,
    CXYZ_AXES,
    X_AXIS,
    XY_AXES,
    XYZ_AXES,
    Y_AXIS,
    Z_AXIS,
    BoundingBox,
    NormalizedBoundingBox,
    Vec3Int,
)
from webknossos.utils import call_with_retries, is_fs_path

logger = getLogger(__name__)


def _can_reference_source_data() -> bool:
    # Older tensorstore versions drop data when referencing C-ordered source
    # arrays with more than one channel (google/tensorstore#300).
    try:
        return Version(version("tensorstore")) >= Version("0.1.87")
    except (PackageNotFoundError, InvalidVersion):
        return False


_CAN_REFERENCE_SOURCE_DATA = _can_reference_source_data()


def _is_power_of_two(num: int) -> bool:
    return num & (num - 1) == 0


def _chunk_dim(shape: tuple[int | None, ...] | None, index: int) -> int:
    """Reads a single dimension from a tensorstore chunk shape, which is
    expected to be fully specified for arrays opened by this module."""
    value = shape[index] if shape is not None else None
    assert value is not None, f"Expected a fully specified chunk shape, got {shape}"
    return value


def _codec_json(array: tensorstore.TensorStore) -> dict[str, Any]:
    """Reads the codec spec of an opened array as json, which is expected
    to always be present."""
    assert array.codec is not None, "Expected the array to have a codec spec."
    return array.codec.to_json()


class ArrayException(Exception):
    pass


@dataclass(frozen=True)
class ArrayInfo:
    data_format: DataFormat
    voxel_type: np.dtype
    chunk_shape: Vec3Int
    shard_shape: Vec3Int
    bounding_box: NormalizedBoundingBox = field(
        default_factory=lambda: NormalizedBoundingBox(
            (0, 0, 0, 0), (1, 1, 1, 1), axes=CXYZ_AXES
        )
    )
    compression_mode: bool = False

    @property
    def chunks_per_shard(self) -> Vec3Int:
        return self.shard_shape // self.chunk_shape

    @property
    def ndim(self) -> int:
        return len(self.bounding_box)


class Zarr3ChunkKeyEncodingConfiguration(TypedDict):
    separator: Literal["/", "."]


class Zarr3ChunkKeyEncoding(TypedDict):
    name: Literal["default"]
    configuration: Zarr3ChunkKeyEncodingConfiguration


class Zarr3Codec(TypedDict):
    name: Literal["bytes", "gzip", "zstd", "blosc", "crc32c", "transpose"]
    configuration: NotRequired[dict[str, Any]]


def _default_zarr3_codecs(ndim: int, compression: bool) -> tuple[Zarr3Codec, ...]:
    codecs: tuple[Zarr3Codec, ...] = (
        {
            "name": "transpose",
            "configuration": {"order": [ndim - i - 1 for i in range(ndim)]},
        },
        {
            "name": "bytes",
            "configuration": {"endian": "little"},
        },
    )
    if compression:
        zstd_codec: Zarr3Codec = {
            "name": "zstd",
            "configuration": {"level": 5, "checksum": True},
        }
        codecs += (zstd_codec,)
    return codecs


def _default_zarr3_chunk_key_encoding() -> Zarr3ChunkKeyEncoding:
    return {
        "name": "default",
        "configuration": {"separator": "/"},
    }


@dataclass(frozen=True)
# pyrefly: ignore[bad-class-definition]
class Zarr3ArrayInfo(ArrayInfo):
    data_format = DataFormat.Zarr3
    codecs: tuple[Zarr3Codec, ...] = ()
    chunk_key_encoding: Zarr3ChunkKeyEncoding = field(
        default_factory=_default_zarr3_chunk_key_encoding
    )
    compression_mode: bool = field(init=False, default=True)

    def __post_init__(self) -> None:
        if len(self.codecs) == 0:
            object.__setattr__(
                self, "codecs", _default_zarr3_codecs(self.ndim, True)
            )  #
        object.__setattr__(
            self,
            "compression_mode",
            any(c["name"] in ("gzip", "zstd", "blosc") for c in self.codecs),
        )

    @classmethod
    def from_array_info(cls, array_info: ArrayInfo) -> "Zarr3ArrayInfo":
        if isinstance(array_info, cls):
            return array_info
        else:
            return cls(
                data_format=DataFormat.Zarr3,
                bounding_box=array_info.bounding_box,
                voxel_type=array_info.voxel_type,
                chunk_shape=array_info.chunk_shape,
                shard_shape=array_info.shard_shape,
                codecs=_default_zarr3_codecs(
                    array_info.ndim, array_info.compression_mode
                ),
            )

    @property
    def zarr3_config(self) -> "Zarr3Config":
        return Zarr3Config(
            codecs=self.codecs,
            chunk_key_encoding=self.chunk_key_encoding,
        )


@dataclass(frozen=True)
class Zarr3Config:
    codecs: Sequence[Zarr3Codec] | None = None
    chunk_key_encoding: Zarr3ChunkKeyEncoding | None = None

    @classmethod
    def with_defaults(
        cls, config: "Zarr3Config | bool | None", ndim: int
    ) -> "Zarr3Config":
        if isinstance(config, bool):
            return cls(
                codecs=_default_zarr3_codecs(ndim, config),
                chunk_key_encoding=_default_zarr3_chunk_key_encoding(),
            )
        if config is None:
            return cls(
                codecs=_default_zarr3_codecs(ndim, True),
                chunk_key_encoding=_default_zarr3_chunk_key_encoding(),
            )
        if config.codecs is None:
            config = replace(config, codecs=_default_zarr3_codecs(ndim, True))
        if config.chunk_key_encoding is None:
            config = replace(
                config, chunk_key_encoding=_default_zarr3_chunk_key_encoding()
            )
        return config


class BaseArray(ABC):
    data_format = DataFormat.WKW

    _path: UPath

    def __init__(self, path: UPath):
        self._path = path

    @property
    @abstractmethod
    def info(self) -> ArrayInfo:
        pass

    @classmethod
    @abstractmethod
    def open(_cls, path: UPath) -> "BaseArray":
        classes = (WKWArray, Zarr3Array, Zarr2Array)
        for cls in classes:
            try:
                array = cls.open(path)
                return array
            except ArrayException:  # noqa: PERF203 `try`-`except` within a loop incurs performance overhead
                pass
        raise ArrayException(f"Could not open the array at {path}.")

    @classmethod
    @abstractmethod
    def create(cls, path: UPath, array_info: ArrayInfo) -> "BaseArray":
        pass

    @abstractmethod
    def read(self, bbox: NormalizedBoundingBox) -> np.ndarray:
        pass

    @abstractmethod
    def write(self, bbox: NormalizedBoundingBox, data: np.ndarray) -> None:
        pass

    @abstractmethod
    def resize(self, new_bbox: NormalizedBoundingBox) -> None:
        pass

    @abstractmethod
    def list_bounding_boxes(self) -> Iterator[NormalizedBoundingBox]:
        "The bounding boxes are measured in voxels of the current mag."

    @abstractmethod
    def close(self) -> None:
        pass

    @staticmethod
    def get_class(data_format: DataFormat) -> type["BaseArray"]:
        if data_format == DataFormat.WKW:
            return WKWArray
        if data_format == DataFormat.Zarr3:
            return Zarr3Array
        if data_format == DataFormat.Zarr:
            return Zarr2Array
        if data_format == DataFormat.NeuroglancerPrecomputed:
            return NeuroglancerPrecomputedArray
        if data_format == DataFormat.N5:
            return N5Array
        raise ValueError(f"Array format `{data_format}` is invalid.")


class WKWArray(BaseArray):
    data_format = DataFormat.WKW

    _cached_wkw_dataset: wkw.Dataset | TinyWkwArray | None

    def __init__(self, path: UPath):
        super().__init__(path)
        self._cached_wkw_dataset = None

    @classmethod
    def open(cls, path: UPath) -> "WKWArray":
        header_path = path / "header.wkw"

        if header_path.exists() and header_path.is_file():
            return cls(path)
        raise ArrayException(
            f"Could not open WKW array at {path}. `header.wkw` not found."
        )

    @property
    def info(self) -> ArrayInfo:
        header = self._wkw_dataset.header
        return ArrayInfo(
            data_format=self.data_format,
            # wkw stores the numpy scalar type (e.g. np.uint8), not a dtype.
            voxel_type=np.dtype(header.voxel_type),
            compression_mode=header.block_type != wkw.Header.BLOCK_TYPE_RAW,
            chunk_shape=Vec3Int.full(header.block_len),
            shard_shape=Vec3Int.full(
                header.file_len,
            )
            * Vec3Int.full(header.block_len),
            bounding_box=NormalizedBoundingBox(
                (0, 0, 0, 0),
                (header.num_channels, 0, 0, 0),
                axes=CXYZ_AXES,
            ),
        )

    @classmethod
    def create(cls, path: UPath, array_info: ArrayInfo) -> "WKWArray":
        assert array_info.data_format == cls.data_format
        assert array_info.bounding_box.axes == CXYZ_AXES

        assert array_info.chunk_shape.is_uniform(), (
            f"`chunk_shape` needs to be uniform for WKW storage. Got {array_info.chunk_shape}."
        )
        assert _is_power_of_two(array_info.chunk_shape.x), (
            f"`chunk_shape` needs to be a power of 2 for WKW storage. Got {array_info.chunk_shape.x}."
        )
        assert 1 <= array_info.chunk_shape.x and array_info.chunk_shape.x <= 32768, (
            f"`chunk_shape` needs to be a value between 1 and 32768 for WKW storage. Got {array_info.chunk_shape.x}."
        )

        assert array_info.chunks_per_shard.is_uniform(), (
            f"`chunks_per_shard` needs to be uniform for WKW storage. Got {array_info.chunks_per_shard}."
        )
        assert _is_power_of_two(array_info.chunks_per_shard.x), (
            f"`chunks_per_shard` needs to be a power of 2 for WKW storage. Got {array_info.chunks_per_shard.x}."
        )
        assert (
            1 <= array_info.chunks_per_shard.x
            and array_info.chunks_per_shard.x <= 32768
        ), (
            f"`chunks_per_shard` needs to be a value between 1 and 32768 for WKW storage. Got {array_info.chunks_per_shard.x}."
        )

        if is_fs_path(path):
            try:
                wkw.Dataset.create(
                    str(path),
                    wkw.Header(
                        voxel_type=np.dtype(array_info.voxel_type).type,
                        num_channels=array_info.bounding_box.size.c,
                        block_len=array_info.chunk_shape.x,
                        file_len=array_info.chunks_per_shard.x,
                        block_type=(
                            wkw.Header.BLOCK_TYPE_LZ4HC
                            if array_info.compression_mode
                            else wkw.Header.BLOCK_TYPE_RAW
                        ),
                    ),
                ).close()
            except wkw.wkw.WKWException as e:
                raise ArrayException(f"Exception while creating array {path}") from e
        else:
            try:
                from webknossos.dataset._utils.tinywkw import ChunkType, TinyWkwHeader

                TinyWkwArray.create(
                    path,
                    TinyWkwHeader(
                        chunk_shape=array_info.chunk_shape,
                        shard_shape=array_info.shard_shape,
                        chunk_type=(
                            ChunkType.LZ4
                            if array_info.compression_mode
                            else ChunkType.RAW
                        ),
                        voxel_type=array_info.voxel_type,
                        num_channels=array_info.bounding_box.size.c,
                    ),
                )
            except Exception as e:
                raise ArrayException(f"Exception while creating array {path}") from e
        return WKWArray(path)

    def read(self, bbox: NormalizedBoundingBox) -> np.ndarray:
        assert bbox.axes == CXYZ_AXES
        topleft = bbox.topleft.xyz
        if topleft.is_positive():
            return self._wkw_dataset.read(topleft, bbox.size.xyz)

        # Negative coordinates cannot be stored, so they are zero-padded.
        header = self._wkw_dataset.header
        out = np.zeros(
            (header.num_channels,) + bbox.size.xyz.to_tuple(),
            dtype=header.voxel_type,
            order="F",
        )
        clamped_topleft = topleft.pairmax(0)
        clamped_size = bbox.bottomright.xyz - clamped_topleft
        if clamped_size.is_positive(strictly_positive=True):
            start = clamped_topleft - topleft
            out[:, start.x :, start.y :, start.z :] = self._wkw_dataset.read(
                clamped_topleft, clamped_size
            )
        return out

    def write(self, bbox: NormalizedBoundingBox, data: np.ndarray) -> None:
        assert bbox.axes == CXYZ_AXES
        self._wkw_dataset.write(bbox.topleft.xyz, data)

    def resize(self, new_bbox: NormalizedBoundingBox) -> None:
        pass

    def list_bounding_boxes(self) -> Iterator[NormalizedBoundingBox]:
        def _extract_num(s: str) -> int:
            match = re.search("[0-9]+", s)
            assert match is not None
            return int(match[0])

        def _extract_file_index(file_path: UPath) -> Vec3Int:
            z, y, x = [_extract_num(el) for el in file_path.parts[-3:]]
            return Vec3Int(x, y, z)

        shard_shape = self.info.shard_shape
        for file_path in self._path.glob("*/**/*.wkw"):
            cube_index = _extract_file_index(file_path)
            cube_offset = cube_index * shard_shape

            yield BoundingBox(cube_offset, shard_shape).normalize_axes(
                self.info.bounding_box.size.c
            )

    def close(self) -> None:
        if self._cached_wkw_dataset is not None:
            self._cached_wkw_dataset.close()
            self._cached_wkw_dataset = None

    @property
    def _wkw_dataset(self) -> wkw.Dataset | TinyWkwArray:
        if self._cached_wkw_dataset is None:
            if is_fs_path(self._path):
                try:
                    self._cached_wkw_dataset = wkw.Dataset.open(
                        str(self._path)
                    )  # No need to pass the header to the wkw.Dataset
                except wkw.wkw.WKWException as e:
                    raise ArrayException(
                        f"Exception while opening WKW array for {self._path}"
                    ) from e
            else:
                try:
                    self._cached_wkw_dataset = TinyWkwArray.open(self._path)
                except Exception as e:
                    raise ArrayException(
                        f"Exception while opening WKW array for {self._path}"
                    ) from e
        return self._cached_wkw_dataset

    @_wkw_dataset.deleter
    def _wkw_dataset(self) -> None:
        self.close()

    def __del__(self) -> None:
        del self._cached_wkw_dataset

    def __getstate__(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        del d["_cached_wkw_dataset"]
        return d

    def __setstate__(self, d: dict[str, Any]) -> None:
        d["_cached_wkw_dataset"] = None
        self.__dict__ = d


class TensorStoreArray(BaseArray):
    _cached_array: tensorstore.TensorStore | None
    _cached_info: tuple[tensorstore.TensorStore, ArrayInfo] | None
    _tensorstore_data_format: str
    _dimension_names: tuple[str, ...] | None

    def __init__(
        self,
        path: UPath,
        _cached_array: tensorstore.TensorStore | None = None,
        dimension_names: tuple[str, ...] | None = None,
    ):
        """`dimension_names` (e.g. from the `axisOrder` of the layer properties)
        take precedence over the dimension names in the array's metadata, if their
        number matches the array's rank."""
        super().__init__(path)
        self._dimension_names = dimension_names
        self._cached_info = None
        self._cached_array = (
            None
            if _cached_array is None
            else self._apply_dimension_names(_cached_array)
        )

    @property
    def info(self) -> ArrayInfo:
        # Reading the info is costly (and with tensorstore 0.1.87 leaks memory on
        # every `spec().to_json()`), but it only changes with the opened array.
        array = self._array
        if self._cached_info is None or self._cached_info[0] is not array:
            self._cached_info = (array, self._read_info(array))
        return self._cached_info[1]

    @abstractmethod
    def _read_info(self, array: tensorstore.TensorStore) -> ArrayInfo:
        pass

    def _apply_dimension_names(
        self, array: tensorstore.TensorStore
    ) -> tensorstore.TensorStore:
        if (
            self._dimension_names is not None
            and len(self._dimension_names) == array.rank
            and array.domain.labels != self._dimension_names
        ):
            return array[tensorstore.d[:].label[self._dimension_names]]
        return array

    @staticmethod
    def _get_array_dimensions(
        array: tensorstore.TensorStore,
    ) -> tuple[Vec3Int, Vec3Int, NormalizedBoundingBox]:
        axes = array.domain.labels
        axes = tuple(C_AXIS if a == "channel" else a for a in axes)
        array_chunk_shape = array.chunk_layout.read_chunk.shape
        array_shard_shape = array.chunk_layout.write_chunk.shape

        chunk_shape = Vec3Int.ones()
        shard_shape = Vec3Int.ones()
        dimension_names: tuple[str, ...] = ()
        if all(a == "" for a in axes):
            if len(array.shape) == 2:
                dimension_names = XY_AXES
                chunk_shape = Vec3Int(
                    _chunk_dim(array_chunk_shape, 0),
                    _chunk_dim(array_chunk_shape, 1),
                    1,
                )
                shard_shape = Vec3Int(
                    _chunk_dim(array_shard_shape, 0),
                    _chunk_dim(array_shard_shape, 1),
                    1,
                )
            elif len(array.shape) == 3:
                dimension_names = XYZ_AXES
                chunk_shape = Vec3Int(
                    _chunk_dim(array_chunk_shape, 0),
                    _chunk_dim(array_chunk_shape, 1),
                    _chunk_dim(array_chunk_shape, 2),
                )
                shard_shape = Vec3Int(
                    _chunk_dim(array_shard_shape, 0),
                    _chunk_dim(array_shard_shape, 1),
                    _chunk_dim(array_shard_shape, 2),
                )
            elif len(array.shape) == 4:
                dimension_names = CXYZ_AXES
                chunk_shape = Vec3Int(
                    _chunk_dim(array_chunk_shape, 1),
                    _chunk_dim(array_chunk_shape, 2),
                    _chunk_dim(array_chunk_shape, 3),
                )
                shard_shape = Vec3Int(
                    _chunk_dim(array_shard_shape, 1),
                    _chunk_dim(array_shard_shape, 2),
                    _chunk_dim(array_shard_shape, 3),
                )
            else:
                raise ArrayException(
                    f"Zarr3 arrays with less than 2 and more than 4 dimensions are not supported without explicit `dimension_names`. Got {len(array.shape)} dimensions."
                )
        else:
            dimension_names = axes
            if X_AXIS in dimension_names and Y_AXIS in dimension_names:
                x_index, y_index = (
                    dimension_names.index(X_AXIS),
                    dimension_names.index(Y_AXIS),
                )
                if Z_AXIS in dimension_names:
                    z_index = dimension_names.index(Z_AXIS)
                    chunk_shape = Vec3Int(
                        _chunk_dim(array_chunk_shape, x_index),
                        _chunk_dim(array_chunk_shape, y_index),
                        _chunk_dim(array_chunk_shape, z_index),
                    )
                    shard_shape = Vec3Int(
                        _chunk_dim(array_shard_shape, x_index),
                        _chunk_dim(array_shard_shape, y_index),
                        _chunk_dim(array_shard_shape, z_index),
                    )
                else:
                    chunk_shape = Vec3Int(
                        _chunk_dim(array_chunk_shape, x_index),
                        _chunk_dim(array_chunk_shape, y_index),
                        1,
                    )
                    shard_shape = Vec3Int(
                        _chunk_dim(array_shard_shape, x_index),
                        _chunk_dim(array_shard_shape, y_index),
                        1,
                    )
            else:
                raise ArrayException(
                    f"Zarr3 arrays without x and y dimensions are not supported. Got {axes} dimensions."
                )

        shape = array.domain.exclusive_max

        return (
            chunk_shape,
            shard_shape,
            NormalizedBoundingBox(
                (0,) * len(dimension_names), shape, axes=dimension_names
            ),
        )

    @classmethod
    def open(cls, path: UPath) -> "TensorStoreArray":
        classes = (Zarr3Array, Zarr2Array)
        for _cls in classes:
            try:
                array = _cls.open(path)
                return array
            except ArrayException:  # noqa: PERF203
                pass
        raise ArrayException(f"Could not open the array at {path}.")

    @classmethod
    def _open_spec(cls, path: UPath) -> dict[str, Any]:
        return {
            "driver": cls._tensorstore_data_format,
            "kvstore": _make_kvstore(path),
        }

    @classmethod
    def _open(cls, path: UPath, dimension_names: tuple[str, ...] | None = None) -> Self:
        try:
            _array = call_with_retries(
                lambda: tensorstore.open(
                    cls._open_spec(path),
                    open=True,
                    create=False,
                    context=TS_CONTEXT,
                    recheck_cached="open",
                ).result(),
                description="Opening tensorstore array",
            )  # check that everything exists
            return cls(path, _array, dimension_names=dimension_names)
        except Exception as exc:
            raise ArrayException(f"Could not open array at {path}.") from exc

    def _requested_domain(self, bbox: NormalizedBoundingBox) -> tensorstore.IndexDomain:
        return tensorstore.IndexDomain(
            bbox.ndim,
            inclusive_min=bbox.topleft.to_tuple(),
            shape=bbox.size.to_tuple(),
        )

    def read(self, bbox: NormalizedBoundingBox) -> np.ndarray:
        array = self._array

        requested_domain = self._requested_domain(bbox)
        available_domain = requested_domain.intersect(array.domain)

        data = call_with_retries(
            lambda: array[available_domain].read(order="F").result(),
            description="Reading tensorstore array",
        )
        if available_domain != requested_domain:
            # needs padding
            out = np.zeros(
                requested_domain.shape, dtype=array.dtype.numpy_dtype, order="F"
            )
            out[
                tuple(
                    slice(start - requested_start, start - requested_start + size)
                    for start, requested_start, size in zip(
                        available_domain.inclusive_min,
                        requested_domain.inclusive_min,
                        data.shape,
                    )
                )
            ] = data
        else:
            out = data
        return out

    def resize(self, new_bbox: NormalizedBoundingBox) -> None:
        array = self._array

        # Align with shards
        shard_shape = self.info.shard_shape
        new_bbox = new_bbox.with_bottomright_xyz(
            new_bbox.bottomright_xyz.ceildiv(shard_shape) * shard_shape
        )
        new_domain = tensorstore.IndexDomain(
            new_bbox.ndim,
            shape=new_bbox.bottomright.to_tuple(),
            implicit_upper_bounds=tuple(True for _ in range(new_bbox.ndim)),
            labels=array.domain.labels,
        )

        if new_domain != array.domain:
            # Check on-disk for changes to shape
            current_array = self._apply_dimension_names(
                call_with_retries(
                    lambda: tensorstore.open(
                        {
                            "driver": self._tensorstore_data_format,
                            "kvstore": _make_kvstore(self._path),
                        },
                        context=TS_CONTEXT,
                        recheck_cached="open",
                    ).result(),
                    description="Opening tensorstore array for resizing",
                )
            )
            if array.domain != current_array.domain:
                raise RuntimeError(
                    f"While resizing the Zarr array at {self._path}, a differing shape ({array.domain} != {current_array.domain}) was found in the currently persisted metadata."
                    + "This is likely happening because multiple processes changed the metadata of this array."
                )

            self._cached_array = call_with_retries(
                lambda: array.resize(
                    inclusive_min=None,
                    exclusive_max=new_domain.exclusive_max,
                    resize_metadata_only=True,
                ).result(),
                description="Resizing tensorstore array",
            )

    def write(self, bbox: NormalizedBoundingBox, data: np.ndarray) -> None:
        assert data.ndim == len(bbox), (
            "The data has to have the same number of dimensions as the bounding box."
        )

        array = self._array

        requested_domain = self._requested_domain(bbox)
        # Referencing `data` instead of copying it is safe: the write is awaited
        # before returning, so the caller cannot modify `data` meanwhile, and
        # TS_CONTEXT has no cache pool that keeps the data afterwards. Revisit
        # this if a cache pool is added to TS_CONTEXT.
        call_with_retries(
            lambda: (
                array[requested_domain]
                .write(
                    data,
                    can_reference_source_data_indefinitely=_CAN_REFERENCE_SOURCE_DATA,
                )
                .result()
            ),
            description="Writing tensorstore array",
        )

    def _chunk_key_encoding(self) -> tuple[Literal["default", "v2"], Literal["/", "."]]:
        raise NotImplementedError

    def _list_bounding_boxes(
        self, kvstore: Any, shard_shape: Vec3Int, shape: NormalizedBoundingBox
    ) -> Iterator[NormalizedBoundingBox]:
        _type, separator = self._chunk_key_encoding()

        def _try_parse_ints(vec: Iterable[Any]) -> list[int] | None:
            output = []
            for value in vec:
                try:
                    output.append(int(value))
                except ValueError:  # noqa: PERF203
                    return None
            return output

        keys = call_with_retries(
            lambda: kvstore.list().result(), description="Listing keys in kvstore"
        )
        for key in keys:
            key_parts = key.decode("utf-8").split(separator)
            if _type == "default":
                if key_parts[0] != C_AXIS:
                    continue
                key_parts = key_parts[1:]
            if len(key_parts) != self._array.ndim:
                continue
            chunk_coords_list = _try_parse_ints(key_parts)
            if chunk_coords_list is None:
                continue

            if shape.axes[0] == C_AXIS:
                chunk_coords = Vec3Int(chunk_coords_list[1:])
            else:
                chunk_coords = Vec3Int(chunk_coords_list)

            yield BoundingBox(chunk_coords * shard_shape, shard_shape).normalize_axes(
                self.info.bounding_box.size.c
            )

    def list_bounding_boxes(self) -> Iterator[NormalizedBoundingBox]:
        kvstore = self._array.kvstore
        assert kvstore is not None, "Expected the array to have a kvstore."

        if kvstore.spec().to_json()["driver"] == "s3":
            raise NotImplementedError(
                "list_bounding_boxes() is not supported for s3 arrays."
            )

        _, shard_shape, shape = self._get_array_dimensions(self._array)

        if shape.axes != CXYZ_AXES and shape.axes != XYZ_AXES:
            raise NotImplementedError(
                "list_bounding_boxes() is not supported for non 3-D arrays."
            )

        # This needs to be a separate function because we need the NotImplementedError
        # to be raised immediately and not part of the iterator.
        return self._list_bounding_boxes(kvstore, shard_shape, shape)

    def close(self) -> None:
        if self._cached_array is not None:
            self._cached_array = None

    @property
    def _array(self) -> tensorstore.TensorStore:
        if self._cached_array is None:
            try:
                self._cached_array = call_with_retries(
                    lambda: tensorstore.open(
                        {
                            "driver": self._tensorstore_data_format,
                            "kvstore": _make_kvstore(self._path),
                        },
                        context=TS_CONTEXT,
                        recheck_cached="open",
                    ).result(),
                    description="Creating tensorstore array",
                )
                self._cached_array = self._apply_dimension_names(self._cached_array)
            except Exception as e:
                raise ArrayException(
                    f"Exception while opening array for {_make_kvstore(self._path)}"
                ) from e
        return self._cached_array

    @_array.deleter
    def _array(self) -> None:
        self.close()

    def __del__(self) -> None:
        del self._cached_array

    def __getstate__(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        del d[""]
        return d

    def __setstate__(self, d: dict[str, Any]) -> None:
        d[""] = None
        self.__dict__ = d


class Zarr3Array(TensorStoreArray):
    data_format = DataFormat.Zarr3
    _tensorstore_data_format = "zarr3"

    @classmethod
    def open(
        cls, path: UPath, dimension_names: tuple[str, ...] | None = None
    ) -> "Zarr3Array":
        return cls._open(path, dimension_names)

    @property
    def info(self) -> Zarr3ArrayInfo:
        info = super().info
        assert isinstance(info, Zarr3ArrayInfo)
        return info

    def _read_info(self, array: tensorstore.TensorStore) -> Zarr3ArrayInfo:
        array_codecs = _codec_json(array)["codecs"]
        chunk_key_encoding = array.spec().to_json()["metadata"]["chunk_key_encoding"]

        chunk_shape, shard_shape, shape = self._get_array_dimensions(array)
        if len(array_codecs) == 1 and array_codecs[0]["name"] == "sharding_indexed":
            return Zarr3ArrayInfo(
                data_format=DataFormat.Zarr3,
                voxel_type=array.dtype.numpy_dtype,
                chunk_shape=chunk_shape,
                shard_shape=shard_shape,
                bounding_box=shape,
                codecs=tuple(array_codecs[0]["configuration"]["codecs"]),
                chunk_key_encoding=chunk_key_encoding,
            )
        return Zarr3ArrayInfo(
            data_format=DataFormat.Zarr3,
            voxel_type=array.dtype.numpy_dtype,
            chunk_shape=chunk_shape,
            shard_shape=shard_shape,
            bounding_box=shape,
            codecs=tuple(array_codecs),
            chunk_key_encoding=chunk_key_encoding,
        )

    @staticmethod
    def _has_compression_codecs(codecs: list[dict[str, str]]) -> bool:
        return any(c["name"] in ("blosc", "gzip", "zstd") for c in codecs)

    @classmethod
    def create(cls, path: UPath, array_info: ArrayInfo) -> "Zarr3Array":
        assert array_info.data_format == cls.data_format
        array_info = Zarr3ArrayInfo.from_array_info(array_info)

        chunk_shape = tuple(
            (
                array_info.bounding_box.size.c
                if axis == C_AXIS
                else array_info.chunk_shape.get(axis, 1)
            )
            for axis in array_info.bounding_box.axes
        )
        shard_shape = tuple(
            (
                array_info.bounding_box.size.c
                if axis == C_AXIS
                else array_info.shard_shape.get(axis, 1)
            )
            for axis in array_info.bounding_box.axes
        )
        shape = tuple(
            shape_a - (shape_a % shard_shape_a)
            for shape_a, shard_shape_a in zip(
                array_info.bounding_box.bottomright, shard_shape
            )
        )
        if chunk_shape == shard_shape:
            codecs: tuple[Any, ...] = array_info.codecs
        else:
            codecs = (
                {
                    "name": "sharding_indexed",
                    "configuration": {
                        "chunk_shape": chunk_shape,
                        "codecs": array_info.codecs,
                        "index_codecs": [
                            {
                                "name": "bytes",
                                "configuration": {"endian": "little"},
                            },
                            {"name": "crc32c"},
                        ],
                    },
                },
            )
        _array = tensorstore.open(
            {
                "driver": str(cls.data_format),
                "kvstore": _make_kvstore(path),
                "metadata": {
                    "data_type": str(array_info.voxel_type),
                    "shape": shape,
                    "chunk_grid": {
                        "name": "regular",
                        "configuration": {"chunk_shape": shard_shape},
                    },
                    "chunk_key_encoding": array_info.chunk_key_encoding,
                    "fill_value": 0,
                    "dimension_names": array_info.bounding_box.axes,
                    "codecs": codecs,
                },
            },
            create=True,
            context=TS_CONTEXT,
            recheck_cached="open",
        ).result()
        return cls(path, _array)

    def _chunk_key_encoding(self) -> tuple[Literal["default", "v2"], Literal["/", "."]]:
        metadata = self._array.spec().to_json()["metadata"]
        chunk_key_encoding = metadata["chunk_key_encoding"]
        _type = chunk_key_encoding["name"]
        separator = chunk_key_encoding.get("configuration", {}).get(
            "separator", "/" if _type == "default" else "."
        )
        assert _type in ["default", "v2"]
        assert separator in ["/", "."]
        return _type, separator


class Zarr2Array(TensorStoreArray):
    data_format = DataFormat.Zarr
    _tensorstore_data_format = "zarr"

    @classmethod
    def open(
        cls, path: UPath, dimension_names: tuple[str, ...] | None = None
    ) -> "Zarr2Array":
        return cls._open(path, dimension_names)

    def _read_info(self, array: tensorstore.TensorStore) -> ArrayInfo:
        chunk_shape, shard_shape, shape = self._get_array_dimensions(array)

        return ArrayInfo(
            data_format=DataFormat.Zarr,
            voxel_type=array.dtype.numpy_dtype,
            compression_mode=_codec_json(array)["compressor"] is not None,
            chunk_shape=chunk_shape,
            shard_shape=shard_shape,
            bounding_box=shape,
        )

    @classmethod
    def create(cls, path: UPath, array_info: ArrayInfo) -> "Zarr2Array":
        assert array_info.data_format == DataFormat.Zarr
        assert array_info.chunks_per_shard == Vec3Int.full(1), (
            "Zarr (version 2) doesn't support sharding, use Zarr3 instead."
        )
        chunk_shape = tuple(
            array_info.bounding_box.size.c
            if axis == C_AXIS
            else getattr(array_info.chunk_shape, axis, 1)
            for axis in array_info.bounding_box.axes
        )
        shape = tuple(
            shape_a - (shape_a % chunk_shape_a)
            for shape_a, chunk_shape_a in zip(
                array_info.bounding_box.bottomright, chunk_shape
            )
        )
        _array = tensorstore.open(
            {
                "driver": "zarr",
                "kvstore": _make_kvstore(path),
                "metadata": {
                    "shape": shape,
                    "chunks": chunk_shape,
                    "dtype": array_info.voxel_type.str,
                    "fill_value": 0,
                    "order": "F",
                    "compressor": (
                        {
                            "id": "zstd",
                            "level": 5,
                        }
                        if array_info.compression_mode
                        else None
                    ),
                    "filters": None,
                    "dimension_separator": "/",
                },
            },
            create=True,
            context=TS_CONTEXT,
            recheck_cached="open",
        ).result()
        return cls(path, _array)

    def _chunk_key_encoding(self) -> tuple[Literal["default", "v2"], Literal["/", "."]]:
        metadata = self._array.spec().to_json()["metadata"]
        separator = metadata.get("dimension_separator", ".")
        assert separator in ["/", "."]
        return "v2", separator


class NeuroglancerPrecomputedArray(TensorStoreArray):
    data_format = DataFormat.NeuroglancerPrecomputed
    _tensorstore_data_format = "neuroglancer_precomputed"

    @classmethod
    def open(cls, path: UPath) -> "NeuroglancerPrecomputedArray":
        return cls._open(path)

    @classmethod
    def _open_spec(cls, path: UPath) -> dict[str, Any]:
        # need to open the parent dir, because that is the multiscale path
        uri = _make_kvstore(path.parent)
        return {
            "driver": cls._tensorstore_data_format,
            "kvstore": uri,
            "scale_metadata": {"key": path.name},
        }

    def _read_info(self, array: tensorstore.TensorStore) -> ArrayInfo:
        chunk_shape, shard_shape, shape = self._get_array_dimensions(array)
        # The array is stored as (x, y, z, c), but read() returns (c, x, y, z).
        bounding_box = NormalizedBoundingBox(
            topleft=(0,) + shape.topleft_xyz.to_tuple(),
            size=(shape.size.c,) + shape.size_xyz.to_tuple(),
            axes=CXYZ_AXES,
        )

        return ArrayInfo(
            data_format=DataFormat.NeuroglancerPrecomputed,
            voxel_type=array.dtype.numpy_dtype,
            compression_mode=_codec_json(array)["encoding"] is not None,
            chunk_shape=chunk_shape,
            shard_shape=shard_shape,
            bounding_box=bounding_box,
        )

    @classmethod
    def create(cls, _path: UPath, _array_info: ArrayInfo) -> "Zarr2Array":
        raise RuntimeError("Neuroglancer precomputed arrays cannot be created.")

    def _chunk_key_encoding(self) -> tuple[Literal["default", "v2"], Literal["/", "."]]:
        return NotImplemented

    def write(self, _bbox: NormalizedBoundingBox, _data: np.ndarray) -> None:
        raise RuntimeError("Neuroglancer precomputed arrays cannot be written to.")

    def _requested_domain(self, bbox: NormalizedBoundingBox) -> tensorstore.IndexDomain:
        assert bbox.axes == CXYZ_AXES
        return tensorstore.IndexDomain(
            bbox.ndim,
            inclusive_min=bbox.topleft_xyz.to_tuple() + (bbox.topleft.c,),
            # note the channels are at the back
            shape=bbox.size_xyz.to_tuple() + (bbox.size.c,),
        )

    def read(self, bbox: NormalizedBoundingBox) -> np.ndarray:
        return np.moveaxis(super().read(bbox), 3, 0)


class N5Array(TensorStoreArray):
    data_format = DataFormat.N5
    _tensorstore_data_format = "n5"

    @classmethod
    def open(cls, path: UPath) -> "N5Array":
        return cls._open(path)

    def _read_info(self, array: tensorstore.TensorStore) -> ArrayInfo:
        chunk_shape, shard_shape, shape = self._get_array_dimensions(array)

        return ArrayInfo(
            data_format=DataFormat.N5,
            voxel_type=array.dtype.numpy_dtype,
            compression_mode=_codec_json(array)["compression"] is not None,
            chunk_shape=chunk_shape,
            shard_shape=shard_shape,
            bounding_box=shape,
        )

    @classmethod
    def create(cls, _path: UPath, _array_info: ArrayInfo) -> "Zarr2Array":
        raise RuntimeError("N5 arrays cannot be created.")

    def _chunk_key_encoding(self) -> tuple[Literal["default", "v2"], Literal["/", "."]]:
        return NotImplemented

    def write(self, _bbox: NormalizedBoundingBox, _data: np.ndarray) -> None:
        raise RuntimeError("N5 arrays cannot be written to.")
