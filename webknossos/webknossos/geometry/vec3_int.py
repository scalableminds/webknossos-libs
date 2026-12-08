import re
from collections.abc import Iterable
from typing import Any, TypeAlias, Union, cast

import numpy as np

from .constants import X_AXIS, XYZ_AXES, Y_AXIS, Z_AXIS
from .vec_int import VecInt

_VALUE_ERROR = "Vector components must be three integers or a Vec3IntLike object."


class Vec3Int(VecInt):
    # Adds no attributes of its own, but has to declare this for `VecInt.__slots__` to
    # have an effect: a subclass without `__slots__` gets a `__dict__` again.
    __slots__ = ()

    def __new__(
        cls,
        *args: Union["Vec3IntLike", Iterable[str], int],
        axes: Iterable[str] | None = XYZ_AXES,
        **kwargs: int,
    ) -> "Vec3Int":
        """A 3D vector class that inherits from tuple with additional vector operations.

        This class provides a convenient way to work with 3D integer vectors, supporting
        common vector operations and component access.

        Examples:
            Basic vector creation and operations:
            ```
            vector_1 = Vec3Int(1, 2, 3)
            vector_2 = Vec3Int.full(1)
            assert vector_2.x == vector_2.y == vector_2.y
            assert vector_1 + vector_2 == (2, 3, 4)
            ```
        """

        # Fast paths for the two common shapes, `Vec3Int(1, 2, 3)` and
        # `Vec3Int((1, 2, 3))` with the default axes. The general path below sorts the
        # arguments by axis name and then runs a second `isinstance` ladder in
        # `VecInt.__new__`, which together cost about seven times as much.
        # `type(...) is int` rather than `isinstance` deliberately leaves `bool` and the
        # numpy integer types on the general path, where `int()` converts them as before.
        if cls is Vec3Int and not kwargs and axes == XYZ_AXES:
            values: tuple[Any, ...] | None = None
            if len(args) == 3:
                values = args
            elif len(args) == 1 and type(args[0]) is tuple and len(args[0]) == 3:
                values = args[0]
            if values is not None:
                first, second, third = values
                if type(first) is int and type(second) is int and type(third) is int:
                    return Vec3Int.from_xyz(first, second, third)

        if args:
            if isinstance(args[0], Vec3Int):
                return args[0]

            if isinstance(args[0], str) and len(args) == 1:
                return Vec3Int.from_str(args[0], axes=axes)

            assert axes is not None, _VALUE_ERROR

            if isinstance(args[0], Iterable):
                self = super().__new__(cls, *args[0], axes=XYZ_AXES)
                assert self is not None and len(self) == 3, _VALUE_ERROR

                return cast(Vec3Int, self)

            assert len(args) == 3 and len(tuple(axes)) == 3, _VALUE_ERROR
            assert kwargs is None or len(kwargs) == 0, _VALUE_ERROR
            assert X_AXIS in axes and Y_AXIS in axes and Z_AXIS in axes, _VALUE_ERROR
            values, _ = zip(*sorted(zip(args, axes), key=lambda x: x[1]))
        else:
            assert X_AXIS in kwargs and Y_AXIS in kwargs and Z_AXIS in kwargs, (
                _VALUE_ERROR
            )
            assert len(kwargs) == 3, _VALUE_ERROR
            values = kwargs[X_AXIS], kwargs[Y_AXIS], kwargs[Z_AXIS]

        self = super().__new__(cls, *values, axes=XYZ_AXES)
        self.axes = XYZ_AXES

        assert self is not None and len(self) == 3, _VALUE_ERROR

        return cast(Vec3Int, self)

    def __getnewargs__(self) -> tuple[tuple[int, ...], tuple[str, ...]]:
        return (self.to_tuple(), self.axes)

    @property
    def x(self) -> int:
        return self[0]

    @property
    def y(self) -> int:
        return self[1]

    @property
    def z(self) -> int:
        return self[2]

    def with_x(self, new_x: int) -> "Vec3Int":
        return Vec3Int.from_xyz(new_x, self.y, self.z)

    def with_y(self, new_y: int) -> "Vec3Int":
        return Vec3Int.from_xyz(self.x, new_y, self.z)

    def with_z(self, new_z: int) -> "Vec3Int":
        return Vec3Int.from_xyz(self.x, self.y, new_z)

    def to_tuple(self) -> tuple[int, int, int]:
        return (self.x, self.y, self.z)

    def _is_power_of_two(self) -> bool:
        # see https://stackoverflow.com/questions/1053582/how-does-this-bitwise-operation-check-for-a-power-of-2
        return (
            self.x > 0
            and self.x & (self.x - 1) == 0
            and self.y > 0
            and self.y & (self.y - 1) == 0
            and self.z > 0
            and self.z & (self.z - 1) == 0
        )

    @staticmethod
    def from_xyz(x: int, y: int, z: int) -> "Vec3Int":
        """Use Vec3Int.from_xyz for fast construction."""

        # By calling object.__new__ directly, we circumvent
        # the tolerant (and potentially) slow Vec3Int.__new__ method.
        vec3int = object.__new__(Vec3Int)
        vec3int._data = (x, y, z)
        vec3int.axes = XYZ_AXES
        vec3int._c_pos = None
        vec3int._x_pos = 0
        vec3int._y_pos = 1
        vec3int._z_pos = 2
        return vec3int

    @staticmethod
    def from_vec3_float(vec: tuple[float, float, float]) -> "Vec3Int":
        return Vec3Int(int(vec[0]), int(vec[1]), int(vec[2]))

    @staticmethod
    def from_vec_or_int(vec_or_int: Union["Vec3IntLike", int]) -> "Vec3Int":
        if isinstance(vec_or_int, int):
            return Vec3Int.full(vec_or_int)

        return Vec3Int(vec_or_int)

    @staticmethod
    def from_str(string: str, axes: Iterable[str] | None = None) -> "Vec3Int":
        """Parses a `Vec3Int` from a string such as `"1,2,3"`, `"(1, 2, 3)"` or
        `"Vec3Int(1,2,3)"`. A single number such as `"2"` sets all three components."""
        if axes is not None and tuple(axes) != XYZ_AXES:
            raise ValueError(f"Vec3Int only supports the axes {XYZ_AXES}, got {axes}.")
        parts = re.split(r"[,\s]+", string.strip().removeprefix("Vec3Int").strip("()"))
        values = tuple(int(part) for part in parts if part)
        if len(values) == 1:
            return Vec3Int.full(values[0])
        if len(values) != 3:
            raise ValueError(
                f"Cannot parse {string!r} as Vec3Int: expected 1 or 3 values, got {len(values)}."
            )
        return Vec3Int(values)

    @classmethod
    def zeros(cls, _axes: tuple[str, ...] = XYZ_AXES) -> "Vec3Int":
        return cls(0, 0, 0)

    @classmethod
    def ones(cls, _axes: tuple[str, ...] = XYZ_AXES) -> "Vec3Int":
        return cls(1, 1, 1)

    @classmethod
    def full(cls, an_int: int, _axes: tuple[str, ...] = XYZ_AXES) -> "Vec3Int":
        return cls(an_int, an_int, an_int)

    def __repr__(self) -> str:
        return f"Vec3Int({self.x},{self.y},{self.z})"


Vec3IntLike: TypeAlias = Vec3Int | tuple[int, int, int] | np.ndarray | Iterable[int]


def as_vec3_int_or_none(vec3_int_like: "Vec3IntLike | None") -> Vec3Int | None:
    """Like the `Vec3Int` constructor, but passes `None` through.

    Useful as an attrs converter for optional fields.
    """
    if vec3_int_like is None:
        return None
    return Vec3Int(vec3_int_like)
