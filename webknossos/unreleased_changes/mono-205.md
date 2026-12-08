### Fixed
- Fixed several bugs in `VecInt` and `Vec3Int`. [#205](https://github.com/scalableminds/mono/pull/205)
  - `VecInt.from_str` always raised. It now parses the `repr` of a vector or takes the axes as an argument.
  - `VecInt.moveaxis` always raised.
  - `prod()` and `NDBoundingBox.volume()` overflowed for large boxes.
  - Arithmetic with numpy integers, such as `Vec3Int(1, 2, 3) * np.int64(2)`, raised.
  - `Vec3Int("1,2,3")` returned `Vec3Int(1,1,1)`, and `Vec3Int.from_str` didn't accept negative values or spaces.
  - `BoundingBox.from_points` truncated float points toward zero, so negative points could lie outside the box. It now floors them.
