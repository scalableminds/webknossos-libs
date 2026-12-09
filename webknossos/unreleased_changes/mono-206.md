### Fixed
- Comparing bounding boxes with different axes using `==` now returns `False` instead of raising a `ValueError`.
- Bounding boxes that compare equal now also have the same hash, regardless of their `color`, `is_visible` or channel axis. `NormalizedBoundingBox` is hashable again.
- `BoundingBox.from_checkpoint_name` now keeps negative coordinates.
- `NormalizedBoundingBox.to_wkw_dict` no longer raises an `IndexError` for an `axisOrder` that doesn't start at 0 or has gaps, e.g. `{"x": 1, "y": 2, "z": 3}`.
