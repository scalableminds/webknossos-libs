### Fixed
- Writing to Zarr and Zarr3 layers no longer grows memory by ~33 KB per write with tensorstore 0.1.87. Writing many chunks one by one, e.g. when editing large volume annotations, could exhaust the RAM.
