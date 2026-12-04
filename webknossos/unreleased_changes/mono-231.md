### Added
- Added the example "Download Image Data in Blocks", which shows how to download data faster by reading blocks that are aligned to the dataset's chunks and shards. It also recommends the `PROXY_PATH` access mode for downloads. The download examples link to it.

### Changed
- `View.get_buffered_slice_reader()` now reads as many slices per request as a chunk is deep (instead of a shard) by default, which reduces memory use. It also applies to `layer.export().as_tiff_stack()`.
