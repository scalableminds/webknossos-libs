# Changelog

All notable changes to the webknossos python library are documented in this file.

Please see the [Stability Policy](./stability_policy.md) for details about the version schema
and compatibility implications.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project uses `MAJOR.MINOR.PATCH` version numbers.
For upgrade instructions, please check the respective _Breaking Changes_ sections and the entries starting with **Breaking:**
in the _Changed_ sections.

Changes that are not released yet are in the `unreleased_changes` folder next to this file, one file per pull request.

## [5.4.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.4.0) - 2026-12-22
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v5.3.2...v5.4.0)

### Fixed
- After `webknossos.cli` was imported, S3 requests that failed with a client error, such as a missing bucket or key (HTTP 4xx), were retried 10 times, which took about 29 s. Now only throttling (429), request timeouts (408), server errors and connection errors are retried. [f18bc78](https://github.com/scalableminds/webknossos-libs/commit/f18bc78682884e07dc2a98bea0148b48fe613719) ([mono#223](https://github.com/scalableminds/mono/pull/223))
- `RemoteDataset.open(annotation_id_or_url=...)` now opens the dataset on the server of the annotation URL instead of the current context's server. If the URL contains a sharing token, it is used to access the dataset, so links to public annotations of private datasets work. [cd0bfab](https://github.com/scalableminds/webknossos-libs/commit/cd0bfab9789ad08ad45cac1ae5b70857802cbef9) ([mono#292](https://github.com/scalableminds/mono/pull/292))


## [5.3.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.3.2) - 2026-12-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v5.3.1...v5.3.2)

### Fixed
- Fixed several bugs in `VecInt` and `Vec3Int`. [#205](https://github.com/scalableminds/mono/pull/205)
  - `VecInt.from_str` always raised. It now parses the `repr` of a vector or takes the axes as an argument.
  - `VecInt.moveaxis` always raised.
  - `prod()` and `NDBoundingBox.volume()` overflowed for large boxes.
  - Arithmetic with numpy integers, such as `Vec3Int(1, 2, 3) * np.int64(2)`, raised.
  - `Vec3Int("1,2,3")` returned `Vec3Int(1,1,1)`, and `Vec3Int.from_str` didn't accept negative values or spaces.
  - `BoundingBox.from_points` truncated float points toward zero, so negative points could lie outside the box. It now floors them.
- Comparing bounding boxes with different axes using `==` now returns `False` instead of raising a `ValueError`. [14888b6](https://github.com/scalableminds/webknossos-libs/commit/14888b679078df60fecca74d1c86953e1e70101c) ([mono#206](https://github.com/scalableminds/mono/pull/206))
- Bounding boxes that compare equal now also have the same hash, regardless of their `color`, `is_visible` or channel axis. `NormalizedBoundingBox` is hashable again. [14888b6](https://github.com/scalableminds/webknossos-libs/commit/14888b679078df60fecca74d1c86953e1e70101c) ([mono#206](https://github.com/scalableminds/mono/pull/206))
- `BoundingBox.from_checkpoint_name` now keeps negative coordinates. [14888b6](https://github.com/scalableminds/webknossos-libs/commit/14888b679078df60fecca74d1c86953e1e70101c) ([mono#206](https://github.com/scalableminds/mono/pull/206))
- `NormalizedBoundingBox.to_wkw_dict` no longer raises an `IndexError` for an `axisOrder` that doesn't start at 0 or has gaps, e.g. `{"x": 1, "y": 2, "z": 3}`. [14888b6](https://github.com/scalableminds/webknossos-libs/commit/14888b679078df60fecca74d1c86953e1e70101c) ([mono#206](https://github.com/scalableminds/mono/pull/206))
- Writing to Zarr and Zarr3 layers no longer grows memory by ~33 KB per write with tensorstore 0.1.87. Writing many chunks one by one, e.g. when editing large volume annotations, could exhaust the RAM. [342aa15](https://github.com/scalableminds/webknossos-libs/commit/342aa1578f8668cfa8658b01ac5f394cb58ecff0) ([mono#242](https://github.com/scalableminds/mono/pull/242))
- `--job-resources` in `key=value` format no longer turns dashes in keys into underscores. SLURM options with a dash, such as `cpus-per-task=4`, were passed to `sbatch` as `--cpus_per_task=4`, which it rejected. In `slurm+batching`, the batch size can be given as `batch-size` or `batch_size`, in both formats. For `kubernetes`, dashes in keys are still turned into underscores. [39693d1](https://github.com/scalableminds/webknossos-libs/commit/39693d117e0153a90dc43a3274115d2bf265269d) ([mono#275](https://github.com/scalableminds/mono/pull/275))
- `Annotation.download_mesh` and `RemoteSegmentationLayer.download_mesh` no longer load the whole STL into memory before writing it to disk. Downloading a 300 MiB mesh now needs a few MiB of memory instead of about 680 MiB. [a89bfc1](https://github.com/scalableminds/webknossos-libs/commit/a89bfc11edfc8cefd5de92822bf1f9c8f8cfbe5b) ([mono#287](https://github.com/scalableminds/mono/pull/287))


## [5.3.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.3.1) - 2026-12-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v5.3.0...v5.3.1)


## [5.3.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.3.0) - 2026-12-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v5.2.0...v5.3.0)

### Added
- Added the example "Download Image Data in Blocks", which shows how to download data faster by reading blocks that are aligned to the dataset's chunks and shards. It also recommends the `PROXY_PATH` access mode for downloads. The download examples link to it. [1e240df](https://github.com/scalableminds/webknossos-libs/commit/1e240dfd20622772425029e8b0ac20b04763e36a) ([mono#231](https://github.com/scalableminds/mono/pull/231))

### Changed
- Writing to a Zarr or Zarr3 layer at the border of its bounding box no longer reads and rewrites the whole shard, if the write covers the part of the shard that lies inside the bounding box. For a 1024×512×512 uint32 write into a 1024³ shard, peak memory drops from +8.1 GiB to +1.05 GiB (+0.04 GiB with tensorstore 0.1.87 or newer, see below). Compressed WKW layers still rewrite the whole file. [6688c16](https://github.com/scalableminds/webknossos-libs/commit/6688c16eed2c1c55ba2ec38f9467e406e20a5a19) ([mono#203](https://github.com/scalableminds/mono/pull/203))
- With tensorstore 0.1.87 or newer, writing to Zarr and Zarr3 layers no longer copies the data that is passed in. Writing a full 1024³ uint32 shard now needs +0.13 GiB instead of +4.15 GiB of peak memory, and a 1024×512×512 write at the border +0.04 GiB. [6688c16](https://github.com/scalableminds/webknossos-libs/commit/6688c16eed2c1c55ba2ec38f9467e406e20a5a19) ([mono#203](https://github.com/scalableminds/mono/pull/203))
- tensorstore is no longer pinned to 0.1.76 on Windows, so Windows installations get the same memory savings. [6688c16](https://github.com/scalableminds/webknossos-libs/commit/6688c16eed2c1c55ba2ec38f9467e406e20a5a19) ([mono#203](https://github.com/scalableminds/mono/pull/203))
- `View.get_buffered_slice_reader()` now reads as many slices per request as a chunk is deep (instead of a shard) by default, which reduces memory use. It also applies to `layer.export().as_tiff_stack()`. [1e240df](https://github.com/scalableminds/webknossos-libs/commit/1e240dfd20622772425029e8b0ac20b04763e36a) ([mono#231](https://github.com/scalableminds/mono/pull/231))

### Fixed
- `call_with_retries` now retries S3 `InternalError`s (HTTP 500), which object storages return during outages, whatever their message (e.g. "We encountered an internal error. Please try again."). It also checks the cause of an exception for retryable errors. [bfb6ebf](https://github.com/scalableminds/webknossos-libs/commit/bfb6ebf3d75305ce800e25b7475e10dea624ec32) ([mono#186](https://github.com/scalableminds/mono/pull/186))


## [5.2.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.2.0) - 2026-12-01
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v5.1.0...v5.2.0)

### Changed
- The `czi` extra allows pylibCZIrw 7, so CZI files can now be converted on Python 3.14 as well. [#184](https://github.com/scalableminds/mono/pull/184)
- MRC files can now be converted without installing the `webknossos[mrcfile]` extra, which no longer installs anything and is kept only so that existing installs naming it still work. [#157](https://github.com/scalableminds/mono/pull/157)

### Fixed
- `Dataset.from_images` and `add_layer_from_images` can now read `.ozx` archives, MRC files, DM3/DM4 files and common 2D images (png, jpg, …, including directories, glob patterns and zip archives of them) from remote paths such as S3. `webknossos convert-raw` can now read its source from remote paths, too. Before, remote `.ozx` archives were wrongly reported as corrupted. TIFF files on remote paths now keep the path's storage options, e.g. credentials. [#157](https://github.com/scalableminds/mono/pull/157)
- Fixed that `Layer.delete_mag` deleted the data of another layer, if the mag was added with `add_mag_as_ref` from a layer of the same dataset. Now, only the reference is removed. Renaming such a layer no longer breaks the reference. [#81](https://github.com/scalableminds/mono/pull/81)
- Fixed that `MagView.rechunk` could silently lose data when the shard shape is changed, the layer's bounding box does not start at a shard border and the executor runs jobs in parallel. [#82](https://github.com/scalableminds/mono/pull/82)



## [5.1.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.1.0) - 2026-11-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v5.0.0...v5.1.0)

### Changed
- Allow newer versions of `httpx` (0.28+), `networkx` (3.3+), `click` (8.2+), `aiohttp` (3.15+) and `natsort` (8.5+). `typer` no longer has an upper bound, and its minimum version is now 0.16, the first one that works with click 8.2. This makes it easier to install webknossos alongside other packages. [#112](https://github.com/scalableminds/mono/pull/112)
- Type checking (`./typecheck.sh`) uses pyrefly instead of mypy. Non-overlapping container checks (`x in [y]`), which mypy reported with `strict_equality`, are no longer checked. [#116](https://github.com/scalableminds/mono/pull/116)
- Dropped support for Python 3.10, which has reached its end of life. Python 3.11 or newer is now required. [#113](https://github.com/scalableminds/mono/pull/113)

### Fixed
- `Dataset.from_images` and `add_layer_from_images` no longer use shards much larger than the image for Zarr3 layers by default: the default shard shape is reduced in x and y to cover the image. Before, every write of a small compressed image read and wrote a full 4096×4096×32 shard. For example, converting four small multi-page TIFFs (128×128×64) needed 7.4 GB of memory and 11 s, now it needs 0.2 GB and 2 s. [#138](https://github.com/scalableminds/mono/pull/138)
- `wk.login(url=...)` no longer queries the API version of the previously configured server and no longer pins that version for the new server. An explicitly set `api_version` still carries over. [#87](https://github.com/scalableminds/mono/pull/87)
- `RemoteDataset.download()` now downloads from the dataset's own server with the dataset's token (e.g. when the dataset was opened from a URL of another server) instead of the current context, and uses the sharing token the dataset was opened with. `RemoteDataset.folder` looks up the folder on the dataset's own server. [#87](https://github.com/scalableminds/mono/pull/87)
- Building an upload request without a token no longer raises an `AttributeError`, so that the server's authentication error is shown. [#87](https://github.com/scalableminds/mono/pull/87)
- `Project.get_tasks(fetch_all=True)` no longer loops forever if tasks are deleted while they are fetched. [#87](https://github.com/scalableminds/mono/pull/87)
- Setting `RemoteDataset.metadata` or `RemoteFolder.metadata` to `None` now clears the metadata instead of raising an `UnboundLocalError`. [#87](https://github.com/scalableminds/mono/pull/87)
- `upload_dataset` with `layers_to_link` now respects `folder_id` and `datastore_url`. [#87](https://github.com/scalableminds/mono/pull/87)
- API errors with a non-UTF-8 response body now show the HTTP error instead of a `UnicodeDecodeError`. [#87](https://github.com/scalableminds/mono/pull/87)
- `add_layer_for_existing_files` now raises a clear error for arrays without a channel axis, which are not supported. Before, it stored a layer with zero channels, after which the dataset could not be opened anymore. [#90](https://github.com/scalableminds/mono/pull/90)
- Growing a layer's bounding box now also grows coarser mags far enough. Before, writing to the new border of e.g. mag 2 failed and reading it returned zeros. [#90](https://github.com/scalableminds/mono/pull/90)
- `download_dataset` now downloads all mags of each layer when `mags` is not given. Before, every layer was downloaded with the mags of the first layer. [#90](https://github.com/scalableminds/mono/pull/90)
- `add_attachment_as_copy` now rejects an attachment whose name or target path is already taken by an existing attachment before copying it. Before, it overwrote the files of the existing attachment. [#90](https://github.com/scalableminds/mono/pull/90)
- Branchpoint times and the `interpolation` flag of nodes are now kept when saving and loading NML files. Before, branchpoints got the node's creation time and `interpolation` was always loaded as `True`. [#90](https://github.com/scalableminds/mono/pull/90)
- Trees created without `metadata` no longer share one metadata dictionary. Before, metadata set on one tree showed up on all of them, also in other skeletons. [#90](https://github.com/scalableminds/mono/pull/90)
- `convert-raw --rescale-min-max` now clips values outside the given range for integer target dtypes and writes NaN as 0. Before, they wrapped around. [#90](https://github.com/scalableminds/mono/pull/90)
- `Dataset.from_images` and `add_layer_from_images` no longer fail for float volumes (e.g. MRC, Zarr, N5) containing NaN or infinite values. [#90](https://github.com/scalableminds/mono/pull/90)
- Raised the minimum `cattrs` version from 22.0.0 to 23.1.0. With cattrs 22.x, `import webknossos` failed with `TypeError: override() got an unexpected keyword argument 'unstruct_hook'`. [#115](https://github.com/scalableminds/mono/pull/115)



## [5.0.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v5.0.0) - 2026-11-23
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.4.0...v5.0.0)

### Breaking Changes
- The WEBKNOSSOS token is no longer attached to `http(s)` paths of mags and attachments that are read from a `datasource-properties.json`. Before, opening a dataset from an untrusted source could send the token of the current context to an arbitrary host. Only paths that the WEBKNOSSOS server itself hands out (e.g. via `RemoteDataset`) receive the token now, and it is dropped when they redirect to another host. Local datasets that reference non-public remote layers by `https` URL (e.g. via `add_layer_as_ref`) can no longer read them after being reopened; open the `RemoteDataset` instead. [#83](https://github.com/scalableminds/mono/pull/83)

### Changed
- Allow newer versions of `psutil` (7.x), `rich` (14.x, 15.x) and `typer` (up to 0.x). This allows installing webknossos alongside napari 0.10. With recent typer versions, running `webknossos` without arguments exits with code 2 (instead of 0). [#59](https://github.com/scalableminds/mono/pull/59)
- `Skeleton.get_node_by_id` and `Skeleton.get_tree_by_id` (also on groups) now use a lazily built index instead of scanning all trees. This also makes loading NML files with many trees and comments or branchpoints much faster (e.g. 8000 trees: 17.6 s → 0.23 s). [#88](https://github.com/scalableminds/mono/pull/88)

### Fixed
- Fixed a path traversal when exporting Zarr3 volume layers of annotations: entries of a crafted annotation zip file could be written outside of the target dataset. Such annotations are now rejected with a `ValueError`. [#80](https://github.com/scalableminds/mono/pull/80)
- The WEBKNOSSOS token no longer appears in the repr of the webknossos context (which could end up in error messages), and `StorageCredentials` no longer shows the credential secret in its repr. [#89](https://github.com/scalableminds/mono/pull/89)
- `Dataset.add_symlink_layer` and `Dataset.add_fs_copy_layer` validate `new_layer_name` before touching the filesystem, so names like `../x` can no longer write outside the dataset. [#89](https://github.com/scalableminds/mono/pull/89)
- Opening a dataset whose `datasource-properties.json` contains an empty layer name or one with `/` or a leading `.` now raises a `ValueError`, also when Python runs with `-O`. On Windows, layer names that would resolve outside of the dataset via `..\` or a drive prefix are rejected as well. [#89](https://github.com/scalableminds/mono/pull/89)
- Layer and attachment names with a trailing newline are no longer accepted. [#89](https://github.com/scalableminds/mono/pull/89)
- `AgglomerateAttachment.create` and `AgglomerateAttachment.create_and_add_to` validate the name and the segment IDs before writing anything, so an invalid name can no longer write outside the `agglomerates` folder and a failed call no longer leaves an empty directory behind. [#89](https://github.com/scalableminds/mono/pull/89)
- Converting images no longer disables Pillow's decompression-bomb protection for the rest of the process; the limit is restored once the conversion is done reading. [#89](https://github.com/scalableminds/mono/pull/89)
- Fixed that `Layer.upsample` left voxels empty when a mag is upsampled by a factor larger than 2 in one step. [#79](https://github.com/scalableminds/mono/pull/79)
- `AgglomerateAttachment.create` now rejects segment ids with huge gaps immediately instead of running out of memory. The error message for non-dense segment ids now reports the number of missing ids and only the first 10 of them. [#88](https://github.com/scalableminds/mono/pull/88)



## [4.4.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.4.0) - 2026-11-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.3.3...v4.4.0)

### Added
- `Dataset.from_images` and `add_layer_from_images` now also read OME-Zarr groups and `.ozx` archives following OME-NGFF 0.6. Affine dataset transformations (e.g. rotations and translations) are carried over as the layer's `coordinate_transformations`. [#1574](https://github.com/scalableminds/webknossos-libs/pull/1574)
- `View.read` and `View.read_cxyz` now accept regions with negative coordinates. Like other regions outside the dataset, these are zero-padded. [#1589](https://github.com/scalableminds/webknossos-libs/pull/1589)
- Volume layers of annotations now support segment groups via `VolumeLayer.add_segment_group`, `SegmentGroup` (analogous to skeleton tree groups) and `SegmentInformation.group`. They are read from and written to NML files. [#1592](https://github.com/scalableminds/webknossos-libs/pull/1592)

### Changed
- Updated Pillow to 13.0.0 for Python 3.11+ (Pillow 13 requires Python >=3.11; Python 3.10 stays on Pillow 12.x). Pillow is only a transitive dependency (via `imageio`), so this is enforced through a uv constraint.
- `Dataset.from_images` and `add_layer_from_images` now apply the `translation` of OME-Zarr groups and `.ozx` archives following OME-NGFF 0.4 and 0.5 as the layer's `coordinate_transformations`, like WEBKNOSSOS does when exploring them. Before, it was ignored. [#1575](https://github.com/scalableminds/webknossos-libs/pull/1575)
- Import time was cut roughly in half by using lazy imports for several dependencies. [#1583](https://github.com/scalableminds/webknossos-libs/pull/1583)
- **Breaking:** Tasks can now have no experience requirement, so that any member of the project's team can get them. `Task.experience` is now typed `TaskExperience | None` and is `None` for such tasks, and `Task.create` and `Task.create_from_annotations` accept `None` for `needed_experience_domain` and `needed_experience_value`. Tasks without an experience requirement could not be read before. This needs a WEBKNOSSOS version that includes [scalableminds/webknossos#10390](https://github.com/scalableminds/webknossos/pull/10390) to create such tasks. [#1593](https://github.com/scalableminds/webknossos-libs/pull/1593)

### Fixed
- Segment groups in NML files are no longer parsed as skeleton tree groups. [#1592](https://github.com/scalableminds/webknossos-libs/pull/1592)



## [4.3.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.3.3) - 2026-10-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.3.2...v4.3.3)

### Changed
- Allow `python-dotenv` 1.2.2 and newer 1.x versions instead of only 1.0.x. 1.2.2 fixes CVE-2026-28684. [#1587](https://github.com/scalableminds/webknossos-libs/pull/1587)

### Fixed
- Fixed that opening S3 arrays with explicit credentials from several threads at once could fail with `Failed to create credentials provider ... AWS_ERROR_STRING_MATCH_NOT_FOUND`. Each set of credentials now gets its own temporary credentials file, which is written once and never changed. [#1586](https://github.com/scalableminds/webknossos-libs/pull/1586)



## [4.3.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.3.2) - 2026-10-21
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.3.1...v4.3.2)

### Added
- Added `Annotation.id_from_url`, `RemoteAnnotation.generate_url` and `RemoteDataset.generate_url`, which parse annotation URLs and build links to annotations and datasets, optionally at a position. [#1560](https://github.com/scalableminds/webknossos-libs/pull/1560)
- Added `Group.add_skeleton` (also available on `Skeleton`), which copies all groups, trees, nodes and edges of another skeleton into a group with fresh ids, e.g. to merge several NML files into one annotation. [#1560](https://github.com/scalableminds/webknossos-libs/pull/1560)

### Fixed
- Fixed that copying trees with `Group.add_tree(tree)` between skeletons could produce duplicate tree or node ids, and that ids set explicitly (e.g. when loading NML files) could be handed out again to later trees, groups or nodes. Copied trees now get fresh node ids where they collide, keeping their edges. [#1560](https://github.com/scalableminds/webknossos-libs/pull/1560)
- Fixed that annotation URLs with a malformed or empty annotation id were partially matched. `RemoteAnnotation.url` now uses the context the annotation was opened with. Fixed the example in the `RemoteDataset.url` docstring. [#1560](https://github.com/scalableminds/webknossos-libs/pull/1560)



## [4.3.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.3.1) - 2026-10-19
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.3.0...v4.3.1)

### Fixed
- Fixed opening Zarr-streamed mags with additional axes (e.g. a `t` axis), e.g. for exporting annotations of such datasets. The axes are now taken from the `axisOrder` of the streamed layer properties. [#1582](https://github.com/scalableminds/webknossos-libs/pull/1582)


## [4.3.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.3.0) - 2026-10-19
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.2.5...v4.3.0)

### Fixed
- Fixed `rich.errors.LiveError: Only one live display may be active at once` when progress-reporting operations (e.g. downsampling) run concurrently in multiple threads. Progress bars are now only rendered from the main thread.
- Fixed `Too many open files` errors when uploading datasets with many files. Files are now only opened while their chunks are being uploaded. [#1579](https://github.com/scalableminds/webknossos-libs/pull/1579)



## [4.2.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.2.5) - 2026-10-14
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.2.4...v4.2.5)

### Fixed
- Fixed `Layer.export` failing with an `AssertionError` for layers in the Neuroglancer precomputed format, and reads of such layers with a non-zero `channelIndex` returning the first channel. [#1572](https://github.com/scalableminds/webknossos-libs/pull/1572)



## [4.2.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.2.4) - 2026-10-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.2.3...v4.2.4)

### Fixed
- The explicit `axisOrder` of a mag is now also used when reading via `RemoteAccessMode.PROXY_PATH`, which serves the original arrays. Before, reading Zarr arrays with generic dimension names (e.g. from BigStitcher-Spark) via the proxy path still failed with `Zarr3 arrays without x and y dimensions are not supported`. [#1570](https://github.com/scalableminds/webknossos-libs/pull/1570)



## [4.2.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.2.3) - 2026-10-12
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.2.2...v4.2.3)

### Added
- AnnotationInfo objects now expose a new field `created` (creation time of the annotation as unix timestamp). It will be None for old server versions that do not report it yet. [#1561](https://github.com/scalableminds/webknossos-libs/pull/1561)

### Fixed
- `View.write` and `MagView.write` now raise a `ValueError` when the shape of the passed data does not match the size of the target bounding box. Previously, data larger than the bounding box was silently cropped. [#1564](https://github.com/scalableminds/webknossos-libs/pull/1564)
- An explicitly set `axisOrder` of a mag in the `datasource-properties.json` now takes precedence over the dimension names in the metadata of Zarr arrays, like in WEBKNOSSOS. This allows reading arrays with generic dimension names (e.g. `dim_0`, ... as written by BigStitcher-Spark). [#1569](https://github.com/scalableminds/webknossos-libs/pull/1569)
- `webknossos export-as-tiff` now supports layers whose arrays aren't stored as (c, x, y, z), e.g. (c, t, x, y, z) with a size-1 `t` axis. [#1569](https://github.com/scalableminds/webknossos-libs/pull/1569)
- Layers with a `channelIndex` now read and export that channel instead of the first one, also when reading with a 3D `BoundingBox` or via `Layer.export`. [#1569](https://github.com/scalableminds/webknossos-libs/pull/1569)



## [4.2.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.2.2) - 2026-10-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.2.1...v4.2.2)

### Fixed
- `Layer.downsample` no longer mixes the area outside of the layer's bounding box into the coarser mags. Previously, those voxels were treated as zeros, which darkened the border voxels. [#1563](https://github.com/scalableminds/webknossos-libs/pull/1563)



## [4.2.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.2.1) - 2026-10-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.2.0...v4.2.1)

### Fixed
- `Layer.add_mag_as_ref`, and so `Dataset.add_layer_as_ref` and `Dataset.shallow_copy_dataset`, validate the data format and dtype of any foreign mag against its properties instead of opening its array. Referencing a layer that itself references data this machine can't read, e.g. on S3 without credentials, no longer fails. [#1562](https://github.com/scalableminds/webknossos-libs/pull/1562)



## [4.2.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.2.0) - 2026-10-05
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.1.1...v4.2.0)

### Added
- `Layer.export.as_ozx`, `as_tiff_stack` and `as_ome_tiff` take an `access_mode` to choose how a remote layer's data is read, instead of always using the dataset's access mode. `as_ozx` and `as_ome_tiff` take a `downsample` flag (default `True`); with `downsample=False`, only the requested mag is written, without coarser levels. [#1558](https://github.com/scalableminds/webknossos-libs/pull/1558)

### Changed
- **Breaking:** The default `transfer_mode` of `RemoteDataset.add_layer_as_copy`, `RemoteDataset.downsample`, `RemoteLayer.add_mag_as_copy`, `RemoteLayer.downsample`, `RemoteLayer.upsample` and `RemoteAttachments.add_attachment_as_copy` is now `TransferMode.HTTP` instead of `TransferMode.COPY`, consistent with `Dataset.upload`. Pass `transfer_mode=TransferMode.COPY` explicitly to keep the previous behavior. [#1554](https://github.com/scalableminds/webknossos-libs/pull/1554)
- `Layer.export.as_ozx` now reads only the requested mag and computes a fresh pyramid of coarser mags by downsampling the exported data (anisotropic sampling), instead of copying the layer's existing mags. All mags in the archive now cover the same region, also for bounding boxes that aren't aligned with the coarser mags. [#1558](https://github.com/scalableminds/webknossos-libs/pull/1558)
- `webknossos downsample` and `webknossos upsample` no longer require `--transfer-mode` for remote datasets; it now defaults to `http`. [#1554](https://github.com/scalableminds/webknossos-libs/pull/1554)
- `Layer.export.as_tiff_stack` now names each slice by its absolute coordinates (z in Mag(1) coordinates, plus any additional axes) instead of numbering the slices from 0, zero-padded to the width of the layer's largest coordinate along each axis. A cutout starting at z=40 in mag 2 is written as `40.tiff`, `42.tiff`, …, and one starting at t=3 as `t3_z….tiff`. [#1557](https://github.com/scalableminds/webknossos-libs/pull/1557)

### Deprecated
- `RemoteMagView.paths` is deprecated in favor of `RemoteMagView.paths_by_access_mode`, since it is a mapping from access mode to path rather than a sequence of paths. [#1550](https://github.com/scalableminds/webknossos-libs/pull/1550)

### Fixed
- `Layer.add_mag_as_ref` and `Dataset.add_layer_as_ref` no longer open the array of a `RemoteMagView` to validate its data format and dtype, but use the remote layer's properties instead. Referencing a remote mag via its direct path therefore works without credentials for the underlying storage. [#1553](https://github.com/scalableminds/webknossos-libs/pull/1553)
- Volume layers without any voxel data (e.g. a fresh `add_volume_layer` with a fallback layer, used only to register segments) are now saved without a data zip, so uploading them to WEBKNOSSOS no longer fails with "Initializing without any mags". [#1555](https://github.com/scalableminds/webknossos-libs/pull/1555)
- `Annotation.add_volume_layer` now accepts a `RemoteLayer` as `fallback_layer` instead of only accepting its string representation. [#1559](https://github.com/scalableminds/webknossos-libs/pull/1559)



## [4.1.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.1.1) - 2026-09-22
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.1.0...v4.1.1)

### Added
- `UnsupportedImageFormatError` now carries `found_file_extensions`, the extensions actually present in the input (most common first), so that a failure on a directory can be reported as "found `.dcm` files, which aren't supported" instead of only listing the supported formats. The error message names them as well. [#1538](https://github.com/scalableminds/webknossos-libs/pull/1538)

### Changed
- `Dataset.add_layer_from_images` now raises `UnsupportedImageFormatError` when given a directory that contains no convertible file, instead of a generic `ValueError` listing the errors of every attempted reader. [#1538](https://github.com/scalableminds/webknossos-libs/pull/1538)

### Fixed
- `named_partial` (used by all chunked layer operations) can be pickled on Python 3.14 again. [#1548](https://github.com/scalableminds/webknossos-libs/pull/1548)
- `Layer.export.as_ozx`, `as_tiff_stack` and `as_ome_tiff` no longer fail for layers whose bounding box lacks an axis of the underlying array. Remote layers can report a bounding box without the channel axis while the streamed array has one, which raised `Operation with two bboxes is only possible if they have the same axes`. The export region is now resolved in the axes of the mag's array. [#1541](https://github.com/scalableminds/webknossos-libs/pull/1541)
- Opening a corrupt `.ims` file no longer emits an `AttributeError` from the reader's finalizer as an unraisable exception. [#1532](https://github.com/scalableminds/webknossos-libs/pull/1532)
- `Layer.downsample` no longer reads far more than the intended 1024³ source voxels per tile when a downsampling step has mag factors larger than 2 in some axis (e.g. from `8-8-1` straight to `16-16-16` for isotropic voxel sizes, which used to allocate 16 GiB for a uint16 layer). The automatically chosen buffer shape now accounts for the mag factors. [#1546](https://github.com/scalableminds/webknossos-libs/pull/1546)
- Converting a tiff whose axes are unknown to tifffile (e.g. a plain 4D array, reported as `QQYX`) no longer fails with `axis 'q' already exists`. The innermost unknown axis is taken as z, the others become additional axes. [#1544](https://github.com/scalableminds/webknossos-libs/pull/1544)



## [4.1.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.1.0) - 2026-09-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v4.0.0...v4.1.0)

### Added
- Adapted to WEBKNOSSOS server API version 16. [#1535](https://github.com/scalableminds/webknossos-libs/pull/1535)

### Fixed
- Fixed that the `webknossos --version` command failed if the tifffile extra dependency was not installed. [#1534](https://github.com/scalableminds/webknossos-libs/pull/1534)
- Added the missing `packaging` runtime dependency, which made `import webknossos` fail with `ModuleNotFoundError: No module named 'packaging'` in a clean install. [#1536](https://github.com/scalableminds/webknossos-libs/pull/1536)


## [4.0.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v4.0.0) - 2026-09-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.7.0...v4.0.0)

### Highlights
- Image conversion rebuilt: TIFF, CZI, DM3/DM4, IMS, MRC, common 2D images are read through dedicated readers that are faster, require less memory, and handle channels, timepoints and extra axes consistently. Zarr, OME-Zarr (incl. `.ozx`), N5, and Neuroglancer precomputed can now be converted as well.
- `Layer.export` now writes OME-Zarr, TIFF stacks, and OME-TIFF.
- Remote datasets gain per-mag and per-attachment access modes, which required changing how `RemoteDataset` is constructed.
- Conversion failures now raise catchable `ImageConversionError` subclasses instead of generic errors.
- `numba` and `tifffile` are no longer installed by default, making the base package roughly 130 MB smaller.
- Bio-Formats support and a number of rarely used formats are gone from the image conversion.

### Breaking Changes
- Removed Bio-Formats support, including the `use_bioformats` argument of `Dataset.from_images`/`add_layer_from_images`/`RemoteDataset.from_images`, the `webknossos[bioformats]` extra (and its `JPype1`/JVM dependency), and the DICOM upload example. Formats that were only readable through Bio-Formats — among them `.dcm`/`.dicom`, `.nd2`, `.lif`, `.lsm`, `.zvi`, `.nii`, `.nrrd` and `.stk` — can no longer be converted. Formats with a dedicated reader (TIFF, CZI, DM3/DM4, `.ims`, MRC, and the common 2D image formats) are unaffected. [#1477](https://github.com/scalableminds/webknossos-libs/pull/1477)
- Support for a number of conversion formats has been removed: `.jp2`/`.j2k`, `.webp`, `.ppm`/`.pgm`/`.pbm`, `.tga`, `.sgi`, `.exr`, `.hdr`, `.psd`, `.dds`, `.pcx`, `.ras`, `.xbm`/`.xpm`, `.lsm`, `.stk`, `.cine`, `.seq` and `.spe`. TIFF, CZI, DM3/DM4, `.png`/`.jpg`/`.jpeg`/`.gif`/`.bmp`/`.ico`, `.ims` and MRC are unaffected. [#1498](https://github.com/scalableminds/webknossos-libs/pull/1498)
- `tifffile` is no longer installed as part of the base package. `scm-pims` required it unconditionally, so it happened to be present; TIFF conversion now needs the extra it has always been declared under, e.g. `pip install "webknossos[tifffile]"` or `webknossos[all]`. [#1498](https://github.com/scalableminds/webknossos-libs/pull/1498)
- Removed the `timepoint` argument of `Dataset.add_layer_from_images`. Timeseries are now converted into a single layer with a `t` axis covering all timepoints, so selecting one only discarded data. Remove the argument from calls, and slice the `t` axis afterwards if you need a single timepoint. [#1477](https://github.com/scalableminds/webknossos-libs/pull/1477)
- The arguments of `RemoteDataset.__init__` changed. Use `RemoteDataset.open` instead, as documented. [#1492](https://github.com/scalableminds/webknossos-libs/pull/1492)
- `Dataset.add_layer_from_images` no longer accepts a `pims.FramesSequence` instance, only paths, glob strings and sequences of paths. [#1498](https://github.com/scalableminds/webknossos-libs/pull/1498)
- `.czi` files with a rotation, illumination, phase, view or block dimension longer than 1 are no longer converted, and now raise `UnsupportedImageDataError`. Multi-scene `.czi` files are unaffected. [#1498](https://github.com/scalableminds/webknossos-libs/pull/1498)

### Added
- The access mode can now be set on the level of mags and attachments, e.g. `RemoteLayer.get_mag(mag, access_mode=RemoteAccessMode.PROXY_PATH)`, `RemoteMagView.with_access_mode()`, `RemoteAttachments.with_access_mode()`. This allows remote datasets to be edited (e.g. adding/removing layers/mags) no matter the access mode. The default access mode is inherited from the `RemoteDataset`. [#1492](https://github.com/scalableminds/webknossos-libs/pull/1492)
- Added `View.data_format`. [#1492](https://github.com/scalableminds/webknossos-libs/pull/1492)
- Added support for converting plain Zarr arrays (v2 and v3), OME-Zarr multiscale groups (NGFF 0.4 and 0.5), zipped OME-Zarr archives (`.ozx`, [NGFF RFC-9](https://ngff.openmicroscopy.org/rfc/9/)), plain N5 datasets and N5 multiscale pyramids, and Neuroglancer precomputed volumes via `Dataset.from_images`/`add_layer_from_images`. [#1495](https://github.com/scalableminds/webknossos-libs/pull/1495)
- Added `Layer.export`, providing `as_ozx` (a zipped OME-Zarr archive compliant with [NGFF RFC-9](https://ngff.openmicroscopy.org/rfc/9/)), `as_tiff_stack` (a directory of per-slice TIFF files, one per z-section and per combination of any additional axes) and `as_ome_tiff` (a single pyramidal OME-TIFF file) to export a layer's data, optionally restricted to a bounding box and/or magnification. All three support layers with additional axes (e.g. time); `as_ome_tiff` additionally requires the layer's axes to be a subset of c, t, z, y, x. [#1502](https://github.com/scalableminds/webknossos-libs/pull/1502)
- Added support for converting Imaris (`.ims`) files via `Dataset.from_images`/`add_layer_from_images`, including multi-channel and multi-timepoint files. Converting a file that is both multi-channel and multi-timepoint yields one layer per channel, each keeping all of its timepoints. [#1477](https://github.com/scalableminds/webknossos-libs/pull/1477)
- Added catchable exceptions for the ways image conversion can fail because of its input, so that callers of `Dataset.from_images`/`Dataset.add_layer_from_images` no longer have to match on error messages. All of them subclass the new `webknossos.ImageConversionError`, which subclasses `ValueError` (what these call sites raised before), and carry the offending `path`. [#1496](https://github.com/scalableminds/webknossos-libs/pull/1496)
    - `UnsupportedImageFormatError`: no reader handles this format. Also carries the `file_extension`, the `supported_file_extensions`, and `missing_extras` — the extras to install when the format is only unsupported because an optional dependency is missing, e.g. `.ims` without `webknossos[ims]`.
    - `CorruptImageError`: the format is supported but the file could not be read, which usually means it is damaged or was uploaded incompletely. Previously a reader-specific error, or an aggregate of all readers' errors. Missing files and permission errors keep raising `FileNotFoundError`/`PermissionError`.
    - `UnsupportedImageDataError`: the images were read, but their data cannot be stored as requested, e.g. a float image converted into a segmentation layer, or extra axes with `data_format="wkw"`. Previously a `ValueError` or `RuntimeError`.
- `Dataset.add_layer_from_images`/`from_images` now set a default layer color when splitting a multi-channel image into one layer per channel. [#1496](https://github.com/scalableminds/webknossos-libs/pull/1496)
- Converting an OME-Zarr file (0.4, 0.5 or `.ozx`) that carries `omero` channel metadata now uses it to set each converted layer's default view configuration (color, intensity range, min/max, and whether it starts disabled) and, when channels are split into one layer each, to name the layers from the channel's label instead of `channel{N}`. [#1512](https://github.com/scalableminds/webknossos-libs/pull/1512)
- Added support for WEBKNOSSOS API version 15, which allows segment ids to use the full uint64 range. Such ids may now be serialized as `{"customJsonEncoding": "bigint", "value": "<decimal string>"}` instead of a plain JSON number, both in API responses and in `datasource-properties.json`. [#1516](https://github.com/scalableminds/webknossos-libs/pull/1516)
- Added `neuroglancerPrecomputed` as a valid `AttachmentDataFormat` for `MeshAttachment`s. [#1518](https://github.com/scalableminds/webknossos-libs/pull/1518)
- `Dataset.from_images`/`add_layer_from_images` now store the value range observed while reading the images as the color layer's default view configuration `min`/`max`. Values provided by the source format itself (e.g. an OME-Zarr `omero` window) take precedence. [#1525](https://github.com/scalableminds/webknossos-libs/pull/1525)
- Added `RemoteDataset.with_access_mode()`, a cheaper alternative to `reopen()` that reuses the already-fetched properties instead of making a new request. [#1492](https://github.com/scalableminds/webknossos-libs/pull/1492)
- Added a `gcs` extra (`pip install "webknossos[gcs]"`, also part of `webknossos[all]`) providing `gcsfs`, which is needed to detect the format of a dataset stored on Google Cloud Storage. [#1524](https://github.com/scalableminds/webknossos-libs/pull/1524)
- Added support for passing a dataset id as the first argument of `RemoteDataset.open` (and `Dataset.download`, `RemoteDataset.trigger_reload_in_datastore`), in addition to a dataset name or url. If no dataset with that id exists, the argument is resolved as a dataset name as before. [#1527](https://github.com/scalableminds/webknossos-libs/pull/1527)
- Added a `mag` keyword to `Layer.add_mag_as_copy` and `RemoteLayer.add_mag_as_copy` to register the copied data under a different resolution level than it has in the source dataset, matching the existing `mag` keyword of `add_mag_as_ref`. [#1526](https://github.com/scalableminds/webknossos-libs/pull/1526)

### Changed
- Sped up the test suite. [#1530](https://github.com/scalableminds/webknossos-libs/pull/1530)
- `RemoteDataset.zarr_streaming_path` is deprecated. Use the path of an individual mag instead, e.g. `layer.get_mag(mag, access_mode=RemoteAccessMode.ZARR_STREAMING).path`. [#1492](https://github.com/scalableminds/webknossos-libs/pull/1492)
- `.czi` conversion is faster and uses less memory: only the data needed for each chunk is read, rather than whole image planes. Multi-timepoint `.czi` files now convert into a single layer with a `t` axis. [#1498](https://github.com/scalableminds/webknossos-libs/pull/1498)
- Converting a file whose format needs an optional dependency now names the extra to install (e.g. `webknossos[czi]`, `webknossos[tifffile]`) instead of reporting the format as unsupported. [#1498](https://github.com/scalableminds/webknossos-libs/pull/1498)
- `Dataset.add_layer_from_images` accepts any sequence of paths, not only a `list`. [#1498](https://github.com/scalableminds/webknossos-libs/pull/1498)
- Image files matched by a glob pattern or found in a directory are now ordered with `natsort`, consistently with how `Dataset.from_images` already sorted them. [#1498](https://github.com/scalableminds/webknossos-libs/pull/1498)
- `.ims` and MRC file conversion now reads shard-sized blocks directly instead of slice-by-slice, improving conversion performance for large files. These formats are always read through a dedicated reader. [#1477](https://github.com/scalableminds/webknossos-libs/pull/1477)
- Several channels are now only written into a single layer when they are actually RGB: three uint8 channels of an image format that stores RGB (`.png`, `.jpg`, `.bmp`, …), or, for `Dataset.add_layer_from_images` without `allow_multiple_layers=True`, three uint8 channels of any other source too, since WEBKNOSSOS can display them as RGB regardless of format. The channels of every other source — `.ims`, MRC, TIFF, CZI, DM3/DM4 — are otherwise treated as separate acquisitions and become one layer each, whatever their number and dtype. `Dataset.from_images` splits them; `Dataset.add_layer_from_images` raises `UnsupportedImageDataError` unless `allow_multiple_layers=True` (write one layer per channel) or `channel=<index>` (convert one channel) is given, since it adds a single layer by contract. Previously the dtype alone decided, so three 16-bit channels were written into one layer that WEBKNOSSOS cannot display, while an RGB `.png` was split into three grayscale layers by `from_images`. [#1496](https://github.com/scalableminds/webknossos-libs/pull/1496)
- `Dataset.from_images` now truncates RGBA to RGB like `Dataset.add_layer_from_images` does, so a screenshot converts into one RGB layer instead of four grayscale ones. Pass `truncate_rgba_to_rgb=False` to `add_layer_from_images` to keep the alpha channel as its own layer. [#1496](https://github.com/scalableminds/webknossos-libs/pull/1496)
- Timepoints are no longer split into separate layers by `allow_multiple_layers=True`; readers that can address them expose all timepoints on a `t` axis within one layer instead. Readers that cannot (images without dimension metadata) now warn that only the first timepoint is converted. `allow_multiple_layers` still splits channels. [#1477](https://github.com/scalableminds/webknossos-libs/pull/1477)
- `Dataset.add_layer_from_images`/`from_images` now verify the dataset properties are internally consistent after converting each layer and raise an error if not, instead of silently continuing. [#1477](https://github.com/scalableminds/webknossos-libs/pull/1477)
- Sped up the layer downsampling (`median` and `mode` filters), by 3x-6x with less peak memory consumed. [#1529](https://github.com/scalableminds/webknossos-libs/pull/1529)
- `numba` is now an optional dependency and is no longer installed by default, which removes about 130 MB (mostly `llvmlite`) from the base installation. Install it with `pip install webknossos[numba]` or `pip install webknossos[all]`. Without it, the `median` and `mode` downsampling works, but is significantly slower. [#1529](https://github.com/scalableminds/webknossos-libs/pull/1529)
- `Layer.add_mag_as_ref` and `RemoteLayer.add_mag_as_ref` now extend the layer bounding box by the foreign bounding box rescaled to the target mag when the `mag` keyword overrides the source mag. Previously the unscaled foreign bounding box was used, which did not match where the referenced voxels actually are in Mag(1). [#1526](https://github.com/scalableminds/webknossos-libs/pull/1526)

### Fixed
- `RemoteDataset.reopen` now keeps the `read_only` flag of the original dataset. [#1492](https://github.com/scalableminds/webknossos-libs/pull/1492)
- `Dataset.from_images` no longer raises `UnboundLocalError: cannot access local variable 'input_files'` when it is given a single file whose format no reader supports; it now reports the format as unsupported like it does for a directory. [#1496](https://github.com/scalableminds/webknossos-libs/pull/1496)
- Converting a corrupt MRC file no longer produces an empty layer or fails much later with an unrelated error: `mrcfile` parses an unreadable header permissively and reports an empty extent, which is now detected up front. [#1496](https://github.com/scalableminds/webknossos-libs/pull/1496)
- `Dataset.from_images` now names the missing optional dependency when the input contains a format whose reader could not be imported (e.g. `.ims` without `webknossos[ims]`), instead of only reporting that no supported image data was found. [#1477](https://github.com/scalableminds/webknossos-libs/pull/1477)
- Fixed `.ims` and MRC conversion with `mag` greater than 1: it crashed with "zero-size array to reduction operation maximum" once the image spanned more than one shard, and wrote corrupted data when converting compressed layers in parallel. [#1477](https://github.com/scalableminds/webknossos-libs/pull/1477)
- Fixed `.ims` and MRC conversion failing with "Could not autodetect how to load a file" when the path was passed as a `pathlib.Path` rather than a `str` or `UPath`. [#1477](https://github.com/scalableminds/webknossos-libs/pull/1477)
- Fixed `flip_x`/`flip_y` mirroring each shard individually instead of the whole image when converting `.ims` or MRC files that span more than one shard in x or y, which scrambled the output into mirrored tiles. [#1477](https://github.com/scalableminds/webknossos-libs/pull/1477)
- Fixed the bounding box reported for multi-channel n-dimensional images (e.g. a multi-channel, multi-timepoint file) contradicting the layer's channel count, which caused a spurious "Some images are larger than expected" warning and a bounding box that disagreed with the written data. [#1477](https://github.com/scalableminds/webknossos-libs/pull/1477)
- Fixed the OME-NGFF `axes`/`coordinateTransformations.scale` metadata written for layers with additional axes (e.g. time): it previously always hard-coded 4 entries (c, x, y, z) regardless of the layer's actual dimensionality, producing a spec-invalid document whose axes count didn't match the array's shape. [#1502](https://github.com/scalableminds/webknossos-libs/pull/1502)
- Fixed that changing a layer's bounding box resized the arrays of read-only mags, which modified the array metadata of the foreign dataset that a mag added with `add_mag_as_ref` points to. [#1526](https://github.com/scalableminds/webknossos-libs/pull/1526)
- Fixed that local dataset/layer/mag/attachment path resolution on Windows converted mapped/substituted network drives (e.g. `Z:\...`) to their UNC form (`\\server\share\...`), which TensorStore's local file driver rejected. [#1513](https://github.com/scalableminds/webknossos-libs/issues/1513)
- Fixed that renaming a layer of a zarr-streamed `RemoteDataset` (where layer metadata cannot be persisted) raised an opaque `StopIteration` instead of the expected `RuntimeError` explaining that the layer is read-only. [#1518](https://github.com/scalableminds/webknossos-libs/pull/1518)
- Fixed that `UnexpectedStatusError` and `CannotHandleResponseError` raised an `AttributeError` when unpickled (e.g. when raised inside a `ProcessPoolExecutor` worker), instead of reproducing the original error. [#1517](https://github.com/scalableminds/webknossos-libs/pull/1517)
- Fixed that converted datasets always have c,x,y,z axes. [#1523](https://github.com/scalableminds/webknossos-libs/pull/1523)
- Fixed RGB TIFFs converting into a single-channel z-stack (the 3 channels read as z-slices) instead of one RGB layer, since `tifffile` names the samples-per-pixel axis `S`, not `C`. A samples axis of exactly 3 tagged `photometric=rgb` with `uint8` data is now recognized as the channel axis, matching how the same pixels convert from a `.png`. [#1499](https://github.com/scalableminds/webknossos-libs/issues/1499) [#1522](https://github.com/scalableminds/webknossos-libs/pull/1522)
- Fixed converting a single 2D multi-channel image (e.g. an RGB `.png`) at `mag` greater than 1: it crashed with a mag-alignment `AssertionError`, since the batch size used to chunk the placeholder bounding box was in mag-native voxels but applied directly to the mag-1 box without scaling by the mag factor. [#1522](https://github.com/scalableminds/webknossos-libs/pull/1522)
- Fixed that `View.num_channels` returned `0` instead of `1` for a view whose bounding box has no channel axis. [#1519](https://github.com/scalableminds/webknossos-libs/pull/1519)
- Fixed that downsampling a single-channel layer with additional axes (e.g. a 4D `x, y, z, t` layer) raised `KeyError: 'The vector does not have an c component.'`. [#1540](https://github.com/scalableminds/webknossos-libs/pull/1540)


## [3.7.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.7.0) - 2026-08-12
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.6.0...v3.7.0)

### Added
- Added `Layer.coordinate_transformations` to read and set the coordinate transformations that place a layer into the coordinate space of its dataset, for both local and remote layers. The transformations are represented by the new classes `AffineCoordinateTransformation` and `ThinPlateSplineCoordinateTransformation`. [#1491](https://github.com/scalableminds/webknossos-libs/pull/1491)
- Added `Vec3Float` and `Vec3FloatLike` to `webknossos.geometry`. [#1491](https://github.com/scalableminds/webknossos-libs/pull/1491)
- Added support for the new attachment type `SegmentStatisticsAttachment` for segmentation layers. [#1490](https://github.com/scalableminds/webknossos-libs/pull/1490)

### Changed
- `Dataset.voxel_size`, `Skeleton.voxel_size`, `Annotation.edit_position`/`edit_rotation` and `Node.rotation` now return `Vec3Float` instead of a plain tuple. Since `Vec3Float` compares and hashes equal to the corresponding tuple, runtime code keeps working unchanged; type annotations that spell out `tuple[float, float, float]` for these values should be widened to `Vec3FloatLike`. [#1491](https://github.com/scalableminds/webknossos-libs/pull/1491)
- `Node.rotation`, `Annotation.edit_position` and `Annotation.edit_rotation` now reject a value that is not three numbers with a `ValueError` when it is set. Previously such a value was stored as given and only failed later, while writing the annotation. [#1491](https://github.com/scalableminds/webknossos-libs/pull/1491)
- The private `Vector3` aliases of `webknossos.annotation.annotation`, `webknossos.annotation.volume_layer`, `webknossos.skeleton.group`, `webknossos.skeleton.skeleton` and `webknossos.skeleton.tree` were replaced by the shared `Vec3Float`. [#1491](https://github.com/scalableminds/webknossos-libs/pull/1491)
- Micro-optimizations done for `Vec3Float`, `Vec3Int` and `VecInt`, e.g using `__slots__` and fast-paths for common object construction patterns. [#1491](https://github.com/scalableminds/webknossos-libs/pull/1491)

### Fixed
- `Dataset.add_layer_as_copy` and `Dataset.copy_dataset` now carry over the `default_view_configuration` and the `coordinate_transformations` of the copied layers, which were previously lost. [#1491](https://github.com/scalableminds/webknossos-libs/pull/1491)
- `Dataset.add_layer_like` no longer shares the `default_view_configuration` with the layer it copies from, so changing it on one of the two layers no longer changes it on the other as well. [#1491](https://github.com/scalableminds/webknossos-libs/pull/1491)
- Restored the ordering of `VecInt` and `Vec3Int`, which was lost when they stopped subclassing `tuple` in [#1419](https://github.com/scalableminds/webknossos-libs/pull/1419). [#1493](https://github.com/scalableminds/webknossos-libs/pull/1493)
- `Dataset.add_layer_from_images` now converts a directory of RGB images into a single RGB layer, instead of raising `UnsupportedImageDataError` about their three channels. Whether channels counted as RGB was decided from the suffix of the path it was given, and a directory has none. The same images passed as a glob pattern or as a list of files already converted, as did `Dataset.from_images`, which passes lists. [#1498](https://github.com/scalableminds/webknossos-libs/pull/1498)
- Converting an RGB image (`.png`, `.jpg`, …) no longer emits a spurious "Some images are larger than expected" warning. The expected bounding box reported the channel count as the x extent, so it never matched what was written. The written data and the layer's final bounding box were always correct. [#1498](https://github.com/scalableminds/webknossos-libs/pull/1498)
- Fixed the axis order guessed for very small images: a grayscale image three pixels wide was read as a one-pixel RGB image, and a single-row RGB image as three channels of a one-pixel image. The guess could not tell a channel axis from a real extent of length 1 or 3; every reader now reports its own axes instead. [#1498](https://github.com/scalableminds/webknossos-libs/pull/1498)
- Fixed the order of the extra axes of an image that has two or more beyond x/y/z and channel (e.g. both a time and a scene axis) depending on Python's string hash randomization, which could order the converted slices differently from one run to the next. [#1498](https://github.com/scalableminds/webknossos-libs/pull/1498)



## [3.6.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.6.0) - 2026-08-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.6...v3.6.0)

### Added
- Added `RemoteDataset.delete()` to enable deletion of remote datasets via the libs. [#1484](https://github.com/scalableminds/webknossos-libs/pull/1484)
- Added a `transform` function to resample a layer's data into another layer using either a forward `AbstractTransform` such as `AffineTransform` or an arbitrary inverse coordinate transform callable, with support for parallel processing via cluster_tools executors (e.g. multiprocessing, slurm).
- Added `BoundingBox.iter_chunk_toplefts()`, a fast, allocation-free variant of `BoundingBox.chunk()` that yields chunk toplefts as plain int tuples instead of `BoundingBox` instances, and accepts an optional `clip_to` bounding box. [#1494](https://github.com/scalableminds/webknossos-libs/pull/1494)


### Fixed
- Fixed a storage leak where downloading annotations and editing volume layers wrote zip data to temporary files on disk instead of keeping it in memory. [#1485](https://github.com/scalableminds/webknossos-libs/pull/1485)



## [3.5.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.6) - 2026-07-20
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.5...v3.5.6)

### Added
- `RemoteDataset.explore_and_add_remote` can now take optional remote storage credentials. [#1488](https://github.com/scalableminds/webknossos-libs/pull/1488)


## [3.5.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.5) - 2026-07-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.4...v3.5.5)

### Fixed
- Fix SlurmExecutor on certain slurm clusters: explicitly state `--ntasks=1` in srun calls. [#1487](https://github.com/scalableminds/webknossos-libs/pull/1487)



## [3.5.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.4) - 2026-07-08
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.3...v3.5.4)

### Fixed
- Fix SlurmExecutor on certain slurm clusters: explicitly repeat srun options that might not be inherited from sbatch. [#1483](https://github.com/scalableminds/webknossos-libs/pull/1483)


## [3.5.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.3) - 2026-06-24
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.2...v3.5.3)

### Changed
- `MagView.read_cxyz` and `MagView.write_cxyz` are more robust for datasets that have only `xyz` axes or additional axes (e.g. `t`) of length 1. [#1478](https://github.com/scalableminds/webknossos-libs/pull/1478)
- Upgraded `mypy` to `2.1.0`. [#1482](https://github.com/scalableminds/webknossos-libs/pull/1482)


### Fixed
- Fixed a conversion issue with Tiff files produced by ImageJ virtual stacks. [#1481](https://github.com/scalableminds/webknossos-libs/pull/1481)



## [3.5.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.2) - 2026-06-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.1...v3.5.2)

### Added
- Added support for Python 3.14. [#1473](https://github.com/scalableminds/webknossos-libs/pull/1473)
- Added support for endpoint and path specific AWS credentials in env vars, e.g. `AWS_ACCESS_KEY_ID__EXAMPLE_COM__BUCKET` for `s3://example.com/bucket/path/to/file`. [#1475](https://github.com/scalableminds/webknossos-libs/pull/1475)


## [3.5.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.1) - 2026-06-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.5.0...v3.5.1)

### Fixed
- Fixed unwarranted PermissionError when using Annotation.open_remote(...). [#1470](https://github.com/scalableminds/webknossos-libs/pull/1470)
- Make `MultiprocessExecutor` safe to be use from multiple threads simultaneously [#1464](https://github.com/scalableminds/webknossos-libs/pull/1464)
- Broader s3fs retries for `Not enough data...` errors. [#1479](https://github.com/scalableminds/webknossos-libs/pull/1479)



## [3.5.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.5.0) - 2026-06-02
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.4.3...v3.5.0)

### Breaking Changes
- `existing_id`, `data_store_name`, `name`, `comment`, `category`, `path_prefix` and `transfer_mode` in `RemoteAiModel.upload_from_path` are now keyword-only arguments. [#1450](https://github.com/scalableminds/webknossos-libs/pull/1450)
- `View.read_xyz` is deprecated in favor of `View.read_cxyz`. [#1461](https://github.com/scalableminds/webknossos-libs/pull/1461)

### Added
- `RemoteDataset.add_layer_as_copy`, `RemoteLayer.add_mag_as_copy` and `RemoteAttachments.add_add_attachment_as_copy` now accept `transfer_mode=TransferMode.HTTP`. [#1450](https://github.com/scalableminds/webknossos-libs/pull/1450)
- Added support for older WEBKNOSSOS server API versions. The oldest currently supported API version is v13. [#1450](https://github.com/scalableminds/webknossos-libs/pull/1450)
- Added `overwrite_pending` parameter (defaults to True) to `RemoteAttachments.add_add_attachment_as_copy`. [#1450](https://github.com/scalableminds/webknossos-libs/pull/1450)
- Added support for reading MRC files using the `mrcfile` package. [#1465](https://github.com/scalableminds/webknossos-libs/pull/1465)
- Added `View.read_cxyz` and `View.write_cxyz` to read and write arrays with guaranteed cxyz axis ordering. [#1461](https://github.com/scalableminds/webknossos-libs/pull/1461)
- Added support for mag views on `gs://`. [#1466](https://github.com/scalableminds/webknossos-libs/pull/1466)

### Changed
- Updated the api version of the webknossos-api to 14. Version 13 is still supported. [#1450](https://github.com/scalableminds/webknossos-libs/pull/1450])


## [3.4.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.4.3) - 2026-05-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.4.2...v3.4.3)

### Fixed
- faster deletion of S3 directories by using the delete methods from the s3fs file system, retry more S3 errors observed when deleting directories [#4554](https://github.com/scalableminds/webknossos-libs/pull/4554)


## [3.4.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.4.2) - 2026-04-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.4.1...v3.4.2)


## [3.4.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.4.1) - 2026-04-24
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.4.0...v3.4.1)


## [3.4.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.4.0) - 2026-04-23
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.3.0...v3.4.0)

### Added
- Added `wk.login(token="...")` as the preferred way to authenticate with the WEBKNOSSOS server. It modifies the global context for the remaining runtime of the process, but is much easier to use than the env variables or context manager. [#1457](https://github.com/scalableminds/webknossos-libs/pull/1457)
- Added `slurm+batching` distribution strategy for CLI commands. `--jobs` can be used to specify the target number of jobs and the `batch-size` key can be specified in the `--job-resources`. [#1455](https://github.com/scalableminds/webknossos-libs/pull/1455)
- Added the `--apply-mapping` option to the `export-as-tiff` CLI command. [#1455](https://github.com/scalableminds/webknossos-libs/pull/1455)
- Added `RemoteLayer.view_configuration` property to access the layer view configuration (alpha, inverted, min/max histogram, etc). [#1456](https://github.com/scalableminds/webknossos-libs/pull/1456)

### Changed
- The job resources for `slurm`, `slurm+batching` and `kubernetes` in the CLI commands are now specified as comma-separated key-value pairs instead of JSON, e.g. `--job-resources mem=10G,time=02:00:00`. The JSON syntax is still available for backwards compatibility. [#1455](https://github.com/scalableminds/webknossos-libs/pull/1455)
- The `export-as-tiff` CLI command now compressed exported segmentation layers. [#1455](https://github.com/scalableminds/webknossos-libs/pull/1455)
- S3 retry settings are eagerly applied for all CLI commands. [#1455](https://github.com/scalableminds/webknossos-libs/pull/1455)

### Fixed
- Fixed a bug in the `BufferedSliceWriter`, where Mag-1 bounding boxes were upscaled when writing to a non-Mag-1 view. [#1451](https://github.com/scalableminds/webknossos-libs/pull/1451)



## [3.3.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.3.0) - 2026-03-31
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.2.4...v3.3.0)

### Breaking Changes
- Renamed the existing `webknossos.proofreading.agglomerate_graph.AgglomerateGraph` to `webknossos.proofreading.agglomerate_graph_data.AgglomerateGraphData`. [#1435](https://github.com/scalableminds/webknossos-libs/pull/1435)
- Renamed the  `Annotation.get_agglomerate_graph` to `Annotation.get_agglomerate_graph_data`. [#1435](https://github.com/scalableminds/webknossos-libs/pull/1435)
- Renamed `RemoteDataset.download` argument `bbox` to `bounding_box`. `bbox` is still available, but deprecated.  [#1435](https://github.com/scalableminds/webknossos-libs/pull/1435)
- Moved the `s3fs` dependency to an optional extra. Install with `webknossos[s3]` or `webknossos[all]`. [#1443](https://github.com/scalableminds/webknossos-libs/pull/1443)
- The `use_bioformats` argument of `Dataset.add_layer_from_images`, `Dataset.from_images` and `RemoteDataset.from_images` is now `False` by default. `None` is not allowed anymore. [#1446](https://github.com/scalableminds/webknossos-libs/pull/1446)

### Added
- Added `RemoteDataset.add_layer_as_ref`, `RemoteLayer.add_mag_as_ref`, `RemoteAttachments.add_attachment_as_ref`, `RemoteAttachments.delete_attachment`, `RemoteAttachment.rename_attachment`, `Attachments.rename_attachments`. [#1438](https://github.com/scalableminds/webknossos-libs/pull/1438)
- Added `extend_layer_bounding_box` kwarg with default `True` to `RemoteLayer.add_mag_as_copy`. [#1438](https://github.com/scalableminds/webknossos-libs/pull/1438)
- Added `RemoteDataset.reopen` method to allow reopening with a different access mode. [#1438](https://github.com/scalableminds/webknossos-libs/pull/1438)
- Added `isVisible` attribute to `Skeleton.Tree` [#1442](https://github.com/scalableminds/webknossos-libs/pull/1442)

### Changed
- Rewrote the chunking of the tiff conversion. A non-user facing change. [#1440](https://github.com/scalableminds/webknossos-libs/pull/1440)
- Removed the proxay request recording/replaying functionality. All requests in the tests are now sent directly to the local WEBKNOSSOS instance. [#1441](https://github.com/scalableminds/webknossos-libs/pull/1441)
- Set more comfortable retries for s3 connections in the CLI commands. Call `webknossos.utils.set_s3fs_retry_settings()` for library use. [#1443](https://github.com/scalableminds/webknossos-libs/pull/1443)
- Swapped out `pims` for our fork `scm-pims`, which fixes issues with skimage. A non-user facing change. [#1445](https://github.com/scalableminds/webknossos-libs/pull/1445)


## [3.2.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.2.4) - 2026-03-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.2.3...v3.2.4)

### Fixed
- Fixed a bug in ZCYX tiff conversion where each page stores only YX data. [#1439](https://github.com/scalableminds/webknossos-libs/pull/1439)



## [3.2.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.2.3) - 2026-03-16
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.2.2...v3.2.3)

### Added
- Added a pure-Python implementation of WKW to support datasets on remote storage. Although, it is strongly recommended to use Zarr3 datasets on remote storage, for performance, interoperability and future-proofing reasons. [#1432](https://github.com/scalableminds/webknossos-libs/pull/1432)
- Added `chunk_shape` and `shard_shape` arguments to `Layer.downsample`, `Layer.downsample_mag`, `Layer.redownsample`, `Layer.downsample_mag_list`, `Layer.upsample` and `RemoteLayer.downsample`. [#1434](https://github.com/scalableminds/webknossos-libs/pull/1434)
- Added `AgglomerateAttachment.create` and `AgglomerateAttachment.create_and_add_to methods`. They take a new networkx-based `AgglomerateGraph` as input. [#1435](https://github.com/scalableminds/webknossos-libs/pull/1435)

### Changed
- The `webknossos convert` command now accepts a `--upload` flag, to upload the converted dataset to WEBKNOSSOS. In that case, the target path is not required anymore. [#1433](https://github.com/scalableminds/webknossos-libs/pull/1433)
- The `webknossos downsample` and `webknossos upsample` commands now work with remote datasets on WEBKNOSSOS. [#1433](https://github.com/scalableminds/webknossos-libs/pull/1433)
- The default shard shape for downsampled mags is now `(1024, 1024, 1024)` (default) or `(4096, 4096, 32)` (zarr3 and 32 sections or less) or `(32, 32, 32)` (zarr2) and the chunk shape is now `(32, 32, 32)`. [#1434](https://github.com/scalableminds/webknossos-libs/pull/1434)
- The `axisOrder` field of the `MagViewProperties` is now always persisted in the `datasource-properties.json` file to avoid misinterpretation of the implicit axis ordering. [#1437](https://github.com/scalableminds/webknossos-libs/pull/1437)

### Fixed
- Fixed a bug in the bounding box parsing, when "c" is not present in the axisOrder. [#1436](https://github.com/scalableminds/webknossos-libs/pull/1436)



## [3.2.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.2.2) - 2026-03-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.2.1...v3.2.2)

### Changed
- `Attachment.from_path_and_name` now accepts `str` for `path` and `dataset_path`. `dataset_path` is now fully optional, when missing the `path` is being resolved into an absolute path. [#1430](https://github.com/scalableminds/webknossos-libs/pull/1430)


## [3.2.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.2.1) - 2026-03-02
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.2.0...v3.2.1)


## [3.2.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.2.0) - 2026-02-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.1.5...v3.2.0)

### Breaking Changes
- Moved from positional argument to keyword-only argument [#1418](https://github.com/scalableminds/webknossos-libs/pull/1418):
  - `relative_bounding_box` and `absolute_bounding_box` in `View.read_xyz`
  - `chunk_shape`, `executor` and `progress_desc` in `View.for_each_chunk`
  - `chunk_shape`, `executor` and `progress_desc` in `View.map_chunk`
  - `chunk_border_alignments` and `read_only` in `View.chunk`
  - `source_chunk_shape`, `target_chunk_shape`, `executor` and `progress_desc` in `View.for_zipped_chunks`
  - `chunk_shape`, `executor` and `progress_desc` in `View.content_is_equal`
  - `organization_id`, `sharing_token`, `webknossos_url`, `dataset_id`, `annotation_id`, `access_mode`, `use_zarr_streaming` and `read_only` in `Dataset.open_remote`
  - `path_prefix` and `transfer_mode` in `Dataset.publish_to_preliminary_dataset`
  - `dataset_name_or_url`, `organization_id`, `webknossos_url`, `dataset_id`, `organization`, `datastore_url` and `token` in `Dataset.trigger_reload_in_datastore`
  - `zarr_streaming_path`, `dataset_properties`, `dataset_id`, `annotation_id`, `context` and `read_only` in `RemoteDataset.__init__` (should not be used directly)
  - `organization_id`, `sharing_token`, `webknossos_url`, `dataset_id`, `annotation_id_or_url`, `use_zarr_streaming`, `access_mode` and `read_only` in `RemoteDataset.open`
  - `sharing_token`, `bbox`, `layers`, `mags`, `path` and `exist_ok` in `RemoteDataset.download`
  - `layer_name`, `mesh_file_name`, `datastore_url`, `lod`, `mapping_name`, `mapping_type`, `mag`, `seed_position`, `token` and `sharing_token` in `RemoteDataset.download_mesh`
  - `dataset_name_or_url`, `organization_id`, `webknossos_url`, `dataset_id`, `organization`, `datastore_url` and `token` in `RemoteDataset.trigger_reload_in_datastore`
  - `folder_path` in `RemoteDataset.explore_and_add_remote`
  - `name`, `organization_id`, `tags` and `folder_id` in `RemoteDatasetRegistry.__init__` (should not be used directly)
- `VecInt` and `Vec3Int` don't inherit from tuple anymore. Instead, they have an internal attribute that holds the data. Instance checks for tuple don't work anymore. [#1419](https://github.com/scalableminds/webknossos-libs/pull/1419)
- Calling the `x`, `y`, `z` and `c` properties of `VecInt` or `Vec3Int` now raises a `KeyError` instead of a `ValueError` if the axis is missing. [#1419](https://github.com/scalableminds/webknossos-libs/pull/1419)
- Removed `dtype_per_layer` arguments and properties as they have been deprecated for a long time. [#1426](https://github.com/scalableminds/webknossos-libs/pull/1426)
- Deprecated `dtype_per_channel` argument in `Dataset.add_layer` and `Dataset.get_or_add_layer` and property in `Layer`. Use `dtype` instead. [#1426](https://github.com/scalableminds/webknossos-libs/pull/1426)
- Deprecated `RemoteAttachments.upload_attachment`. Use `RemoteAttachments.add_attachment_as_copy` instead. [#1427](https://github.com/scalableminds/webknossos-libs/pull/1427)
- Deprecated `Attachments.{add_mesh,add_agglomerate,add_connectome,set_segment_index,set_cumsum}` methods. Use `*Attachment.from_path_and_name` and `Attachments.{add_attachment_as_copy,add_attachment_as_ref}` instead. [#1427](https://github.com/scalableminds/webknossos-libs/pull/1427)

### Added
- Added support for proxy paths when accessing RemoteDatasets. Use `RemoteDataset.open(..., access_mode=RemoteAccessMode.PROXY_PATH)`. [#1418](https://github.com/scalableminds/webknossos-libs/pull/1418)
- Added `parent` property to `RemoteFolder`. [#1418](https://github.com/scalableminds/webknossos-libs/pull/1418)
- Added `dtype` argument to `Dataset.add_layer`, `Dataset.get_or_add_layer`. Added `dtype` property to `Layer`. [#1426](https://github.com/scalableminds/webknossos-libs/pull/1426)
- Added `RemoteDataset.add_layer_as_copy`. [#1427](https://github.com/scalableminds/webknossos-libs/pull/1427)
- Added `RemoteDataset.get_or_add_layer`. [#1427](https://github.com/scalableminds/webknossos-libs/pull/1427)
- Added `RemoteAttachments.add_attachment_as_copy`. [#1427](https://github.com/scalableminds/webknossos-libs/pull/1427)
- Added `RemoteAiModel` class, allowing to access information about trained AI models registered in WEBKNOSSOS. [#1409](https://github.com/scalableminds/webknossos-libs/pull/1409)

### Changed
- The `RemoteDataset.open` method now accepts `access_mode` instead of `use_zarr_streaming`. `use_zarr_streaming` is still supported, but deprecated. [#1418](https://github.com/scalableminds/webknossos-libs/pull/1418)
- Renamed `folder_path` to `folder` in `RemoteDataset.explore_and_add_remote`. [#1418](https://github.com/scalableminds/webknossos-libs/pull/1418)
- Renamed `folder_id` to `folder` in `Dataset.upload`. [#1418](https://github.com/scalableminds/webknossos-libs/pull/1418)
- Renamed `folder_id` to `folder` in `RemoteDataset.list`. [#1418](https://github.com/scalableminds/webknossos-libs/pull/1418)
- The elementClass parsing is done in the structuring now. [#1418](https://github.com/scalableminds/webknossos-libs/pull/1418)
- The restriction to have the channel axis as first axis is now removed. Arbitrary axes are allowed. [#1418](https://github.com/scalableminds/webknossos-libs/pull/1418)
- Within the library a new `NormalizedBoundingBox` class is used to represent bounding boxes with an explicit c-axis (channels). The `NormalizedBoundingBox` is used as the primary bounding box attribute throughout the library. It is also used for de/serialization of the dataset properties. The interface of the `BoundingBox` class is intentionally kept stable, but computed from the `NormalizedBoundingBox`. Likewise, the `num_channels` attribute is computed from the `NormalizedBoundingBox`. [#1418](https://github.com/scalableminds/webknossos-libs/pull/1418)
- The `dimension` argument in `View.get_buffered_slice_writer`, `View.get_buffered_slice_reader`, `BufferedSliceWriter.__init__` and `BufferedSliceReader.__init__` now takes named axis (string) instead of integer index, e.g. `"z"` instead of `2`. Integers are deprecated. [#1418](https://github.com/scalableminds/webknossos-libs/pull/1418)
- Annotation loading now throws a `FileNotFoundError` instead of `AssertionError` if the specified path does not exist. [#1425](https://github.com/scalableminds/webknossos-libs/pull/1425)


## [3.1.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.1.5) - 2026-02-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.1.4...v3.1.5)

### Added
- Added `--data-format` option to `webknossos download` CLI command. [#1422](https://github.com/scalableminds/webknossos-libs/pull/1422)


## [3.1.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.1.4) - 2026-01-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.1.3...v3.1.4)

### Added
- New functions for RemoteDataset `add_layer`, `downsample` and RemoteLayer `add_mag_as_copy`, `delete_mag`, `name` (setter), `downsample`

### Changed
- Improved downsampling performance of segmentation data by at least 4x and of other data by at least 2x. [#1406](https://github.com/scalableminds/webknossos-libs/pull/1406)


## [3.1.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.1.3) - 2026-01-15
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.1.2...v3.1.3)

### Added
- Added `--transfer-mode` option to `webknossos upload` CLI command. [#1415](https://github.com/scalableminds/webknossos-libs/pull/1415)


## [3.1.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.1.2) - 2026-01-14
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.1.1...v3.1.2)


## [3.1.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.1.1) - 2026-01-14
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.1.0...v3.1.1)

### Added
- Added `chunk_shape` argument to `View.content_is_equal`. [#1410](https://github.com/scalableminds/webknossos-libs/pull/1410)

### Changed
- Bump `python-dateutil` dependency for py3.12 support without deprecation warning. [#1414](https://github.com/scalableminds/webknossos-libs/pull/1414)


## [3.1.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.1.0) - 2025-12-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.0.4...v3.1.0)

### Added
- Added `--folder` option to `upload` CLI command. [#1408](https://github.com/scalableminds/webknossos-libs/pull/1408)

### Changed
- Relaxed layer name validation to match WEBKNOSSOS behavior. [#1402](https://github.com/scalableminds/webknossos-libs/pull/1402)
- Better heuristic for detecting number of channels, when `numChannels` is missing. [#1402](https://github.com/scalableminds/webknossos-libs/pull/1402)

### Fixed
- Fix mag and attachment paths in Zarr annotation volume layer export. [#1401](https://github.com/scalableminds/webknossos-libs/pull/1401)



## [3.0.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.0.4) - 2025-11-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.0.3...v3.0.4)

### Changed
- The interactive prompt asking for the WEBKNOSSOS user token was removed. Specify your token as parameter or environment variable to ensure authenticated requests to WEBKNOSSOS server. [#1391](https://github.com/scalableminds/webknossos-libs/pull/1391)
- Updated pylibCZIrw package to 5.1.1, which does not require custom-built wheels anymore. [#1394](https://github.com/scalableminds/webknossos-libs/pull/1394)
- In the methods `Dataset.trigger_dataset_import`, `Dataset.trigger_reload_in_datastore` and `RemoteDataset.trigger_reload_in_datastore` the parameter `token` was deprecated (use an authenticated webknossos context instead). In `RemoteDataset.download_mesh` and `RemoteSegmentationLayer.download_mesh` the parameter `token` was renamed to `sharing_token` to clarify that it is meant for a dataset sharing token. Otherwise, use an authenticated webknossos context instead. [#1400](https://github.com/scalableminds/webknossos-libs/pull/1400)

### Fixed
- Fixed bug in convert-zarr CLI command. [#1405](https://github.com/scalableminds/webknossos-libs/pull/1405)
- Fixed a bug where user tokens would sometimes show up in the logging as a GET parameter. [#1400](https://github.com/scalableminds/webknossos-libs/pull/1400)


## [3.0.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.0.3) - 2025-11-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.0.2...v3.0.3)

### Fixed
- Fixed test.py to actually fail, if tests fail. [#1392](https://github.com/scalableminds/webknossos-libs/pull/1392)
- Fixed Attachments.delete_attachment. [#1392](https://github.com/scalableminds/webknossos-libs/pull/1392)



## [3.0.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.0.2) - 2025-11-10
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.0.1...v3.0.2)

### Added
- Added symlink transfer mode. [#1390](https://github.com/scalableminds/webknossos-libs/pull/1390)
- Added method RemoteSegmentationLayer.upload_attachment. [#1390](https://github.com/scalableminds/webknossos-libs/pull/1390)

### Changed
- RemoteLayers are read-only in the zarr_streaming case. [#1390](https://github.com/scalableminds/webknossos-libs/pull/1390)

### Fixed
- RemoteSegmentationLayers and RemoteAttachments now sync correctly to the server state. [#1390](https://github.com/scalableminds/webknossos-libs/pull/1390)



## [3.0.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.0.1) - 2025-10-30
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v3.0.0...v3.0.1)

### Fixed
- Fixed a bug where some tiff images could not be correctly converted to wkw/zarr, yielding KeyErrors. [#1388](https://github.com/scalableminds/webknossos-libs/pull/1388)



## [3.0.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v3.0.0) - 2025-10-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.5.0...v3.0.0)

### Breaking Changes
- The `endpoint_url` in `UPath` objects is now stored directly in the `storage_options` dict, instead of being stored in the `storage_options["client_kwargs"]` dict. [#1365](https://github.com/scalableminds/webknossos-libs/pull/1365)
- Removed Docker image `scalableminds/webknossos-cli` build. It will not be released further. [#1376](https://github.com/scalableminds/webknossos-libs/pull/1376)
- Removed inference of channels in case `numChannels` is not set in the `datasource-properties.json`. `numChannels == 1` is assumed and fails upon reading, if otherwise. [#1386](https://github.com/scalableminds/webknossos-libs/pull/1386)

### Added
- Dataset.add_layer_as_ref() now accepts RemoteLayer objects as well as Layer objects. [#1371](https://github.com/scalableminds/webknossos-libs/pull/1371])
- RemoteDataset.annotation_id is now exposed, when available. [#1380](https://github.com/scalableminds/webknossos-libs/pull/1380)
- RemoteDataset.open() now accepts an annotation url as well. [#1380](https://github.com/scalableminds/webknossos-libs/pull/1380)
- RemoteAnnotation, now has a get_agglomerate_graph method, to make working with proofreading annotations easier. [#1361](https://github.com/scalableminds/webknossos-libs/pull/1361)
- Added `RemoteDataset.used_storage_bytes` property. [#1386](https://github.com/scalableminds/webknossos-libs/pull/1386)
- Added read support for N5 and neuroglancer precomputed data formats. [#1386](https://github.com/scalableminds/webknossos-libs/pull/1386)

### Changed
- Ported `test.sh` to `test.py`, run with `uv run test.py`. [#1379](https://github.com/scalableminds/webknossos-libs/pull/1379)
- `Dataset.add_layer_as_ref(remote_layer.path)` does not work anymore. Please use `Dataset.add_layer_as_ref(remote_layer)` instead. [#1371](https://github.com/scalableminds/webknossos-libs/pull/1371])
- Due to the refactoring, the imports of various classes have changed. Please update your code accordingly. [#1371](https://github.com/scalableminds/webknossos-libs/pull/1371])
- Deprecated a number of methods [#1371](https://github.com/scalableminds/webknossos-libs/pull/1371]):
  - `Dataset.open_remote()`, use `RemoteDataset.open` instead.
  - `RemoteDataset.download_mesh()`, use `remote_segmentation_layer.download_mesh()` instead.
  - `Dataset.get_remote_datasets()`, use `RemoteDataset.list()` instead.
  - `Dataset.download()`, use `RemoteDataset.download()` instead.
  - `mag_view.is_foreign`, use `layer.is_mag_view_foreign(mag_view)` instead.
  - `Dataset.trigger_reload_in_datastore()`, use `RemoteDataset.trigger_reload_in_datastore()` instead.
- Replaced `pathlib.Path` for `upath.UPath` internally. `pathlib.Path` is still supported for user-facing APIs. Adds support for `universal_pathlib` version 0.3.x. [#1374](https://github.com/scalableminds/webknossos-libs/pull/1374)
- Only use fs-based copy for mags on local file systems and S3. Other protocols, e.g. memory and HTTP, have caveats that break fs-based copying. [#1365](https://github.com/scalableminds/webknossos-libs/pull/1365)
- The `add_*` methods in `Attachments` now return the created attachment objects, similar to `add_layer` and `add_mag`. [#1365](https://github.com/scalableminds/webknossos-libs/pull/1365)
- The returned dataset ID from dataset exploration is now used. [#1378](https://github.com/scalableminds/webknossos-libs/pull/1378)
- Refactored the architecture, by introducing RemoteLayers, RemoteSegmentationLayers and their abstract base classes. [#1371](https://github.com/scalableminds/webknossos-libs/pull/1371])
- Updated the api version of the webknossos-api to 12. [#1371](https://github.com/scalableminds/webknossos-libs/pull/1371])
- Allowing RemoteDataset to align mags, when down- or upsampling [#1382](https://github.com/scalableminds/webknossos-libs/pull/1382)
- RemoteDatasets that use zarr streaming are no longer read-only. [#1383](https://github.com/scalableminds/webknossos-libs/pull/1383)
- Introduced transfer modes COPY, MOVE_AND_SYMLINK and HTTP for Dataset.upload() [#1384](https://github.com/scalableminds/webknossos-libs/pull/1384)

### Fixed
- Fixed test.py to parse the command line arguments correctly. [#1383](https://github.com/scalableminds/webknossos-libs/pull/1383)
- Fixed a bug in the CLI tool export_as_tiff, where filenames would not match the data z position exactly. [#1387](https://github.com/scalableminds/webknossos-libs/pull/1387)


## [2.5.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.5.0) - 2025-10-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.12...v2.5.0)

### Added
- Added context manager `VolumeLayer.edit` for creating and modifying volume annotations. [#1340](https://github.com/scalableminds/webknossos-libs/pull/1340)
- Added `overwrite_existing` flag to `convert`, `convert-raw` and `convert-zarr` CLI commands. Use with caution. [#1372](https://github.com/scalableminds/webknossos-libs/pull/1372)
- Added `downsample`, `max-mag`, `interpolation-mode`, `sampling-mode` args to `convert`, `convert-raw` and `convert-zarr` CLI commands, where it was missing, for consistency. [#1372](https://github.com/scalableminds/webknossos-libs/pull/1372)
- Added value rescaling to `convert-raw` CLI command through `source-dtype` and `rescale-min-max` args. [#1372](https://github.com/scalableminds/webknossos-libs/pull/1372)
- Added `interpolation_mode` and `compress` kwargs to `Dataset.downsample` method. [#1372](https://github.com/scalableminds/webknossos-libs/pull/1372)
- Added `Team.get_by_id`, `Team.add_user` and `Team.delete` methods. [#1373](https://github.com/scalableminds/webknossos-libs/pull/1373)
- Added `RemoteFolder.get_root`, `RemoteFolder.get_subfolders`, `RemoteFolder.get_datasets`, `RemoteFolder.add_subfolder`, `RemoteFolder.move_to`, `RemoteFolder.delete` methods and `RemoteFolder.allowed_teams`, `RemoteFolder.name` properties. [#1373](https://github.com/scalableminds/webknossos-libs/pull/1373)

### Changed
- `Team.add` now returns the created team object. [#1373](https://github.com/scalableminds/webknossos-libs/pull/1373)
- Moved `Team` to `webknossos.administration.team` module. [#1373](https://github.com/scalableminds/webknossos-libs/pull/1373)


## [2.4.12](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.12) - 2025-09-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.11...v2.4.12)

### Changed
- Disabled conditional writes for S3 buckets in tensorstore. [#1368](https://github.com/scalableminds/webknossos-libs/pull/1368)

### Fixed
- Fixed that some operations that need an authentication token didn’t ask for it but just failed. [#1366](https://github.com/scalableminds/webknossos-libs/pull/1366)



## [2.4.11](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.11) - 2025-09-02
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.10...v2.4.11)

### Breaking Changes
- All internal API client methods (`webknossos.client`) use keyword-only arguments. [#1363](https://github.com/scalableminds/webknossos-libs/pull/1363)
- The signature of `Dataset.trigger_reload_on_datastore` changed. `dataset_name` has been renamed to `dataset_name_or_url`. Alternatively, a `dataset_id` can be supplied. [#1363](https://github.com/scalableminds/webknossos-libs/pull/1363)

### Changed
- `Layer.add_mag_as_copy` now automatically uses file-based copy, if possible. Therefore, `Dataset.fs_copy_dataset`, `Dataset.add_fs_copy_layer` and `Layer.add_fs_copy_mag` are deprecated. [#1362](https://github.com/scalableminds/webknossos-libs/pull/1362)
- The API methods now use `v10` API version of Webknossos. Datasets are now referenced by ID instead of dataset name or directory name. [#1363](https://github.com/scalableminds/webknossos-libs/pull/1363)


## [2.4.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.10) - 2025-08-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.9...v2.4.10)

### Added
- Added support for remote datasets and annotations to `webknossos export-as-tiff`. [#1356](https://github.com/scalableminds/webknossos-libs/pull/1356)


## [2.4.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.9) - 2025-08-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.8...v2.4.9)

### Fixed
- Fixed a bug where paths of references mags were wrong, if the target dataset's path was a prefix of the source dataset's path. [#1346](https://github.com/scalableminds/webknossos-libs/pull/1346)



## [2.4.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.8) - 2025-08-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.7...v2.4.8)

### Added
- Added support for reading wkw datasets with the new "mag" key in datasource-properties.json, which replaces "wkwResolutions" for datasets written out by the webknossos server. [#1349](https://github.com/scalableminds/webknossos-libs/pull/1349)


## [2.4.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.7) - 2025-07-30
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.6...v2.4.7)

### Added
- Added `MagView.rechunk` methods to allow for rechunking of datasets. [#1342](https://github.com/scalableminds/webknossos-libs/pull/1342)
- Added the option to configure the codecs of Zarr3 datasets. Supply a `Zarr3Config` to the `compress` argument in `Layer.add_mag` or similar methods. `codecs` and `chunk_key_encoding` can be customized. [#1343](https://github.com/scalableminds/webknossos-libs/pull/1343)
- Added method `download_mesh` to the `RemoteDataset` and `RemoteAnnotation` classes to allow download of .stl files. [#1307](https://github.com/scalableminds/webknossos-libs/pull/1307)

### Changed
- Enforces that `chunk_shape` and `shard_shape` have power-of-two values. This assumptions was used in the code previously, but not explicitly enforced. [#1342](https://github.com/scalableminds/webknossos-libs/pull/1342)
- The `sharding_indexed` codec is no longer used if `chunk_shape == shard_shape`. [#1343](https://github.com/scalableminds/webknossos-libs/pull/1343)


## [2.4.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.6) - 2025-07-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.5...v2.4.6)


## [2.4.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.5) - 2025-07-16
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.4...v2.4.5)

### Fixed
- Fixed an issue where the unit of the scale (voxel_size) was not considered when reading the NML. [#1339](https://github.com/scalableminds/webknossos-libs/pull/1339)



## [2.4.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.4) - 2025-07-14
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.3...v2.4.4)

### Added
- The function `Dataset.announce_manual_upload` now takes an additional optional parameter `dataset_url` to select the correct datastore in a multi-datastore setup. [#1336](https://github.com/scalableminds/webknossos-libs/pull/1336)

### Changed
- Every file that sends logging messages has its own logger now. This can be used to selectively disable loggers. [#1335](https://github.com/scalableminds/webknossos-libs/pull/1335)
- Enabled compression by default for `convert-zarr` and `convert-raw` CLI commands. [#1338](https://github.com/scalableminds/webknossos-libs/pull/1338)
- Add more (network) errors ("UNAVAILABLE", "Unknown error") to list of retryable errors. [#1341](https://github.com/scalableminds/webknossos-libs/pull/1341)


## [2.4.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.3) - 2025-07-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.2...v2.4.3)

### Changed
- Warnings regarding missing pims image readers are only printed once during conversion. Error messages regarding wk-libs version are not displayed in slurm environments. [#1266](https://github.com/scalableminds/webknossos-libs/pull/1266)

### Fixed
- Fixed mag and attachment paths under Windows. [#1329](https://github.com/scalableminds/webknossos-libs/pull/1329)


## [2.4.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.2) - 2025-07-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.1...v2.4.2)

### Added
- Added operations for `Project`, `Task` and `TaskType` classes and objects: [#1294](https://github.com/scalableminds/webknossos-libs/pull/1294)
  - Added operations for `Project` class:
    - `Project.create()` for creating a new project.
    - `my_project.delete()` to delete a project object
  - Added `my_project.update()` to update `priority`, `expected_time` and `is_blacklisted_from_report` values of an existing project object.
  - Added operations for `TaskType` class:
    - `TaskType.get_list()` to get all `TaskType` objects.
    - `TaskType.get_by_id()` to get a `TaskType` by id.
    - `TaskType.get_by_name()` to get a `TaskType` by name.
    - `TaskType.create()` to create a new `TaskType`.
  - Added operations `my_task_type.delete()` method for `TaskType` objects.
  - Added `Task.get_list()`to get all `Task` objects.
  - Added operations for `Task` objects:
    - `my_task.update()` to update a `Task` object.
    - `my_task.delete()` to delete a `Task` object.
- Added `TaskExperience` class to store domain and value pair.
- The libs client now uses versioned datastore routes for improved compatibility across webknossos versions. [#1328](https://github.com/scalableminds/webknossos-libs/pull/1328)

### Fixed
- Fixed the tests for the newest WEBKNOSSOS version. [#1328](https://github.com/scalableminds/webknossos-libs/pull/1328)


## [2.4.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.1) - 2025-07-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.4.0...v2.4.1)

### Changed
- Limit custom retries (e.g. additional to tensorstore internal retries) to certain network errors ("Too Many Requests", "GatewayTimeout"). [#1330](https://github.com/scalableminds/webknossos-libs/pull/1330)


## [2.4.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.4.0) - 2025-06-24
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.11...v2.4.0)

### Breaking Changes
- `Dataset.shallow_copy_dataset` does not symlink layers, mags and attachments anymore. Instead mags and attachments are referenced by their path. [#1290](https://github.com/scalableminds/webknossos-libs/pull/1290)
- Deprecated a number of methods [#1290](https://github.com/scalableminds/webknossos-libs/pull/1290):
  - `Dataset.add_symlink_layer`, use `Dataset.add_layer_as_ref` instead.
  - `Dataset.add_remote_layer`, use `Dataset.add_layer_as_ref` instead (renamed).
  - `Dataset.add_copy_layer`, use `Dataset.add_layer_as_copy` instead (renamed).
  - `Layer.add_symlink_mag`, use `Layer.add_mag_as_ref` instead.
  - `Layer.add_remote_mag`, use `Layer.add_mag_as_ref` instead (renamed).
  - `Layer.add_copy_mag`, use `Layer.add_mag_as_copy` instead (renamed).
  - `Attachments.add_symlink_attachments`, use `Attachments.add_attachment_as_ref` instead (note the singular form).
  - `Attachments.add_attachments`, use `Attachments.add_attachment_as_ref` instead (note the singular form).
  - `Attachments.add_copy_attachments`, use `Attachments.add_attachment_as_copy` instead (note the singular form).
- `Dataset.add_layer` and `Dataset.add_layer_like` as well as derived methods do not eagerly create a folder for the layer anymore. Folders will be created, if necessary, when mags or attachments are added.  [#1290](https://github.com/scalableminds/webknossos-libs/pull/1290)



### Changed
- Changed the default path type to `UPath` [#1326](https://github.com/scalableminds/webknossos-libs/pull/1326)
- All mags now store their path in the `datasource-properties.json` file. This eliminates the need for symlinks and removes the need to check multiple possible mag paths (e.g. 1-1-1 or 1). It also unifies local and remote mags. [#1290](https://github.com/scalableminds/webknossos-libs/pull/1290)
- Dataset-local mags and attachments use the `./` prefix for their path in compliance with [IETF RFC1808](https://datatracker.ietf.org/doc/html/rfc1808). [#1290](https://github.com/scalableminds/webknossos-libs/pull/1290)


## [2.3.11](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.11) - 2025-06-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.10...v2.3.11)

### Fixed
- Fixed excessive RAM consumption during downsampling by chunking the computation. [#1325](https://github.com/scalableminds/webknossos-libs/pull/1325)



## [2.3.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.10) - 2025-06-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.9...v2.3.10)

### Added
- Added `layers_to_ignore` argument to `Dataset.copy_dataset`. [#1321](https://github.com/scalableminds/webknossos-libs/pull/1321)

### Fixed
- Make number of retries and backoff factor configurable (mainly for tensorstore reads/writes). See `DEFAULT_NUM_RETRIES` and `DEFAULT_BACKOFF_FACTOR` environment variables. [#1323](https://github.com/scalableminds/webknossos-libs/pull/1323)


## [2.3.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.9) - 2025-06-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.8...v2.3.9)

### Added
- Added a feature to track attached files of a segmentation layer. Previously, these files were only auto-detected by WEBKNOSSOS based on the location in special folders. Attachments can be added, e.g. `dataset.get_segmentation_layer("segmentation").attachments.add_mesh('path/to/meshfile.hdf5')`. [#1312](https://github.com/scalableminds/webknossos-libs/pull/1312)
- Added a `with_attachments` parameter to `Dataset.copy_dataset` to copy attachments. [#1312](https://github.com/scalableminds/webknossos-libs/pull/1312)
- Added a `get_segmentation_layer` method to `Dataset` to get a correctly-typed segmentation layer by name. [#1312](https://github.com/scalableminds/webknossos-libs/pull/1312)
- Retry asynchronous tensorstore calls on failure to make operation on object storage datasets accessed via network more robust. [#1319](https://github.com/scalableminds/webknossos-libs/pull/1319)

### Changed
- When adding a layer, the used dtype is only valid if it is supported by webknossos. [#1316](https://github.com/scalableminds/webknossos-libs/pull/1316)

### Fixed
- Fixed an issue that creates an Error when `add_mag()` was called just with a `chunk_shape`. [#1315](https://github.com/scalableminds/webknossos-libs/pull/1315)


## [2.3.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.8) - 2025-05-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.7...v2.3.8)

### Changed
- Made the `folder_id` parameter of `Dataset.announce_manual_upload` optional. [#1313](https://github.com/scalableminds/webknossos-libs/pull/1313)


## [2.3.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.7) - 2025-05-27
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.6...v2.3.7)

### Changed
- Pin tifffile version to 2025.5.21 or below. [#1314](https://github.com/scalableminds/webknossos-libs/pull/1314)


## [2.3.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.6) - 2025-05-20
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.5...v2.3.6)

### Added
- Add support for in-memory zarr3 datasets (using the Tensorstore in-memory KvStore driver). [#1310](https://github.com/scalableminds/webknossos-libs/pull/1310)

### Changed
- Added url parsing in webknossos download CLI command, to get webknossos url without environment variable. [#1299](https://github.com/scalableminds/webknossos-libs/pull/1299)


## [2.3.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.5) - 2025-05-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.4...v2.3.5)

### Added
- Added `--downsample` flag to `webknossos convert` CLI command. [#1305](https://github.com/scalableminds/webknossos-libs/pull/1305)

### Changed
- Uses compression by default for `webknossos convert` CLI command. [#1305](https://github.com/scalableminds/webknossos-libs/pull/1305)

### Fixed
- Pinned `click<8.2.0` because of incompatibility with `typer`. [#1305](https://github.com/scalableminds/webknossos-libs/pull/1305)



## [2.3.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.4) - 2025-05-12
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.3...v2.3.4)

### Fixed
- Fixed deletion of symlinked mags. [#1300](https://github.com/scalableminds/webknossos-libs/pull/1300)



## [2.3.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.3) - 2025-05-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.2...v2.3.3)

### Fixed
- Fixed an issue with `Dataset.get_remote_datasets()` that causes value lookups to fail. [#1286](https://github.com/scalableminds/webknossos-libs/pull/1286)
- Fixed issue with adding remote mags to local dataset due to some UPath checks failing for paths from different file systems. [#1298](https://github.com/scalableminds/webknossos-libs/pull/1298)



## [2.3.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.2) - 2025-04-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.1...v2.3.2)

### Fixed
For S3 mag paths, do not dump endpoint_url protocol ("https") in the mag path when writing to dataset_properties.json. Correctly parse S3 paths for remote mags when reading from dataset_properties.json.[#1293](https://github.com/scalableminds/webknossos-libs/pull/1293)


## [2.3.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.1) - 2025-04-24
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.3.0...v2.3.1)

### Added
- Added argument `require_unique_name` to `Dataset.announce_manual_upload()`. Additionally, the method returns a tuple of `new_dataset_id` and `directory_name` now. [#1283](https://github.com/scalableminds/webknossos-libs/pull/1283)

### Changed
- Upgraded `tensorstore` to `0.1.74`. [#1292](https://github.com/scalableminds/webknossos-libs/pull/1292)


## [2.3.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.3.0) - 2025-04-22
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.2.0...v2.3.0)

### Added
- Added a `version` field to the `datasource-properties.json` file, which is always set to `1`, for now. [#1288](https://github.com/scalableminds/webknossos-libs/pull/1288)

### Changed
- The `Layer.path` property now always returns `Dataset.path / layer.name`, even if all mags are stored remotely. [#1288](https://github.com/scalableminds/webknossos-libs/pull/1288)
- `Layer.is_remote_to_dataset` is deprecated in favor of `Layer.is_foreign` and `MagView.is_remote_to_dataset` is deprecated in favor of `MagView.is_foreign`. [#1288](https://github.com/scalableminds/webknossos-libs/pull/1288)
- Relative `path` fields in the mag definition of a `datasource-properties.json` file are now interpreted relative to the `Dataset.path`. [#1288](https://github.com/scalableminds/webknossos-libs/pull/1288)


## [2.2.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.2.0) - 2025-04-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.1.0...v2.2.0)

### Breaking Changes
- If `buffer_shape` is passed to `Layer.upsample()` it must be a multiple of the `shard_shape`. [#1287](https://github.com/scalableminds/webknossos-libs/pull/1287)

### Changed
- Using `x-auth-header` to send tokens to datastore. [#1270](https://github.com/scalableminds/webknossos-libs/pull/1270)
- Add clarification that bounding box size is in units of voxels [#1289](https://github.com/scalableminds/webknossos-libs/pull/1289)

### Fixed
- Fixed an issue with upsampling views. [#1287](https://github.com/scalableminds/webknossos-libs/pull/1287)


## [2.1.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.1.0) - 2025-04-01
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.7...v2.1.0)

### Breaking Changes
- Dropped support for Python 3.9. [#1277](https://github.com/scalableminds/webknossos-libs/pull/1277)

### Added
- Adds the field `totalFileSizeInBytes` to the dataset upload information. [#1264](https://github.com/scalableminds/webknossos-libs/pull/1264)
- Added support for metadata in segment and trees. [#1271](https://github.com/scalableminds/webknossos-libs/pull/1271)
- Added a warning on import if a newer version of the `webknossos` package is available from PyPI. [#1280](https://github.com/scalableminds/webknossos-libs/pull/1280)

### Changed
- Upgraded `tensorstore` to `0.1.72`. [#1277](https://github.com/scalableminds/webknossos-libs/pull/1277)


## [2.0.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.7) - 2025-03-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.6...v2.0.7)

### Changed
- Pinned `tensorstore` to `<=0.1.71`. [#1276](https://github.com/scalableminds/webknossos-libs/pull/1276)


## [2.0.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.6) - 2025-03-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.5...v2.0.6)

### Fixed
- Fixed an issue with uploading datasets where the dataset name is already in use. [#1275](https://github.com/scalableminds/webknossos-libs/pull/1275)



## [2.0.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.5) - 2025-03-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.4...v2.0.5)

### Changed
- Changed the default dimension separator for Zarr 2 arrays from `.` to `/`. [#1274](https://github.com/scalableminds/webknossos-libs/pull/1274)


## [2.0.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.4) - 2025-03-19
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.3...v2.0.4)

### Changed
- For Zarr3 datasets, the OME-Zarr 0.5 metadata is now written. [#1272](https://github.com/scalableminds/webknossos-libs/pull/1272)

### Fixed
- Fixed an issue where it was attempted to overwrite the OME-Zarr metadata for symlinked layers. [#1272](https://github.com/scalableminds/webknossos-libs/pull/1272)



## [2.0.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.3) - 2025-03-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.2...v2.0.3)


## [2.0.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.2) - 2025-03-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.1...v2.0.2)

### Added
- Added tests for NDBoundingBox and VecInt classes. [#1268](https://github.com/scalableminds/webknossos-libs/pull/1268)

### Changed
- Removed `PimsImagejTiffReader` in favor of the unified `PimsTiffReader`. [#1269](https://github.com/scalableminds/webknossos-libs/pull/1269)

### Fixed
- Fixed issues with tiff conversion for tiff files that don't use pages for z and other axes. [#1269](https://github.com/scalableminds/webknossos-libs/pull/1269)



## [2.0.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.1) - 2025-03-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v2.0.0...v2.0.1)

### Added
- Added `get_remote_annotations()` to AnnotationInfo class to get a list of all remote Annotations of the current user. [#1262](https://github.com/scalableminds/webknossos-libs/pull/1262)

### Fixed
- Fixed an issue with `RemoteDataset.explore_and_add_remote()` where including a remote dataset failed. [#1261](https://github.com/scalableminds/webknossos-libs/pull/1261)
- Fixed an issue with the Zarr array's shape when using `Dataset.from_images`. [#1267](https://github.com/scalableminds/webknossos-libs/pull/1267)



## [2.0.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v2.0.0) - 2025-03-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.10...v2.0.0)

### Breaking Changes
- Changed writing behavior. There is a new argument `allow_resize` for `MagView.write`, which defaults to `False`. If set to `True`, the bounding box of the underlying `Layer` will be resized to fit the to-be-written data. That largely mirrors the previous behavior. However, it is not safe for concurrent operations, so it is disabled by default. It is recommended to set the `Layer.bounding_box` to the desired size before writing. Additionally, by default, writes need to be aligned with the underlying shard grid to guard against concurrency issues and avoid performance footguns. There is a new argument `allow_unaligned`, which defaults to `False`. If set to `True`, the check for shard alignment is skipped.
- Deprecated `chunks_per_shard` arguments in favor of `shard_shape`, which equals to `shard_shape = chunk_shape * chunks_per_shard`. The shard shape is more intuitive, because it directly defines the size of shards instead of being a factor of the chunk shape.
- Deprecated `dtype_per_layer` argument, because it promotes the use of uncommon dtypes and leads to confusion with the other `dtype_per_channel` argument. With this change only the use of `dtype_per_channel` is encouraged.
- Removed deprecated functions, properties and arguments:
  - Functions:
    - `open_annotation`, use `Annotation.load()` instead
    - `Dataset.get_color_layer`, use `Dataset.get_color_layers()` instead
    - `Dataset.get_segmentation_layer`, use `Dataset.get_segmentation_layers()` instead
    - `Dataset.create`, use `Dataset.__init__` instead
    - `Dataset.get_or_create`, use `Dataset.__init__` with `exist_ok=True` instead
    - `Layer.get_best_mag`, use `Layer.get_finest_mag` instead
    - `View.read_bbox`, use `read` with `relative_bounding_box` or `absolute_bounding_box` instead
    - `View.__enter__` and `View.__exit__`, context managers are not needed anymore
    - `open_nml`, use `Skeleton.load()` instead
    - `Group.add_graph`, use `Group.add_tree` instead
    - `Group.get_max_graph_id`, use `Group.get_max_tree_id` instead
    - `Group.flattened_graphs`, use `Group.flattened_trees` instead
    - `Group.get_graph_by_id`, use `Group.get_tree_by_id` instead
    - `Skeleton.from_path`, use `Skeleton.load()` instead
    - `Skeleton.write`, use `Skeleton.save()` instead
  - Properties:
    - `Annotation.username`, use `Annotation.owner_name` instead
    - `Annotation.scale`, use `Annotation.voxel_size` instead
    - `Annotation.user_id`, use `Annotation.owner_id` instead
    - `ArrayInfo.shard_size`, use `ArrayInfo.shard_shape` instead
    - `Dataset.scale`, use `Dataset.voxel_size` instead
    - `MagView.global_offset`, always `(0, 0, 0, ...)`
    - `MagView.size`, use `mag_view.bounding_box.in_mag(mag_view.mag).bottomright`
    - `MagViewProperties.resolution`, use `MagViewProperties.mag` instead
    - `LayerProperties.resolutions`, use `LayerProperties.mags` instead
    - `View.header`, use `View.info` instead
    - `View.global_offset`, use `view.bounding_box.in_mag(view.mag).topleft` instead
    - `View.size`, use `view.bounding_box.in_mag(view.mag).size` instead
    - `Group.graphs`, use `Group.trees`
    - `Skeleton.scale`, use `Skeleton.voxel_size` instead
  - Arguments:
    - `annotation_type` in `Annotation.download`, not needed anymore
    - `annotation_type` in `Annotation.open_as_remote_dataset`, not needed anymore
    - `size` in `BufferedSliceReader.__init__`, use `relative_bounding_box` or `absolute_bounding_box` instead
    - `offset` in `BufferedSliceReader.__init__`, use `relative_bounding_box` or `absolute_bounding_box` instead
    - `offset` in `BufferedSliceWriter.__init__`, use `relative_bounding_box` or `absolute_bounding_box` instead
    - `json_update_allowed` in `BufferedSliceWriter.__init__`, not supported anymore
    - `offset` in `BufferedSliceWriter.reset_offset`, use `relative_offset` or `absolute_offset` instead
    - `scale` in `Dataset.__init__`, use `voxel_size` or `voxel_size_with_unit` instead
    - `dtype` in `Dataset.add_layer`, use `dtype_per_channel` instead
    - `dtype` in `Dataset.get_or_add_layer`, use `dtype_per_channel` instead
    - `chunk_size` in `Dataset.add_layer_from_images`, use `chunk_shape` instead
    - `chunk_size` in `Dataset.copy_dataset`, use `chunk_shape` instead
    - `block_len` in `Dataset.copy_dataset`, use `chunk_shape` instead
    - `file_len` in `Dataset.copy_dataset`, use `chunks_per_shard` instead
    - `args` in `Dataset.copy_dataset`, use `executor` instead
    - `chunk_size` in `Layer.add_mag`, use `chunk_shape` instead
    - `block_len` in `Layer.add_mag`, use `chunk_shape` instead
    - `file_len` in `Layer.add_mag`, use `chunks_per_shard` instead
    - `chunk_size` in `Layer.get_or_add_mag`, use `chunk_shape` instead
    - `block_len` in `Layer.get_or_add_mag`, use `chunk_shape` instead
    - `file_len` in `Layer.get_or_add_mag`, use `chunks_per_shard` instead
    - `args` in `Layer.downsample`, use `executor` instead
    - `args` in `Layer.downsample_mag`, use `executor` instead
    - `args` in `Layer.redownsample`, use `executor` instead
    - `args` in `Layer.downsample_mag_list`, use `executor` instead
    - `args` in `Layer.downsample_mag_list`, use `executor` instead
    - `buffer_edge_len` in `Layer.upsample`, use `buffer_shape` instead
    - `args` in `Layer.upsample`, use `executor` instead
    - `min_mag` in `Layer.upsample`, use `finest_mag` instead
    - `offset` in `MagView.write`, use `relative_offset`, `absolute_offset`, `relative_bounding_box`, or `absolute_bounding_box` instead
    - `json_update_allowed` in `MagView.write`, use `allow_resize` instead
    - `args` in `MagView.compress`, use `executor` instead
    - `offset` in `View.write`, use `relative_offset`, `absolute_offset`, `relative_bounding_box`, or `absolute_bounding_box` instead
    - `json_update_allowed` in `View.write`, not supported anymore
    - `offset` in `View.read`, use `relative_offset`, `absolute_offset`, `relative_bounding_box`, or `absolute_bounding_box` instead
    - `offset` in `View.get_view`, use `relative_offset`, `absolute_offset`, `relative_bounding_box`, or `absolute_bounding_box` instead
    - `offset` in `View.get_buffered_slice_writer`, use `relative_offset`, `absolute_offset`, `relative_bounding_box`, or `absolute_bounding_box` instead
    - `offset` in `View.get_buffered_slice_reader`, use `relative_bounding_box`, or `absolute_bounding_box` instead
    - `size` in `View.get_buffered_slice_reader`, use `relative_bounding_box`, or `absolute_bounding_box` instead
    - `chunk_size` in `View.for_each_chunk`, use `chunk_shape` instead
    - `source_chunk_size` in `View.for_zipped_chunks`, use `source_chunk_shape` instead
    - `target_chunk_size` in `View.for_zipped_chunks`, use `target_chunk_shape` instead
    - `args` in `View.content_is_equal`, use `executor` instead
  - Classes:
    - `Graph`, use `Tree` instead
- Changed defaults:
  - `exist_ok` in `Dataset.__init__` is now `False`
  - `compress` in `Dataset.from_images` is now `True`
  - `compress` in `Dataset.add_layer_from_images` is now `True`
  - `DEFAULT_DATA_FORMAT` is now `Zarr3`
  - `compress` in `Layer.add_mag` is now `True`
  - `compress` in `Layer.upsample` is now `True`
  - `buffer_size` in `View.get_buffered_slice_reader` is now computed from the shard shape
  - `buffer_size` in `View.get_buffered_slice_writer` is now computed from the shard shape
- Moved from positional argument to keyword-only argument:
  - `json_update_allowed` in `MagView.write`
  - `organization_id`, `sharing_token`, `webknossos_url`, `bbox`, `layers`, `mags`, `path`, `exist_ok` in `Dataset.download`
  - `layers_to_link`, `jobs` in `Dataset.upload`
  - `dtype_per_layer`, `dtype_per_channel`, `num_channels`, `data_format`, `bounding_box` in `Dataset.add_layer`
  - `dtype_per_layer`, `dtype_per_channel`, `num_channels`, `data_format` in `Dataset.get_or_add_layer`
  - `data_format`, `mag`, `chunk_shape`, `chunks_per_shard`, `shard_shape`, `compress` in `Dataset.add_layer_from_images`
  - `chunk_shape`, `shard_shape`, `chunks_per_shard`, `data_format`, `compress`, `executor` in `Dataset.add_copy_layer`
  - `organization_id`, `tags`, `name`, `folder_id` in `Dataset.get_remote_datasets`
  - `make_relative` in `Dataset.add_symlink_layer`
  - `name`, `make_relative`, `layers_to_ignore` in `Dataset.shallow_copy_dataset`
  - `executor` in `Dataset.compress`
  - `sampling_mode`, `coarsest_mag`, `executor` in `Dataset.downsample`
  - `voxel_size`, `chunk_shape`, `shard_shape`, `chunks_per_shard`, `data_format`, `compress`, `executor`, `voxel_size_with_unit` in `Dataset.copy_dataset`
  - `chunk_shape`, `shard_shape`, `chunks_per_shard`, `compress` in `Layer.add_mag`
  - `chunk_shape`, `shard_shape`, `chunks_per_shard`, `compress` in `Layer.get_or_add_mag`
  - `extend_layer_bounding_box`, `chunk_shape`, `shard_shape`, `chunks_per_shard`, `compress`, `executor` in `Layer.add_copy_mag`
  - `make_relative`, `extend_layer_bounding_box` in `Layer.add_symlink_mag`
  - `extend_layer_bounding_box` in `Layer.add_remote_mag`
  - `extend_layer_bounding_box` in `Layer.add_fs_copy_mag`
  - `move`, `extend_layer_bounding_box` in `Layer.add_mag_from_zarrarray`
  - `from_mag`, `coarsest_mag`, `interpolation_mode`, `compress`, `sampling_mode`, `align_with_other_layers`, `buffer_shape`, `force_sampling_scheme`, `allow_overwrite`, `only_setup_mags`, `executor` in `Layer.downsample`
  - `interpolation_mode`, `compress`, `buffer_shape`, `allow_overwrite`, `only_setup_mag`, `executor` in `Layer.downsample_mag`
  - `interpolation_mode`, `compress`, `buffer_shape`, `executor` in `Layer.redownsample`
  - `interpolation_mode`, `compress`, `buffer_shape`, `allow_overwrite`, `only_setup_mags`, `executor` in `Layer.downsample_mag_list`
  - `finest_mag`, `compress`, `sampling_mode`, `align_with_other_layers`, `buffer_shape`, `executor` in `Layer.upsample`
  - `chunk_shape`, `executor` in `SegmentationLayer.refresh_largest_segment_id`
  - `chunk_shape`, `shard_shape`, `chunks_per_shard`, `compression_mode`, `path` in `MagView.create`
  - `target_path`, `executor` in `MagView.compress`
- Added arguments:
  - `allow_resize` in `MagView.write` with default `False`
  - `allow_unaligned` in `MagView.write` with default `False`
  - `shard_shape` in `Dataset.from_images`
  - `shard_shape` in `Dataset.add_layer_from_images`
  - `shard_shape` in `Dataset.copy_dataset`
- Newly deprecated arguments:
  - `chunks_per_shard` in `Dataset.from_images`, use `shard_shape` instead
  - `dtype_per_layer` in `Dataset.add_layer`, use `dtype_per_channel` instead
  - `dtype_per_layer` in `Dataset.get_or_add_layer`, use `dtype_per_channel` instead
  - `chunks_per_shard` in `Dataset.add_layer_from_images`, use `shard_shape` instead
  - `chunks_per_shard` in `Dataset.copy_dataset`, use `shard_shape` instead
  - `dtype_per_layer` in `Layer.__init__`, use `dtype_per_channel` instead
  - `chunks_per_shard` in `Layer.add_mag`, use `shard_shape` instead
  - `chunks_per_shard` in `Layer.get_or_add_mag`, use `shard_shape` instead
  - `chunks_per_shard` in `Layer.add_copy_mag`, use `shard_shape` instead
  - `chunks_per_shard` in `MagView.create`, use `shard_shape` instead
- Newly deprecated properties:
  - `Layer.dtype_per_layer`


### Added
- Added the `webknossos copy-dataset` CLI command. [#1259](https://github.com/scalableminds/webknossos-libs/pull/1259)
- Added `Dataset.write_layer` method for writing entire layers in one go. [#1242](https://github.com/scalableminds/webknossos-libs/pull/1242)


## [0.16.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.10) - 2025-02-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.9...v0.16.10)


## [0.16.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.9) - 2025-02-24
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.8...v0.16.9)

### Fixed
- Fixed opening a renamed dataset via an annotation link. [#1256](https://github.com/scalableminds/webknossos-libs/pull/1256)



## [0.16.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.8) - 2025-02-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.7...v0.16.8)


## [0.16.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.7) - 2025-02-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.6...v0.16.7)

### Fixed
- Fixed a misleading error message when Dataset.open() can't find a valid dataset. [#1246](https://github.com/scalableminds/webknossos-libs/pull/1246)



## [0.16.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.6) - 2025-02-03
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.5...v0.16.6)


## [0.16.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.5) - 2025-01-30
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.4...v0.16.5)

### Added
- Added support for python 3.13. [#1240](https://github.com/scalableminds/webknossos-libs/pull/1240)

### Changed
- When iterating over `Tree.nodes(data=True)` the nodes data dict was empty. To enable easier access to the data stored in each Node the properties of a Node are included in its data dict now. [#1241](https://github.com/scalableminds/webknossos-libs/pull/1241)
- `Dataset.open_remote()` adds another method to disambiguate dataset_name and organization_id. [#1247](https://github.com/scalableminds/webknossos-libs/pull/1247)

### Fixed
- Fixed a bug with loading metadata lists. [#1247](https://github.com/scalableminds/webknossos-libs/pull/1247)


## [0.16.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.4) - 2025-01-23
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.3...v0.16.4)

### Added
- Added `list_bounding_boxes()` for Zarr-based datasets. [#1238](https://github.com/scalableminds/webknossos-libs/pull/1238)


## [0.16.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.3) - 2025-01-21
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.2...v0.16.3)

### Breaking Changes
- `RemoteDataset.display_name` is deprecated. To change the name of a dataset use the `name` property instead.
- `Dataset.get_remote_datasets()` returns a mapping. The keys of this mapping changed from datasets name to datasets id.
- `Task.create()` needs a `dataset_id` now instead of a `dataset_name`. Alternatively a `RemoteDataset` object can be used. The `dataset_name` is marked as deprecated. As `dataset_name` is an optional argument now its position has changed, this is important if `create()` is called only with positional arguments.
- When uploading an Annotation the organization_id is necessary now. The organization_id might be stored in the Annotation object or it is inferred from the current webknossos_context. [#1155](https://github.com/scalableminds/webknossos-libs/pull/1155)

### Added
- `Dataset` method `get_remote_datasets()` accepts `name` and `folder_id` as arguments now to filter remote datasets.
- `RemoteDataset` got an additional property: `created`.
- `Annotation` got an additional property: `dataset_id`.
- `Dataset.trigger_dataset_import()` was added to refresh the datastore to register a newly added dataset. [#1236](https://github.com/scalableminds/webknossos-libs/pull/1236)

### Changed
- Updated to WEBKNOSSOS API version 9. This includes support for the new url structure for datasets and the usage of `dataset_id`. [#1231](https://github.com/scalableminds/webknossos-libs/pull/1231)

### Fixed
- Fixed Mag setup for non-public datasets. [#1222](https://github.com/scalableminds/webknossos-libs/pull/1222)
- Fixed an issue when shallow copying datasets with a remote mag. [#1224](https://github.com/scalableminds/webknossos-libs/pull/1224)


## [0.16.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.2) - 2024-12-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.1...v0.16.2)

### Breaking Changes
- `MagView.get_zarr_array` now returns a `tensorstore` array instead of a `zarr-python` array. [#1174](https://github.com/scalableminds/webknossos-libs/pull/1174)

### Changed
- Updated to WEBKNOSSOS API version 8. [#1185](https://github.com/scalableminds/webknossos-libs/pull/1185)
- Using tensorstore for reading and writing zarr 2 and 3 arrays. Removed `zarrita` and `zarr` dependency. [#1174](https://github.com/scalableminds/webknossos-libs/pull/1174)


## [0.16.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.1) - 2024-12-05
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.16.0...v0.16.1)

### Added
- Added .nrrd and .nhdr to supported suffixes. [#1228](https://github.com/scalableminds/webknossos-libs/pull/1228)
- Added more docstrings for many public classes and methods. [#1225](https://github.com/scalableminds/webknossos-libs/pull/1225)

### Changed
- Removes vcr-py from developer dependencies for testing and adds proxay for recording and replaying API requests. [#1198](https://github.com/scalableminds/webknossos-libs/pull/1198)
- Removed the CZI installation extra from `pip install webknossos[all]` by default. Users need to manually install it with `pip install --extra-index-url https://pypi.scm.io/simple/ webknossos[czi]`. [#1219](https://github.com/scalableminds/webknossos-libs/pull/1219)
- Refactored the PimsTiffReader to read the data directly from the tiff file without creating a memmap-able copy first. This greatly reduces the time and storage requirements for converting large tiff files. [#1212](https://github.com/scalableminds/webknossos-libs/pull/1212)

### Fixed
- Fixed an issue where adding existing trees to an annotation fails. [#1201](https://github.com/scalableminds/webknossos-libs/pull/1201)
- Fixed unpickling of the SSL_Context to allow for a second or third pickling. [#1223](https://github.com/scalableminds/webknossos-libs/pull/1223)
- Fixed offset error in upsample_cube job [#1209](https://github.com/scalableminds/webknossos-libs/pull/1209)


## [0.16.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.16.0) - 2024-11-27
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.11...v0.16.0)


## [0.15.11](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.11) - 2024-11-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.10...v0.15.11)

### Fixed
- Fixed pickling issue that has been introduced in 0.15.9. [#1218](https://github.com/scalableminds/webknossos-libs/pull/1218)


## [0.15.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.10) - 2024-11-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.9...v0.15.10)

### Fixed
- Fixed pickling issue that has been introduced in 0.15.9. [#1218](https://github.com/scalableminds/webknossos-libs/pull/1218)


## [0.15.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.9) - 2024-11-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.8...v0.15.9)

### Changed
Removed the CZI installation extra from `pip install webknossos[all]` by default. Users need to manually install it with `pip install --extra-index-url https://pypi.scm.io/simple/ webknossos[czi]`. [#1219](https://github.com/scalableminds/webknossos-libs/pull/1219)


## [0.15.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.8) - 2024-11-15
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.7...v0.15.8)

### Changed
- Fixed SSL certificate verification for remote datasets by adding CA certificates using `certifi`. [#1211](https://github.com/scalableminds/webknossos-libs/pull/1211)


## [0.15.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.7) - 2024-10-25
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.6...v0.15.7)

### Added
- Added `--coarsest-mag` argument to the `webknossos downsample` command. [#1203](https://github.com/scalableminds/webknossos-libs/pull/1203)

### Fixed
- Fixed an issue with merging annotations with compressed fallback layers.
- Fixed an issue where adding a Zarr array with other axes than `cxyz` leads to an error. [#1204](https://github.com/scalableminds/webknossos-libs/pull/1204)



## [0.15.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.6) - 2024-10-16
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.5...v0.15.6)

### Added
- Added `add_mag_from_zarrarray` to `Layer` class, to add existing Zarr arrays as a mag of a layer. [#1151](https://github.com/scalableminds/webknossos-libs/pull/1151)

### Changed
- Replaced the Python package manager `poetry` with `uv`. [#1199](https://github.com/scalableminds/webknossos-libs/pull/1199)


## [0.15.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.5) - 2024-09-26
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.4...v0.15.5)

### Added
- Webknossos API functions were added: `Team.get_list()`, `Team.add("new_name")`, `User.assign_team_roles("teamName", isTeamManager: True)` and `RemoteDataset.explore_and_add_remote()` are available now. [#1196](https://github.com/scalableminds/webknossos-libs/pull/1196)


## [0.15.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.4) - 2024-09-23
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.3...v0.15.4)

### Added
- Enable metadata access for remote datasets. [#1163](https://github.com/scalableminds/webknossos-libs/pull/1163)


## [0.15.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.3) - 2024-09-11
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.2...v0.15.3)

### Breaking Changes
- Conversion of images with 4 channels creates a dataset with four layers instead of a dataset with one RGB layer. [#1192](https://github.com/scalableminds/webknossos-libs/pull/1192)

### Changed
- Updated tifffile dependency to v2024.8.30. [#1190](https://github.com/scalableminds/webknossos-libs/pull/1190)


## [0.15.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.2) - 2024-09-05
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.1...v0.15.2)

### Changed
- Updated and clarified documentation for nd_bounding_box intersected_with method

### Fixed
- Fixed an issue with cattrs v24.1.0. [#1184](https://github.com/scalableminds/webknossos-libs/pull/1184)



## [0.15.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.1) - 2024-08-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.15.0...v0.15.1)

### Changed
- Updates zarrita to 0.2.7. [#1169](https://github.com/scalableminds/webknossos-libs/pull/1169)


## [0.15.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.15.0) - 2024-08-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.26...v0.15.0)

### Breaking Changes
- Python version 3.8 is no longer officially supported. [#1068](https://github.com/scalableminds/webknossos-libs/pull/1068)

### Added
- Added example for scaling a skeleton. [#1147](https://github.com/scalableminds/webknossos-libs/pull/1147)

### Changed
- Added options `--layer-name` and `--mag` for compress command of the CLI. [#1141](https://github.com/scalableminds/webknossos-libs/pull/1141)
- Added options `--chunk-shape` and `--chunks-per-shard` for convert command of the CLI. [#1150](https://github.com/scalableminds/webknossos-libs/pull/1150)
- The `from_images` method of the `Dataset` supports directories and single files as `input_path` now. [#1152](https://github.com/scalableminds/webknossos-libs/pull/1152)
- Added support for python version 3.12. [#1068](https://github.com/scalableminds/webknossos-libs/pull/1068)
- The number of pixel limit for JPG conversion is disabled now. [#1154](https://github.com/scalableminds/webknossos-libs/pull/1154)
- Added option `--batch-size` to the convert command of the CLI. [#1158](https://github.com/scalableminds/webknossos-libs/pull/1158)

### Fixed
- Fixed issue with webknossos URL and context URL being considered different when opening a remote dataset due to trailing slashes. [#1137](https://github.com/scalableminds/webknossos-libs/pull/1137)
- Fix an issue where the remote folder was not found when the folder path query includes a trailing slash. [#1164](https://github.com/scalableminds/webknossos-libs/pull/1164)



## [0.14.26](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.26) - 2024-07-22
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.25...v0.14.26)

### Fixed
- Add a converter to the VoxelSize field `factor`, to ensure it is a tuple.



## [0.14.25](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.25) - 2024-07-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.24...v0.14.25)

### Added
- Added support for new voxel size that stores unit and updated to WEBKNOSSOS API version 7. [#1136](https://github.com/scalableminds/webknossos-libs/pull/1136)


## [0.14.24](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.24) - 2024-07-09
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.23...v0.14.24)

### Added
- Added an implementation of padded_with_margins for NDBoundingBox class. [#1120](https://github.com/scalableminds/webknossos-libs/pull/1120)
- Added a new method add_nx_graphs to skeleton.py which supports to add nx.Graphs to the Skeleton object. [#1130](https://github.com/scalableminds/webknossos-libs/pull/1130)

### Changed
- Removed additional logging messages during image conversion. [#1124](https://github.com/scalableminds/webknossos-libs/pull/1124)

### Fixed
- Fixed an issue where cube jobs upsampling, downsampling and compress failed when performed on more than 3 dimensions. [#1095](https://github.com/scalableminds/webknossos-libs/pull/1095)
- Fixed an issue where webknossos libs crash when installed with minimal dependencies. [#1104](https://github.com/scalableminds/webknossos-libs/pull/1104)



## [0.14.23](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.23) - 2024-06-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.22...v0.14.23)

### Breaking Changes
- Preferring a custom tiff reader over the default PIMS reader to convert tiff files. This change enables the recognition of axis information and the support of tifffiles with more than 3 dimensions. However, it also leads to changed behavior when converting tiff files. Tiffs with axes other than c, x, y, and z, with a shape bigger than 1, are no longer supported for conversion to WKW. Please convert these files to Zarr or Zarr3 Datasets instead. [#1043](https://github.com/scalableminds/webknossos-libs/pull/1043)

### Added
- Added a pixel level heuristic for distinguishing color and segmentation layers when importing image data with the `from_images` or `add_layer_from_images` method. [#1007](https://github.com/scalableminds/webknossos-libs/pull/1007)
- Added .ims as supported suffix. [#1085](https://github.com/scalableminds/webknossos-libs/pull/1085)
- Added suffixes supported by bioformats for Zeiss CZI, Leica LOF, Zeiss LSM (laser scanning microscope), Zeiss LSM (Laser Scanning Microscope) 510/710, Leica XLEF and Zeiss AxioVision ZVI (Zeiss Vision Image). [#1086](https://github.com/scalableminds/webknossos-libs/pull/1086)
- Added support for setting a default ID mapping for segmentation layers. [#1118](https://github.com/scalableminds/webknossos-libs/pull/1118)

### Changed
- Moved functional parts of merge volume annotation CLI to Dataset and Annotation classes. [#1055](https://github.com/scalableminds/webknossos-libs/pull/1055)
- Set a new max value for test_align_with_mag_against_numpy_implementation to avoid failures due to high numbers. [#1082](https://github.com/scalableminds/webknossos-libs/pull/1082)
- Updated dependabot.yml [#1087](https://github.com/scalableminds/webknossos-libs/pull/1087)
- Make lookup for supported suffixes case-insensitive. [#1100](https://github.com/scalableminds/webknossos-libs/pull/1100)

### Fixed
- Fixed an issue with downloading annotations through the Command Line Interface. [#1083](https://github.com/scalableminds/webknossos-libs/pull/1083)



## [0.14.22](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.22) - 2024-05-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.21...v0.14.22)

### Fixed
- Performing `webknossos upload` on a windows machine led to loss of directory structure due to backslashes in the relative paths. This was fixed by [#1067](https://github.com/scalableminds/webknossos-libs/pull/1067)



## [0.14.21](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.21) - 2024-05-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.20...v0.14.21)

### Changed
- Added `layer_name` as optional argument to `Dataset.from_images` method. If the created dataset contains only a single layer, `layer_name` is used, otherwise the given `layer_name` is a common prefix for all layers. [#1054](https://github.com/scalableminds/webknossos-libs/pull/1054)
- The context variable of View.get_buffered_slice_writer() is a BufferedSliceWriter now instead of a Generator. Interaction with the SliceWriter does not change, but updating the offset after first initialization is possible now. [#1052](https://github.com/scalableminds/webknossos-libs/pull/1052)


## [0.14.20](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.20) - 2024-04-23
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.19...v0.14.20)

### Changed
- Updated ruff to v0.4.0 [#1047](https://github.com/scalableminds/webknossos-libs/pull/1047)
- Added NIfTI suffix .nii to list of supported bioformats suffixes. [#1048](https://github.com/scalableminds/webknossos-libs/pull/1048)


## [0.14.19](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.19) - 2024-04-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.18...v0.14.19)

### Changed
- Removed special CLI command for cubing Nifti files. Use regular conversion command instead. Further, moved Python dependencies for examples and dev dependencies into optional groups which are not installed by default. Install with `poetry install --with dev --with examples`. [#1024](https://github.com/scalableminds/webknossos-libs/pull/1024)


## [0.14.18](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.18) - 2024-04-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.17...v0.14.18)

### Fixed
- Fixed a bug, where using an unaligned topleft value for `add_layer_from_images` leads to corrupted data. [#1036](https://github.com/scalableminds/webknossos-libs/pull/1036)



## [0.14.17](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.17) - 2024-04-10
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.16...v0.14.17)

### Changed
- The characters `@` and `$` are allowed within layer names now. [#1034](https://github.com/scalableminds/webknossos-libs/pull/1034)


## [0.14.16](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.16) - 2024-04-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.15...v0.14.16)

### Added
- Add CLI tool for offline merging of zip annotations with fallback datasets. [#996](https://github.com/scalableminds/webknossos-libs/pull/996)
- Added support for converting new file formats such as DICOM, using the bioformats reader. [#1014](https://github.com/scalableminds/webknossos-libs/pull/1014)

### Changed
- The rules for naming the layers have been tightened to match the allowed layer names on webknossos. [#1016](https://github.com/scalableminds/webknossos-libs/pull/1016)
- Replaced PyLint linter + black formatter with Ruff for development. [#1013](https://github.com/scalableminds/webknossos-libs/pull/1013)
- The remote operations now use the WEBKNOSSOS API version 6. [#1018](https://github.com/scalableminds/webknossos-libs/pull/1018)
- The conversion of 4D Tiff files to a Zarr3 Dataset is possible. NDBoundingBoxes and VecInt classes are introduced to support working with more than 3 dimensions. [#966](https://github.com/scalableminds/webknossos-libs/pull/966)


## [0.14.15](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.15) - 2024-02-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.14...v0.14.15)


## [0.14.14](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.14) - 2024-01-12
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.13...v0.14.14)

### Added
- Added a method to the Datasets class that calculates a dataset's bounding box covering all layers. [#975](https://github.com/scalableminds/webknossos-libs/pull/975)


## [0.14.13](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.13) - 2024-01-02
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.12...v0.14.13)

### Fixed

- Fixed a bug in reading project info from webknossos using the api client for non-admins. [#972](https://github.com/scalableminds/webknossos-libs/pull/972)



## [0.14.12](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.12) - 2023-12-19
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.11...v0.14.12)

### Fixed
- Fixes that the buffered slice writer could overwrite data when writing less slices than buffer_size at an offset that is not aligned. [#973](https://github.com/scalableminds/webknossos-libs/pull/973)


## [0.14.11](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.11) - 2023-12-06
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.10...v0.14.11)


## [0.14.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.10) - 2023-12-04
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.9...v0.14.10)

### Fixed

- Fixed a bug in reading project info from webknossos using the api client. [#970](https://github.com/scalableminds/webknossos-libs/pull/970)



## [0.14.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.9) - 2023-11-29
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.8...v0.14.9)


## [0.14.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.8) - 2023-11-28
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.7...v0.14.8)


## [0.14.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.7) - 2023-11-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.6...v0.14.7)


## [0.14.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.6) - 2023-11-17
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.5...v0.14.6)


## [0.14.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.5) - 2023-11-08
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.4...v0.14.5)

### Changed
- Performance improvements for reading from and writing to sharded zarr3 datasets, also speeding up the automated tests [#963](https://github.com/scalableminds/webknossos-libs/pull/963)


## [0.14.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.4) - 2023-11-07
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.3...v0.14.4)

### Added
- The `DEFAULT_DATA_FORMAT` and `DEFAULT_CHUNKS_PER_SHARD` can now be set with the env variables `WK_DEFAULT_DATA_FORMAT` and `WK_DEFAULT_CHUNKS_PER_SHARD`
- A `Vec3Int` can now be initialized with a string containing an int or a tuple.

### Changed
- Upgrades mypy to 1.6. [#956](https://github.com/scalableminds/webknossos-libs/pull/956)
- Refactored the WEBKNOSSOS API client to no longer use generated client code. [#948](https://github.com/scalableminds/webknossos-libs/pull/948)



## [0.14.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.3) - 2023-10-19
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.2...v0.14.3)

### Fixed
- Fixes bug in FSStore creation when using local paths for zarr data format. [#955](https://github.com/scalableminds/webknossos-libs/pull/955)



## [0.14.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.2) - 2023-10-18
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.1...v0.14.2)


## [0.14.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.1) - 2023-10-13
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.0...v0.14.1)
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.14.0...HEAD)

### Added

- Adds support for Zarr3-based volume annotations as introduced in [webknossos#7288](https://github.com/scalableminds/webknossos/pull/7288). [#952](https://github.com/scalableminds/webknossos-libs/pull/952)

### Changed

- The `WK_USE_ZARRITA` env variable is no longer required. [`zarrita`](https://github.com/scalableminds/zarrita) is always installed and now the default for Zarr and Zarr3 datasets. [#950](https://github.com/scalableminds/webknossos-libs/issues/950)
- Updates various dependencies. [#943](https://github.com/scalableminds/webknossos-libs/pull/943)


## [0.14.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.14.0) - 2023-10-11

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.7...v0.14.0)

### Breaking Changes

- `wait_and_ensure_success` from `webknossos.utils` now requires an `executor` argument. [#943](https://github.com/scalableminds/webknossos-libs/pull/943)

### Changed

- Updates various dependencies. [#943](https://github.com/scalableminds/webknossos-libs/pull/943)

## [0.13.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.7) - 2023-10-07

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.6...v0.13.7)

### Fixed

- Fixed a bug in writing compressed data. [#942](https://github.com/scalableminds/webknossos-libs/pull/942)

## [0.13.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.6) - 2023-08-17

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.5...v0.13.6)

## [0.13.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.5) - 2023-08-15

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.4...v0.13.5)

### Added

- Added `task_type` property to `Task` class. [#938](https://github.com/scalableminds/webknossos-libs/pull/938)

### Fixed

- Fixed a bug where parallel access to the properties json leads to an JsonDecodeError in the webknossos CLI [#919](https://github.com/scalableminds/webknossos-libs/issues/919)

## [0.13.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.4) - 2023-08-14

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.3...v0.13.4)

### Breaking Changes

- Task/Project management: `open` tasks have been renamed to `pending`. Use `Task.status.pending_instance_count` instead of `Task.status.open_instance_count`. [#930](https://github.com/scalableminds/webknossos-libs/pull/930)

### Fixed

- Fixed an infinite loop in the mag calculation during anisotropic downsampling in situations where the target mag cannot possibly be reached while adhering to the anisotropic downsampling scheme. [#934](https://github.com/scalableminds/webknossos-libs/pull/934)

## [0.13.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.3) - 2023-08-08

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.2...v0.13.3)

### Added

- `View` has a `map_chunk` method now to run a function on each chunk and collect the results in a list.

### Changed

- As WEBKNOSSOS does not require the largest segment id. It is also not mandatory in the WEBKNOSSOS libs anymore. [#917](https://github.com/scalableminds/webknossos-libs/issues/917) The method `SegmentationLayer.refresh_largest_segment_id` was added to lookup the highest value in segmentation data and set `largest_segment_id` accordingly.
- The `convert` command of the cli now has a `--category` flag, to select the LayerCategoryType.

## [0.13.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.2) - 2023-07-26

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.1...v0.13.2)

### Changed

- The `convert` command of the cli now has a `--category` flag, to select the LayerCategoryType.

## [0.13.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.1) - 2023-07-17

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.13.0...v0.13.1)

### Changed

- The conversion folder structures to layer names does not allow slashes in the layer name anymore. [#918](https://github.com/scalableminds/webknossos-libs/issues/918)

### Fixed

- Fixed a bug where compression in add_layer_from_images uses too much memory [#900](https://github.com/scalableminds/webknossos-libs/issues/900)

## [0.13.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.13.0) - 2023-06-21

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.6...v0.13.0)

### Added

- Added `duration_in_seconds` and `modified` to `AnnotationInfo`. [#914](https://github.com/scalableminds/webknossos-libs/pull/914)
- Added [`zarrita`](https://github.com/scalableminds/zarrita) storage backend for arrays. zarrita supports Zarr v2 and v3 including sharding. To activate zarrita, the environment variable `WK_USE_ZARRITA` must be set. [#912](https://github.com/scalableminds/webknossos-libs/pull/912)
- Added a `Zarr3` data format which supports sharding. [#912](https://github.com/scalableminds/webknossos-libs/pull/912)

### Changed

- Integrated the `wkcuber` CLI tool into `webknossos` package. [#903](https://github.com/scalableminds/webknossos-libs/pull/903)
  - To get an overview of all webknossos subcommands type `webknossos --help`. If the usage of a single subcommand is of interest type `webknossos <subcommand> --help`
  - These commands were changed:
    - `python -m wkcuber`, `python -m wkcuber.convert_image_stack_to_wkw` -> `webknossos convert`
    - `python -m wkcuber.export_wkw_as_tiff` -> `webknossos export-wkw-as-tiff`
    - `python -m wkcuber.convert_knossos` -> `webknossos convert-knossos`
    - `python -m wkcuber.convert_raw` -> `webknossos convert-raw`
    - `python -m wkcuber.downsampling` -> `webknossos downsample`
    - `python -m wkcuber.compress` -> `webknossos compress`
    - `python -m wkcuber.check_equality` -> `webknossos check-equality`
  - There is one new command:
    - `webknossos upload` to upload a dataset to a WEBKNOSSOS server
  - These commands have been removed:
    - `python -m wkcuber.cubing`
    - `python -m wkcuber.tile_cubing`
    - `python -m wkcuber.metadata`
    - `python -m wkcuber.recubing`

### Fixed

- Fixed a bug where upsampling of a layer would fail, if the layer had a bounding box that doesn't align with the from_mag mag. [#915](https://github.com/scalableminds/webknossos-libs/pull/915)

## [0.12.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.6) - 2023-06-09

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.5...v0.12.6)

### Changed

- Upgrades `wkw`. [#911](https://github.com/scalableminds/webknossos-libs/pull/911)

## [0.12.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.5) - 2023-06-01

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.4...v0.12.5)

### Added

- Added support for Python 3.11. [#843](https://github.com/scalableminds/webknossos-libs/pull/843)

## [0.12.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.4) - 2023-05-25

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.3...v0.12.4)

### Added

- `Group.add_tree` now also accepts a tree object as a first parameter (instead of only a string). [#891](https://github.com/scalableminds/webknossos-libs/pull/891)
- `Group.remove_tree_by_id` was added. [#891](https://github.com/scalableminds/webknossos-libs/pull/891)

### Changed

- Upgrades `black`, `mypy`, `pylint`, `pytest`. [#873](https://github.com/scalableminds/webknossos-libs/pull/873)

### Fixed

- Fixed poetry build backend for new versions of Poetry. [#899](https://github.com/scalableminds/webknossos-libs/pull/899)
- Added axis_order fields for Zarr data format. [#902](https://github.com/scalableminds/webknossos-libs/issues/902)

## [0.12.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.3) - 2023-02-22

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.2...v0.12.3)

### Added

- Added support to import ImageJ Hyperstack tiff files via `Dataset.from_images` and `dataset.add_layer_from_images`. [#877](https://github.com/scalableminds/webknossos-libs/pull/877)

### Changed

- `Dataset.from_images` and `dataset.add_layer_from_images` now automatically convert big endian dtypes to their little endian counterparts by default. [#877](https://github.com/scalableminds/webknossos-libs/pull/877)

### Fixed

- Fixed reading czi files with non-zero axis offsets. [#876](https://github.com/scalableminds/webknossos-libs/pull/876)

## [0.12.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.2) - 2023-02-20

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.1...v0.12.2)
[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.1...HEAD)

### Added

- Added `RemoteFolder` for assigning remote datasets to a WEBKNOSSOS folder. [#868](https://github.com/scalableminds/webknossos-libs/pull/868)

## [0.12.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.1) - 2023-02-16

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.12.0...v0.12.1)

### Added

- Added `read_only` parameter for `annotation.temporary_volume_layer_copy`. [#866](https://github.com/scalableminds/webknossos-libs/pull/866)

### Changed

- in Dataset.layer_from_images, layer names generated from multiple input image channels no longer contain equal signs, yielding better url safety. [#867](https://github.com/scalableminds/webknossos-libs/pull/867)

### Fixed

- Fixed a bug where some czi, dm3, dm4 images could not be converted to wkw due to a too-strict check. [#865](https://github.com/scalableminds/webknossos-libs/pull/865)
- Enforce `read_only` property of datasets also for down- and upsampling. [#866](https://github.com/scalableminds/webknossos-libs/pull/866)

## [0.12.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.12.0) - 2023-02-10

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.11.4...v0.12.0)

### Breaking Changes

- Dropped support for Python 3.7. [#833](https://github.com/scalableminds/webknossos-libs/pull/833)

### Added

- Added support for Python 3.10. [#833](https://github.com/scalableminds/webknossos-libs/pull/833)

## [0.11.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.11.4) - 2023-02-09

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.11.3...v0.11.4)

## [0.11.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.11.3) - 2023-02-06

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.11.2...v0.11.3)

## [0.11.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.11.2) - 2023-01-18

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.11.1...v0.11.2)

### Fixed

- Fixed a bug, where the image order could be randomized when passing a directory path to `Dataset.add_layer_from_images`. [#854](https://github.com/scalableminds/webknossos-libs/pull/854)

## [0.11.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.11.1) - 2023-01-05

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.11.0...v0.11.1)

### Added

- `Dataset.from_images` and `dataset.add_layer_from_images` have new features: [#842](https://github.com/scalableminds/webknossos-libs/pull/842)
  - `dm3` and `dm4` datasets can be read without bioformats now.
  - It's possible to completely disable the bioformats adapter by setting `use_bioformats` to False.
  - Lists of images can now be handled with other readers, before only images supported by skimage worked in lists.

## [0.11.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.11.0) - 2022-12-09

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.27...v0.11.0)

### Breaking Changes

- Removed the `id` attribute of the `BoundingBox` class, also from the constructor. [#836](https://github.com/scalableminds/webknossos-libs/pull/836)

### Fixed

- Fixed bounding box serialization in NMLs, so that bounding boxes which are uploaded via annotations are now recognized properly by webKnossos. [#836](https://github.com/scalableminds/webknossos-libs/pull/836)
- Bounding boxes keep their name, color and visibility when transformed via methods, such as `bbox.padded_with_margins()`. [#836](https://github.com/scalableminds/webknossos-libs/pull/836)

## [0.10.27](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.27) - 2022-12-07

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.26...v0.10.27)

### Added

- Short links, such as `https://webknossos.org/links/93zLg9U9vJ3c_UWp`, are now supported for dataset and annotation urls in `download` and `open_remote` methods. [#837](https://github.com/scalableminds/webknossos-libs/pull/837)

## [0.10.26](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.26) - 2022-12-05

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.25...v0.10.26)

### Changed

- `Dataset.from_images` and `dataset.add_layer_from_images` now try to import the images via the [bioformats](https://www.openmicroscopy.org/bio-formats) after all other options as well. [#829](https://github.com/scalableminds/webknossos-libs/pull/829)

### Fixed

- `dataset.add_layer_from_images` can now handle paths to folders which only contain a single image. [#829](https://github.com/scalableminds/webknossos-libs/pull/829)

## [0.10.25](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.25) - 2022-11-29

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.24...v0.10.25)

### Breaking Changes

- `Dataset.from_images` now adds a layer per timepoint and per channel (if the data doesn't have 1 or 3 channels). [#822](https://github.com/scalableminds/webknossos-libs/pull/822)

### Added

- Added python-native CZI support for `Dataset.from_images` or `dataset.add_layer_from_images`, without using bioformats. [#822](https://github.com/scalableminds/webknossos-libs/pull/822)
- `dataset.add_layer_from_images` can add a layer per timepoint and per channel when passing `allow_multiple_layers=True`. [#822](https://github.com/scalableminds/webknossos-libs/pull/822)

## [0.10.24](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.24) - 2022-11-09

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.23...v0.10.24)

### Changed

- Updated cattrs dependency to 22.2.0. [#819](https://github.com/scalableminds/webknossos-libs/pull/819)

## [0.10.23](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.23) - 2022-11-01

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.22...v0.10.23)

### Breaking Changes

- `ds.add_layer_from_images`: Turned some arguments into keyword-only arguments, only affecting positional arguments after the first 8 arguments. [#818](https://github.com/scalableminds/webknossos-libs/pull/818)

### Added

- `ds.add_layer_from_images`: added topleft and dtype kw-only arguments. [#818](https://github.com/scalableminds/webknossos-libs/pull/818)

## [0.10.22](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.22) - 2022-10-27

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.21...v0.10.22)

### Fixed

- Fixed a bug where some image sequences could not be read in layer_from_images. [#817](https://github.com/scalableminds/webknossos-libs/pull/817)

## [0.10.21](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.21) - 2022-10-26

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.20...v0.10.21)

## [0.10.20](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.20) - 2022-10-20

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.19...v0.10.20)

### Changed

- Make volume locations optional, allowing to parse segment information in future NML-only annotations. [#814](https://github.com/scalableminds/webknossos-libs/pull/814)

### Fixed

- `annotation.temporary_volume_layer_copy()` works also with empty volume annotations. [#814](https://github.com/scalableminds/webknossos-libs/pull/814)

## [0.10.19](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.19) - 2022-10-18

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.18...v0.10.19)

### Breaking Changes

- The `executor` argument can now be passed to the following methods,
  `args` is deprecated now for those [#805](https://github.com/scalableminds/webknossos-libs/pull/805):
  - `dataset.copy_dataset(…)`
  - `layer.upsample(…)`
  - `layer.downsample(…)`
  - `layer.downsample_mag(…)`
  - `layer.downsample_mag_list(…)`
  - `layer.redownsample(…)`
  - `mag_view.compress(…)`
  - `view.content_is_equal(…)`

### Added

- Added `Dataset.from_images`, which converts images to a Dataset, possibly consisting of multiple layers. [#808](https://github.com/scalableminds/webknossos-libs/pull/808
- Added `Annotation.open_as_remote_dataset(…)`, which is a shorthand for `Annotation.download(...).get_remote_annotation_dataset()`.
  [#811](https://github.com/scalableminds/webknossos-libs/pull/811)
- `skeleton.save()` now also accepts paths with a `.zip` suffix. [#811](https://github.com/scalableminds/webknossos-libs/pull/811)
- Added `annotation.get_volume_layer_segments()` to interact with information from the `Segments` tab in annotations. This method returns a dict from segment ids to an object containing optional segment `name`, `color` and `anchor_position`. [#812](https://github.com/scalableminds/webknossos-libs/pull/812)
- Added convenience methods `Dataset.compress` and `Dataset.downsample` for compressing and downsampling all layers and mags in a dataset. [#813](https://github.com/scalableminds/webknossos-libs/pull/813)
- Added examples for downloading segment masks from webKnossos and cubing & uploading tiff stacks. [#813](https://github.com/scalableminds/webknossos-libs/pull/813)

## [0.10.18](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.18) - 2022-09-29

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.17...v0.10.18)

### Added

- `Annotation.download()` now accepts the keyword-only argument `skip_volume_data`, which can be set to `True` to omit downloading volume data. [#806](https://github.com/scalableminds/webknossos-libs/pull/806)

## [0.10.17](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.17) - 2022-09-26

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.16...v0.10.17)

### Added

- Added `annotation.get_remote_annotation_dataset()` to get a streamed annotation dataset, which also reflects fallback layers or applied mappings. [#794](https://github.com/scalableminds/webknossos-libs/pull/794)
- Added direct access to an underlying Zarr array with the `MagView.get_zarr_array()` method. [#792](https://github.com/scalableminds/webknossos-libs/pull/792)

## [0.10.16](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.16) - 2022-09-13

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.14...v0.10.16)

### Added

- Added direct access to an underlying Zarr array with the `MagView.get_zarr_array()` method. [#792](https://github.com/scalableminds/webknossos-libs/pull/792)

### Changed

- Upgraded `zarr` and `numcodecs`. [#798](https://github.com/scalableminds/webknossos-libs/pull/798)

## [0.10.14](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.14) - 2022-08-30

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.13...v0.10.14)

### Changed

- `dataset.add_copy_layer()` and `layer.add_copy_mag()` now read and write the image data, not copying files. This allows to stream data from remote datasets. To continue using the filesystem copy mechanism, please use `dataset.add_fs_copy_layer()` or `layer.add_fs_copy_mag()`. [#790](https://github.com/scalableminds/webknossos-libs/pull/790)

## [0.10.13](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.13) - 2022-08-22

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.12...v0.10.13)

### Breaking Changes

- Renamed `chunk_size` arguments to `chunk_shape`. `chunk_size` is still available as keyword-only argument, but deprecated. [#706](https://github.com/scalableminds/webknossos-libs/pull/706)

### Changed

- The largest_segment_id is optional now. [#786](https://github.com/scalableminds/webknossos-libs/pull/786)

## [0.10.12](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.12) - 2022-08-15

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.11...v0.10.12)

### Fixed

- Fixed `task.get_project()`. [#785](https://github.com/scalableminds/webknossos-libs/pull/785)

## [0.10.11](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.11) - 2022-08-03

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.10...v0.10.11)

## [0.10.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.10) - 2022-07-26

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.9...v0.10.10)

## [0.10.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.9) - 2022-07-22

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.8...v0.10.9)

## [0.10.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.8) - 2022-07-15

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.7...v0.10.8)

## [0.10.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.7) - 2022-07-14

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.6...v0.10.7)

### Breaking Changes

- The `Annotation` constructor takes the `owner_name` argument instead of `username`. This is only important when using keyword arguments. The `username` attributes are still available as a proxy for the `owner_name` attribute, but deprecated. [#760](https://github.com/scalableminds/webknossos-libs/pull/760)
- `user_id` on `AnnotationInfo` objects is deprecated, please use `owner_id` instead. [#760](https://github.com/scalableminds/webknossos-libs/pull/760)
- When self-hosting a webKnossos server, please note that a webknossos version >= `22.06.0` is required. [#760](https://github.com/scalableminds/webknossos-libs/pull/760) & [#764](https://github.com/scalableminds/webknossos-libs/pull/764)

### Added

- `Dataset.upload()` accepts `Layer` objects from a `RemoteDataset` in the `layers_to_link` argument list. Also, `LayerToLink` can consume those via `LayerToLink.from_remote_layer()`. [#761](https://github.com/scalableminds/webknossos-libs/pull/761)
- `Task.create()` accepts a `RemoteDataset` for the `dataset_name` argument. [#761](https://github.com/scalableminds/webknossos-libs/pull/761)
- Added `annotation.get_remote_base_dataset()` returning a `RemoteDataset`. [#761](https://github.com/scalableminds/webknossos-libs/pull/761)
- Added `Team.get_by_name()`. [#763](https://github.com/scalableminds/webknossos-libs/pull/763)
- Added `Dataset.get_remote_datasets()`. [#763](https://github.com/scalableminds/webknossos-libs/pull/763)

### Changed

- If a token is requested from the user on the commandline, it is now stored in the current context. Before, it was discarded. [#761](https://github.com/scalableminds/webknossos-libs/pull/761)
- `Annotation.download()` does not need the `annotation_type` anymore, and the type can also be omitted from passed URLs. [#764](https://github.com/scalableminds/webknossos-libs/pull/764)
- `Dataset.add_layer_from_images` allows smaller batch sizes for uncompressed writes. [#766](https://github.com/scalableminds/webknossos-libs/pull/766)
- `Dataset.add_layer_from_images` uses multiprocessing by default. [#766](https://github.com/scalableminds/webknossos-libs/pull/766)

### Fixed

- Fixed the bounding box inferral for volume annotation layers that were not saved in Mag(1). [#765](https://github.com/scalableminds/webknossos-libs/pull/765)

## [0.10.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.6) - 2022-06-27

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.5...v0.10.6)

## [0.10.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.5) - 2022-06-15

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.4...v0.10.5)

## [0.10.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.4) - 2022-06-15

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.3...v0.10.4)

### Breaking Changes

- Added an `align_with_other_layers` parameter to `Layer.downsample` & `layer.upsample`. When set to true (default), the magnifications of the existing dataset are used as guidance for downsampling/upsampling. Instead of passing a boolean, one can also pass another dataset that should be used as guidance. [#730](https://github.com/scalableminds/webknossos-libs/pull/730)
- Changed the name of `max_mag` in `Layer.downsample` to `coarsest_mag`. [#730](https://github.com/scalableminds/webknossos-libs/pull/730)

### Added

- Added `Dataset.add_layer_from_images()` to convert image stacks to wkw or zarr Dataset.
  This needs pims and possibly more packages, which can be installed using extras, e.g. "webknossos[all]".
  [#741](https://github.com/scalableminds/webknossos-libs/pull/741)

### Changed

- The `Layer.downsample` and `Layer.upsample` function now automatically downsample according to magnifications already existing in the dataset. This behaviour can be turned off by setting the new parameter `align_with_other_layers` to `False`. [#730](https://github.com/scalableminds/webknossos-libs/pull/730)
- `View.get_buffered_slice_reader()` and `View.get_buffered_slice_writer()` don't log anything by default now.
  To get the previous logging, please invoke them with `logging=True`.
  [#741](https://github.com/scalableminds/webknossos-libs/pull/741)

## [0.10.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.3) - 2022-06-03

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.2...v0.10.3)

### Added

- Added export of [OME-NGFF v0.4 metadata](https://ngff.openmicroscopy.org/0.4/) for all `Dataset`s that have a Zarr layer [#737](https://github.com/scalableminds/webknossos-libs/pull/737)

## [0.10.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.2) - 2022-05-20

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.1...v0.10.2)

### Changed

- Added Python 3.9 support to wk-libs [#716](https://github.com/scalableminds/webknossos-libs/pull/716)

### Fixed

- URLs for the webknossos-context (e.g. in the `WK_URL` env var or via `webknossos_context(url=…)`) may now contain `/` in the end and are sanitized. Before, requests would fail if the URL contained a final `/`. [#733](https://github.com/scalableminds/webknossos-libs/pull/733)

## [0.10.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.1) - 2022-05-10

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.10.0...v0.10.1)

## [0.10.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.10.0) - 2022-05-09

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.24...v0.10.0)

### Breaking Changes

- `Dataset.upload()` now returns a `RemoteDataset` instead instead of the URL string. You can get the URL via `remote_ds.url`. [#723](https://github.com/scalableminds/webknossos-libs/pull/723)
- `User.teams` now is a tuple instead of a list. [#723](https://github.com/scalableminds/webknossos-libs/pull/723)
- The deprecated `download_dataset` function now requires the `organization_id` argument. [#723](https://github.com/scalableminds/webknossos-libs/pull/723)

### Added

- Added `Dataset.open_remote()`, which returns an object of the new `RemoteDataset`. [#723](https://github.com/scalableminds/webknossos-libs/pull/723)
  This can
  - give the webknossos URL for the dataset as `remote_ds.url`,
  - read image data via the webknossos zarr interface, using the inherited `Dataset` methods, and
  - read and change the following dataset metadata as properties: `display_name`, `description`, `tags`, `is_public`, `sharing_token`, `allowed_teams`.
- `Team` instances also contain the `organization_id`. [#723](https://github.com/scalableminds/webknossos-libs/pull/723)

## [0.9.24](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.24) - 2022-05-03

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.23...v0.9.24)

### Fixed

- Fixed upsampling with constant z in certain anisotropic cases. [#720](https://github.com/scalableminds/webknossos-libs/pull/720)

## [0.9.23](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.23) - 2022-05-03

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.22...v0.9.23)

## [0.9.22](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.22) - 2022-05-02

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.21...v0.9.22)

### Breaking Changes

- Renamed some entities to comply with the [webKnossos terminology](https://docs.webknossos.org/webknossos/terminology.html). [#704](https://github.com/scalableminds/webknossos-libs/pull/704):
  - The `Graph` class changed to `Tree`, also related methods and attributes are renamed now, e.g. `add_graph` is now `add_tree`.
    All previous entities are still available, but deprecated.
  - `scale` has changed to `voxel_size` for datasets, skeletons and annotations.
    Changes in `Dataset` are backwards-compatible, but `scale` is deprecated.
    For `Annotation` and `Skeletons` the initializer only supports `voxel_size`, the `scale` attribute is deprecated
  - `get_best_mag` is deprecated, please use `get_finest_mag` instead
  - In `layer.upscale`, `min_mag` is deprecated in favor of `finest_mag`

### Fixed

- Correctly maintain default_view_configuration property when downloading a dataset. [#677](https://github.com/scalableminds/webknossos-libs/pull/677)

## [0.9.21](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.21) - 2022-04-20

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.20...v0.9.21)

## [0.9.20](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.20) - 2022-04-20

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.19...v0.9.20)

### Fixed

- Fixed a bug where the server’s error message during dataset upload was not displayed to the user. [#702](https://github.com/scalableminds/webknossos-libs/pull/702)

## [0.9.19](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.19) - 2022-04-11

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.18...v0.9.19)

## [0.9.18](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.18) - 2022-04-06

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.17...v0.9.18)

## [0.9.17](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.17) - 2022-04-05

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.16...v0.9.17)

## [0.9.16](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.16) - 2022-03-31

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.15...v0.9.16)

## [0.9.15](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.15) - 2022-03-31

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.14...v0.9.15)

### Added

- Added cloud storage support for the `Dataset` classes, by using `UPath` from [universal_pathlib](https://github.com/fsspec/universal_pathlib) and [fsspec](https://github.com/fsspec/fsspec). Create remote datasets like this `Dataset(UPath("s3://bucket/path/to/dataset", key="...", secret="..."), scale=(11, 11, 24))`. Datasets on cloud storage only work with [Zarr](https://zarr.dev/)-based layers. [#649](https://github.com/scalableminds/webknossos-libs/pull/649)

## [0.9.14](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.14) - 2022-03-24

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.13...v0.9.14)

### Breaking Changes

- `Dataset.download`: The argument `dataset_name` was renamed to `dataset_name_or_url`. [#660](https://github.com/scalableminds/webknossos-libs/pull/660)

### Added

- `Dataset.download` now also accepts a URL, as well as a `sharing_token`, which can also be part of the URL. [#660](https://github.com/scalableminds/webknossos-libs/pull/660)

## [0.9.13](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.13) - 2022-03-24

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.12...v0.9.13)

### Breaking Changes

- Consistently rename `organization_name` parameters to `organization_id` (except in deprecated `webknossos.client.download_dataset`). [#639](https://github.com/scalableminds/webknossos-libs/pull/639)

### Changed

- `MagView.compress` now skips in-place compression of already compressed mags. [#667](https://github.com/scalableminds/webknossos-libs/pull/667)
- Replaced uses of `pathlib.Path` with `UPath` from [universal_pathlib](https://github.com/fsspec/universal_pathlib). Since `UPath` is compatible with `pathlib.Path`, changes in user code are not necessary. [#649](https://github.com/scalableminds/webknossos-libs/pull/649)

### Fixed

- Fixed compression of downsampled mags for layers with arbitrary and potentially mag-unaligned bounding boxes. [#667](https://github.com/scalableminds/webknossos-libs/pull/667)

## [0.9.12](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.12) - 2022-03-18

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.11...v0.9.12)

### Breaking Changes

- The annotation class now exposes `BoundingBox` objects instead of tuples. [#646](https://github.com/scalableminds/webknossos-libs/pull/646)

### Added

- Added `groups` and `graphs` property to skeleton.Group to access immediate child groups/graphs. [#645](https://github.com/scalableminds/webknossos-libs/pull/645)
- The `BoundingBox` class now supports the following additional properties: `id`, `name`, `is_visible` and `color`. [#646](https://github.com/scalableminds/webknossos-libs/pull/646)
- Added support for [Zarr](https://zarr.dev/) arrays in the `Dataset` classes. Users can set the `data_format` of layers to `zarr` to use Zarr for storing data. [#627](https://github.com/scalableminds/webknossos-libs/pull/627)
  The current implementation has some limitations, e.g.:
  - Only one type of compression (Blosc+Zstd) is implemented.
  - Sharding is not available in Zarr, yet. Please use `chunks_per_shard = (1, 1, 1)`.
  - Only local filesystem-based arrays are supported.
    There are changes to the `datasource-properties.json` for Zarr layers compared to WKW layers:
  - `dataFormat` needs to be changed to `zarr`.
  - The list of mags is called `mags`, instead of `wkwResolutions`.
  - Each mag is represented by an object with a single attribute `mag`, e.g. `{ "mag": [1, 1, 1] }`.

### Changed

- Dataset: `block_len` and `file_len` attributes are now deprecated, but still available for backwards compatibility. Use `chunk_size` and `chunks_per_shard` instead. These new attributes are `Vec3Int`, so they can be set non-uniformly. However, WKW-backed layers still require uniform `chunk_size` and `chunks_per_shard`. [#627](https://github.com/scalableminds/webknossos-libs/pull/627)

### Fixed

- Fixed crash during downsampling and compression of segmentation layers. [#657](https://github.com/scalableminds/webknossos-libs/pull/657)

## [0.9.11](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.11) - 2022-03-16

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.10...v0.9.11)

## [0.9.10](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.10) - 2022-03-15

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.9...v0.9.10)

### Changed

- Annotation: `Annotation.temporary_volume_layer_copy` now uses the NML-provided `scale`. [#644](https://github.com/scalableminds/webknossos-libs/pull/644)
- Dataset: Moved the deprecation warning from `get_color_layers()` to the actually deprecated method `get_color_layer()`.
  [#635](https://github.com/scalableminds/webknossos-libs/pull/635)
- Inconsistent writes to datasets properties (e.g., caused due to multiprocessing) are detected automatically. The warning can be escalated to an exception with `warnings.filterwarnings("error", module="webknossos", message=r"\[WARNING\]")`. [#633](https://github.com/scalableminds/webknossos-libs/pull/633)
- Changed the `position` of a `skeleton.Node` to use `Vec3Int` instead of `(Float, Float, Float)`, because webKnossos stores node positions as integers. [#645](https://github.com/scalableminds/webknossos-libs/pull/645)

### Fixed

- Tests: The `./test.sh` script works on macOS again and doesn't throw Network Errors anymore. However the introduced fix could lead to slightly different behaviour on macOS tests vs CI tests, when UNIX socket communication is involved. [#618](https://github.com/scalableminds/webknossos-libs/pull/618)

## [0.9.9](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.9) - 2022-03-03

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.8...v0.9.9)

### Breaking Changes

- Changed the interface and behavior of `Annotation`s and `Skeleton`s, as well as nml-parsing related code.
  [#602](https://github.com/scalableminds/webknossos-libs/pull/602)
  - `webknossos.skeleton.nml` is not exposed anymore. The previous functionality may be found in
    `webknossos._nml` and `webknossos/annotation/_nml_conversion.py ` if needed, but please not that
    this is not part of the public API and may change at any time. Please use the respective logic on the
    `Annotation` class instead.
  - The `name` attribute on the `Skeleton` class changed to `dataset_name`.
  - The deprecated `Skeleton.offset` attribute is removed.
  - The following attributes are removed from the `Skeleton` class, instead they are part of the
    `Annotation` class now: `time`, `edit_position`, `edit_rotation`, `zoom_level`, `task_bounding_box`,
    `user_bounding_boxes`.
  - The following `Annotation` methods were renamed and their arguments changed slightly:
    - `save_volume_annotation` ➜ `export_volume_layer_to_dataset`
    - `temporary_volume_annotation_layer_copy` ➜ `temporary_volume_layer_copy`

### Added

- Added new features to the `Annotation` and `Skeleton` classes. [#602](https://github.com/scalableminds/webknossos-libs/pull/602)
  - The `Skeleton` class has new attributes `description` and `organization_id`.
  - The `Annotation` class has new attributes `username` and `annotation_id`, as well as the following
    attributes that are proxies for the skeleton attributes: `dataset_name`, `scale`, `organization_id`, `description`
  - `Annotation`s can now be initialized from their attributes and an optional skeleton.
  - New methods on `Annotation`: `upload`, `add_volume_layer`, `delete_volume_layer`
  - `Annotation.load()` and `annotation.save()` also works with `.nml` files.
- Added `MagView.get_views_on_disk()` as a shortcut to turning `get_bounding_boxes_on_disk` into views.
  [#621](https://github.com/scalableminds/webknossos-libs/pull/621)

### Fixed

- Fixed the download of skeleton-only annotations. [#602](https://github.com/scalableminds/webknossos-libs/pull/602)

## [0.9.8](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.8) - 2022-02-28

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.7...v0.9.8)

### Added

- Added `allow_overwrite` parameter to `Layer.downsample()`. [#614](https://github.com/scalableminds/webknossos-libs/pull/614)

## [0.9.7](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.7) - 2022-02-28

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.6...v0.9.7)

### Added

- Added `only_setup_mag` parameter to downsample-related methods in `Layer`. This parameter allows creating output magnifications before parallelizing downsampling invocations to avoid outdated writes to datasource-properties.json. [#610](https://github.com/scalableminds/webknossos-libs/pull/610)
- Added `Task.create()` method to create tasks by providing a dataset name, location, and rotation. [#605](https://github.com/scalableminds/webknossos-libs/pull/605)

## [0.9.6](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.6) - 2022-02-15

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.5...v0.9.6)

### Added

- Added `apply_merger_mode.py` example. [#592](https://github.com/scalableminds/webknossos-libs/pull/592)
- Added support for reading from multiple volume layers in annotations. If an annotation contains multiple volume layers, the layer name has to be provided when reading from a volume layer in an annotation (in `Annotation.save_volume_annotation()` and `Annotation.temporary_volume_annotation_layer_copy()`). Also, added the method `Annotation.get_volume_layer_names()` to see available volume layers. [#588](https://github.com/scalableminds/webknossos-libs/pull/588)

### Changed

- Dataset writes in higher mags do not increase the bounding box if the written data fits in the rounded up box. [#595](https://github.com/scalableminds/webknossos-libs/pull/595)

### Fixed

- Dataset down- & upload: [#595](https://github.com/scalableminds/webknossos-libs/pull/595)
  - Fixed download of higher mags.
  - Bounding box after download is set correctly (was inflated before when downloading higher mags).
  - The returned URL for uploads is corrected, this did not respect `new_dataset_name` before.

## [0.9.5](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.5) - 2022-02-10

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.4...v0.9.5)

### Fixed

- Skeleton: Fixed a bug when comparing `Graph` instances, this fixes failing loads which had the error message `Can only compare wk.Graph to another wk.Graph.` before. [#593](https://github.com/scalableminds/webknossos-libs/pull/593)

## [0.9.4](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.4) - 2022-02-09

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.3...v0.9.4)

### Added

- Added AnnotationInfo, Project and Task classes for handling annotation information and annotation project administration. [#574](https://github.com/scalableminds/webknossos-libs/pull/574)

### Changed

- Lifted the restriction that `BoundingBox` cannot have a negative topleft (introduced in v0.9.0). Also, negative size dimensions are flipped, so that the topleft <= bottomright,
  e.g. `BoundingBox((10, 10, 10), (-5, 5, 5))` -> `BoundingBox((5, 10, 10), (5, 5, 5))`. [#589](https://github.com/scalableminds/webknossos-libs/pull/589)

## [0.9.3](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.3) - 2022-02-07

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.2...v0.9.3)

### Fixed

- `dataset.upload(layers_to_link=…)`: Fixed a bug where the upload did not complete if layers_to_link contained layers present in uploading dataset. [#584](https://github.com/scalableminds/webknossos-libs/pull/584)

## [0.9.2](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.2) - 2022-02-03

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.1...v0.9.2)

### Added

- A custom network request timeout can be set using `webknossos_context(…, timeout=300)` or `export WK_TIMEOUT="300"`. [#577](https://github.com/scalableminds/webknossos-libs/pull/577)

### Changed

- The default network request timeout changed from ½min to 30 min. [#577](https://github.com/scalableminds/webknossos-libs/pull/577)

## [0.9.1](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.1) - 2022-01-31

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.9.0...v0.9.1)

### Changed

- The signatures of `(Mag)View.for_each_chunk` and `(Mag)View.for_zipped_chunks` changed:
  - The previous argument `work_on_chunk` is now called `func_per_chunk`.
  - The various `chunk_size` arguments now have to be given in Mag(1). They now have default values.
- Deprecations in `(Mag)View.get_buffered_slice_reader/_writer` [#564](https://github.com/scalableminds/webknossos-libs/pull/564):
  - `(Mag)View.get_buffered_slice_reader`: using the parameters `offset` and `size` is deprecated.
    Please use the parameter relative_bounding_box or absolute_bounding_box (both in Mag(1)) instead.
    The old offset behavior was absolute for `MagView`s and relative for `View`s.
  - `(Mag)View.get_buffered_slice_writer`: using the parameter `offset` is deprecated.
    Please use the parameter relative_offset or absolute_offset (both in Mag(1)) instead.
    The old offset behavior was absolute for `MagView`s and relative for `View`s.

## [0.9.0](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.9.0) - 2022-01-19

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.31...v0.9.0)

### Breaking Changes

- Various changes in View & MagView signatures [#553](https://github.com/scalableminds/webknossos-libs/pull/553):
  - **Breaking Changes**:
    - `MagView.read`: if nothing is supplied and the layer does not start at (0, 0, 0),
      the default behaviour changes from starting at absolute (0, 0, 0) to the layer's bounding box
    - `MagView.write`: if no offset is supplied and the layer does not start at (0, 0, 0),
      the default behaviour changes from starting at absolute (0, 0, 0) to the layer's bounding box
    - `(Mag)View.get_view`: read_only is a keyword-only argument now
    - `MagView.get_bounding_boxes_on_disk()` now returns an iterator yielding bounding boxes in Mag(1)
    - `BoundingBox` cannot have negative topleft or size entries anymore (lifted in v0.9.4).
  - **Deprecations**
    The following usages are marked as deprecated with warnings and will be removed in future releases:
    - Using the `offset` parameter for `read`/`write`/`get_view` in MagView and View is deprecated.
      There are new counterparts `absolute_offset` and `relative_offset` which have to be specified in Mag(1),
      whereas `offset` previously was specified in the Mag of the respective View.
      Also, for `read`/`get_view` only using `size` is deprecated, since it used to refer to the size in the View's Mag.
      Instead, `size` should always be used together with `absolute_offset` or `relative_offset`. Then it is interpreted in Mag(1).
    - The (Mag)View attributes `view.global_offset` and `view.size` are deprecated now, which were in the Mag of the respective View.
      Please use `view.bounding_box` instead, which is in Mag(1).
    - `read_bbox` on the (Mag)View is deprecated as well, please use `read` with the `absolute_bounding_box`or `relative_bounding_box` parameter instead. You'll have to pass the bounding box in Mag(1) then.

### Added

- Added a check for dataset name availability before attempting to upload. [#555](https://github.com/scalableminds/webknossos-libs/pull/555)

### Fixed

- Fixed the dataset download of private datasets which need a token. [#562](https://github.com/scalableminds/webknossos-libs/pull/562)

## [0.8.31](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.8.31) - 2022-01-07

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.30...v0.8.31)

### Added

- Added `Annotation.save("file_name")` to save an annotation to a file and `Annotation.temporary_volume_annotation_layer_copy()` to read from the volume layer of an annotation as a WK dataset. [#528](https://github.com/scalableminds/webknossos-libs/pull/528)
- Added `layers_to_link` parameter to `Dataset.upload()` so that layers don't need to be uploaded again if they already exist in another dataset on webKnossos. [#544](https://github.com/scalableminds/webknossos-libs/pull/544)

## [0.8.30](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.8.30) - 2021-12-27

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.29...v0.8.30)

### Breaking Changes

- The BoundingBoxNamedTuple was removed. Use BoundingBox instead. [#526](https://github.com/scalableminds/webknossos-libs/pull/526)
- Some methods of creating, opening and saving have changed. The old methods are still available but deprecated. [The documentation gives a good overview](https://docs.webknossos.org/api/webknossos.html). Specifically, the changes are :
  - `Dataset.create()` → `Dataset()`
  - `Dataset.get_or_create()` → `Dataset(…, exist_ok=True)`
  - `Dataset()` → `Dataset.open()`
  - `download_dataset()` → `Dataset.download()`
  - `open_annotation()` → `Annotation.load()` for local files, `Annotation.download()` to download from webKnossos
  - `open_nml()` → `Skeleton.load()`
  - `Skeleton.from_path()` → `Skeleton.load()`
  - `Skeleton.write()` → `Skeleton.save()`
    The deprecated methods will be removed in future releases.
    [#520](https://github.com/scalableminds/webknossos-libs/pull/520)

### Changed

- The detailed output of e.g. downsampling was replaced with a progress bar. [#527](https://github.com/scalableminds/webknossos-libs/pull/527)
- Always use the sampling mode `CONSTANT_Z` when downsampling 2D data. [#516](https://github.com/scalableminds/webknossos-libs/pull/516)
- Make computation of `largestSegmentId` more efficient for volume annotations. [#531](https://github.com/scalableminds/webknossos-libs/pull/531)
- Consistently use resolved instead of absolute path if make_relative is False. [#536](https://github.com/scalableminds/webknossos-libs/pull/536)

## [0.8.29](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.8.29) - 2021-12-14

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.28...v0.8.29)

### Breaking Changes

- To download datasets, a recent webknossos server version is necessary (>= 21.12.0). webknossos.org is unaffected. [#510](https://github.com/scalableminds/webknossos-libs/pull/510)

## [0.8.28](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.8.28) - 2021-12-09

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.27...v0.8.28)

## [0.8.27](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.8.27) - 2021-12-09

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.25...v0.8.27)

## [v0.8.25](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.8.25) - 2021-12-07

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.24...v0.8.25)

### Added

- Added support to download datasets from external datastores, which is the case for webknossos.org. [#497](https://github.com/scalableminds/webknossos-libs/pull/497)

### Changed

- Adapt the dataset upload to new webKnossos api. [#484](https://github.com/scalableminds/webknossos-libs/pull/484)
- `get_segmentation_layer()` and `get_color_layer()` were deprecated and should not be used, anymore, as they will fail if no or more than one layer exists for each category. Instead, `get_segmentation_layers()` and `get_color_layers()` should be used (if desired in combination with `[0]` to get the old, error-prone behavior).
- Renamed the folder webknossos/script-collection to webknossos/script_collection to enable module imports. [#505](https://github.com/scalableminds/webknossos-libs/pull/505)

## [v0.8.24](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.8.24) - 2021-11-30

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.23...v0.8.24)

## [v0.8.23](https://github.com/scalableminds/webknossos-libs/releases/tag/v0.8.23) - 2021-11-29

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.22...v0.8.23)

### Breaking Changes

- `wk.Graph` now inherits from `networkx.Graph` directly. Therefore, the `nx_graph` attribute is removed. [#481](https://github.com/scalableminds/webknossos-libs/pull/481)
- The class `LayerCategories` was removed. `COLOR_TYPE` and `SEGMENTATION_TYPE` were renamed to `COLOR_CATEGORY` and `SEGMENTATION_CATEGORY` and can now be imported directly. The type of many parameters were changed from `str` to the literal `LayerCategoryType`. [#454](https://github.com/scalableminds/webknossos-libs/pull/454)

### Added

- Added `redownsample()` method to `Layer` to recompute existing downsampled magnifications. [#461](https://github.com/scalableminds/webknossos-libs/pull/461)
- Added `globalize_floodfill.py` script to globalize partially computed flood fill operations. [#461](https://github.com/scalableminds/webknossos-libs/pull/461)

### Changed

- Improved performance for calculations with `Vec3Int` and `BoundingBox`. [#461](https://github.com/scalableminds/webknossos-libs/pull/461)

### Fixed

- Resolve path when symlinking layer and make_relative is False (instead of only making it absolute). [#492](https://github.com/scalableminds/webknossos-libs/pull/492)

## [0.8.22](https://github.com/scalableminds/webknossos-cuber/releases/tag/v0.8.22) - 2021-11-01

[Commits](https://github.com/scalableminds/webknossos-cuber/compare/v0.8.21...v0.8.22)

### Breaking Changes

- Removed the `organization` parameter from the `webknossos_context` function. The organization will automatically be fetched using the token of the user. [#470](https://github.com/scalableminds/webknossos-libs/pull/470)

### Fixed

- Make Views picklable. We now ignore the file handle when we pickle Views. [#469](https://github.com/scalableminds/webknossos-libs/pull/469)

## [v0.8.19](https://github.com/scalableminds/webknossos-cuber/releases/tag/v0.8.19) - 2021-10-21

[Commits](https://github.com/scalableminds/webknossos-libs/compare/v0.8.18...v.8.19)

### Added

- Added a `User` class to the client that can be used to get meta-information of users or their logged time. The currently logged in user can be accessed, as well as all managed users. [#470](https://github.com/scalableminds/webknossos-libs/pull/470)

## [0.8.21](https://github.com/scalableminds/webknossos-cuber/releases/tag/v0.8.21) - 2021-10-28

[Commits](https://github.com/scalableminds/webknossos-cuber/compare/v0.8.20...v0.8.21)

### Changed

- Downgraded typing-extensions for better dependency compatibility [#472](https://github.com/scalableminds/webknossos-libs/pull/472)

## [0.8.20](https://github.com/scalableminds/webknossos-cuber/releases/tag/v0.8.20) - 2021-10-28

[Commits](https://github.com/scalableminds/webknossos-cuber/compare/v0.8.19...v0.8.20)

### Breaking Changes

- `BoundingBox.chunk()`'s 2nd parameter `chunk_border_alignments` now does not accept a list with a single `int` anymore. [#452](https://github.com/scalableminds/webknossos-libs/pull/452)

### Fixed

- Make Views picklable. We now ignore the file handle when we pickle Views. [#469](https://github.com/scalableminds/webknossos-libs/pull/469)

## [0.8.19](https://github.com/scalableminds/webknossos-cuber/releases/tag/v0.8.19) - 2021-10-21

[Commits](https://github.com/scalableminds/webknossos-cuber/compare/v0.8.18...v0.8.19)

### Breaking Changes

- `View`s now always open the `wkw.Dataset` lazily. All explicit calls to `View.open()` and `View.close()` must be removed. [#448](https://github.com/scalableminds/webknossos-libs/pull/448)
-

### Added

- Added a new Annotation class which includes skeletons as well as volume-annotations. [#452](https://github.com/scalableminds/webknossos-libs/pull/452)
- Added dataset down- and upload as well as annotation download, see the examples `learned_segmenter.py` and `upload_image_data.py`. [#452](https://github.com/scalableminds/webknossos-libs/pull/452)

## [0.8.18](https://github.com/scalableminds/webknossos-cuber/releases/tag/v0.8.18) - 2021-10-18

[Commits](https://github.com/scalableminds/webknossos-cuber/compare/v0.8.16...v0.8.18)

### Added

- The Dataset class now has a new method: add_shallow_copy. [#437](https://github.com/scalableminds/webknossos-libs/pull/437)

### Changed

- The `Vec3Int` constructor now asserts that its components are whole numbers also in numpy case. [#434](https://github.com/scalableminds/webknossos-libs/pull/434)
- Updated scikit-image dependency to 0.18.3. [#435](https://github.com/scalableminds/webknossos-libs/pull/435)
- `BoundingBox.contains` now also takes float points in numpy arrays. [#450](https://github.com/scalableminds/webknossos-libs/pull/450)

### Fixed

## [0.8.16](https://github.com/scalableminds/webknossos-cuber/releases/tag/v0.8.16) - 2021-09-22

[Commits](https://github.com/scalableminds/webknossos-cuber/compare/v0.8.15...v0.8.16)

### Breaking Changes

- Refactored the BufferedSliceWriter and added a BufferedSliceReader. [#425](https://github.com/scalableminds/webknossos-libs/pull/425)
  - BufferedSliceWriter
    - The data no longer gets transposed: previously the format of the slices was [y,x]; now it is [x,y]
    - The interface of the constructor was changed:
      - A `View` (or `MagView`) is now required as datasource
      - The parameter `dimension` can be used to specify the axis along the data is sliced
      - The offset is expected to be in the magnification of the view
    - This class is now supposed to be used within a context manager and the slices are written by sending them to the generator (see documentation of the class).
  - BufferedSliceReader
    - This class was added complementary to the BufferedSliceWriter
  - Added methods to get a BufferedSliceReader/BufferedSliceWriter from a View directly

### Added

### Changed

### Fixed

## [0.8.15](https://github.com/scalableminds/webknossos-cuber/releases/tag/v0.8.15) - 2021-09-22

[Commits](https://github.com/scalableminds/webknossos-cuber/compare/v0.8.13...v0.8.15)

### Breaking Changes

- Breaking changes were introduced for geometry classes in [#421](https://github.com/scalableminds/webknossos-libs/pull/421):

  - `BoundingBox`

    - is now immutable, use convenience methods, e.g. `bb.with_topleft((0,0,0))`
    - properties topleft and size are now Vec3Int instead of np.array, they are each immutable as well
    - all `to_`-conversions return a copy, some were renamed:
    - `to_array` → `to_list`
    - `as_np` → `to_np`
    - `as_wkw` → `to_wkw_dict`
    - `from_wkw` → `from_wkw_dict`
    - `as_config` → `to_config_dict`
    - `as_checkpoint_name` → `to_checkpoint_name`
    - `as_tuple6` → `to_tuple6`
    - `as_csv` → `to_csv`
    - `as_named_tuple` → `to_named_tuple`
    - `as_slices` → `to_slices`
    - `copy` → (gone, immutable)

  - `Mag`
    - is now immutable
    - `mag.mag` is now `mag._mag` (considered private, use to_list instead if you really need it as list)
    - all `to_`-conversions return a copy, some were renamed:
    - `to_array` → `to_list`
    - `scale_by` → (gone, immutable)
    - `divide_by` → (gone, immutable)
    - `as_np` → `to_np`

### Added

- An immutable Vec3Int class was introduced that holds three integers and provides a number of convenience methods and accessors. [#421](https://github.com/scalableminds/webknossos-libs/pull/421)

### Changed

- `BoundingBox` and `Mag` are now immutable attr classes containing `Vec3Int` values. See breaking changes above.

### Fixed

-

## [0.8.13](https://github.com/scalableminds/webknossos-cuber/releases/tag/v0.8.13) - 2021-09-22

[Commits](https://github.com/scalableminds/webknossos-cuber/compare/v0.8.12...v0.8.13)

This is the latest release at the time of creating this changelog.
