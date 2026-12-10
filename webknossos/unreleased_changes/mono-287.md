### Fixed
- `Annotation.download_mesh` and `RemoteSegmentationLayer.download_mesh` no longer load the whole STL into memory before writing it to disk. Downloading a 300 MiB mesh now needs a few MiB of memory instead of about 680 MiB.
