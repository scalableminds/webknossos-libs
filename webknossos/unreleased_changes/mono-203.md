### Changed
- Writing to a Zarr or Zarr3 layer at the border of its bounding box no longer reads and rewrites the whole shard, if the write covers the part of the shard that lies inside the bounding box. For a 1024×512×512 uint32 write into a 1024³ shard, peak memory drops from +8.1 GiB to +1.05 GiB (+0.04 GiB with tensorstore 0.1.87 or newer, see below). Compressed WKW layers still rewrite the whole file.
- With tensorstore 0.1.87 or newer, writing to Zarr and Zarr3 layers no longer copies the data that is passed in. Writing a full 1024³ uint32 shard now needs +0.13 GiB instead of +4.15 GiB of peak memory, and a 1024×512×512 write at the border +0.04 GiB.
- tensorstore is no longer pinned to 0.1.76 on Windows, so Windows installations get the same memory savings.
