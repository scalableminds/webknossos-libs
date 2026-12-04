# Download Image Data in Blocks

When you read large parts of a remote dataset, the shape of your requests has a large effect on speed.

## Read chunk-aligned blocks

The data of each mag is stored in chunks, which are grouped into shards. A chunk is the smallest unit that can be read: reading a single voxel transfers its whole chunk. Every request therefore costs at least the chunks it touches, plus some overhead per request.

Reading one XY plane at a time is the most common mistake: with 32-voxel-deep chunks, each plane transfers 32 planes' worth of data, and the same chunks may be fetched again for each of the next 31 planes. Instead, read 3D blocks that:

* are a multiple of the chunk shape and start at chunk borders, so no chunk is read twice;
* lie within a single shard, so a request doesn't need to access several shards;
* still fit into your memory.

The chunk and shard shape of a mag are available via `mag_view.info.chunk_shape` and `mag_view.info.shard_shape`, in voxels of that mag.

## Example

This example derives a block shape from the chunk and shard shape and reads the mag block by block with [`View.for_each_chunk()`](../../api/webknossos/dataset/layer/view/view.md#webknossos.dataset.View.for_each_chunk). It starts the blocks at multiples of the block shape, so they line up with the storage layout. Pass an `executor` (e.g. from `cluster_tools.get_executor("multiprocessing")`) to read several blocks in parallel. To collect a result per block, use [`View.map_chunk()`](../../api/webknossos/dataset/layer/view/view.md#webknossos.dataset.View.map_chunk) instead.

```python
--8<--
webknossos/examples/download_in_blocks.py
--8<--
```

If you need the data slice by slice, e.g. to write an image sequence, the [BufferedSliceReader](../../api/webknossos/dataset/layer/view/view.md#webknossos.dataset.View.get_buffered_slice_reader) reads chunk-aligned blocks of slices for you and returns them one at a time. See [Download datasets as TIFF sequences](download_tiff_stack.md).

!!! note "Access mode"
    The example opens the dataset with the `PROXY_PATH` [access mode](remote_datasets.md#access-modes). By default, [`RemoteDataset.open()`](../../api/webknossos/dataset/remote_dataset.md#webknossos.dataset.RemoteDataset.open) uses `ZARR_STREAMING`, where the WEBKNOSSOS datastore decodes the stored data and re-serves it as small Zarr chunks. With `PROXY_PATH`, the datastore passes the stored chunks and shards through unchanged, which is often much faster for downloads. If your machine can reach the underlying storage itself, e.g. because you are using an enterprise WEBKNOSSOS instance running on-premise, `DIRECT_PATH` skips the datastore and is faster still. Annotations can only be read with `ZARR_STREAMING`.

