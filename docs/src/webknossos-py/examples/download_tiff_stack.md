# Download datasets as TIFF sequences

This example [accesses a dataset on webKnososs](../../api/webknossos/dataset/remote_dataset.md#webknossos.dataset.RemoteDataset.open) and creates a TIFF sequences from the downloaded data. The [BufferedSliceReader](../../api/webknossos/dataset/layer/view/view.md#webknossos.dataset.View.get_buffered_slice_reader) is used to efficiently request sections from the remote data.

```python
--8<--
webknossos/examples/download_tiff_stack.py
--8<--
```

!!! tip "Accessing data directly instead of downloading it"
    To work with the data of a remote dataset directly instead of downloading it first, read it in 3D blocks that are aligned to the dataset's chunks and shards. [Download Image Data in Blocks](download_in_blocks.md) shows how to do this efficiently.
