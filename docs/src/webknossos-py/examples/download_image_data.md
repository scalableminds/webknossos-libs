# Download Image Data

Downloads part of a [webknossos dataset](https://webknossos.org/datasets/scalable_minds/l4dense_motta_et_al_demo/view) from [webknossos.org](https://webknossos.org) using [`webknossos_context`](../../api/webknossos/client/context.md#webknossos.client.webknossos_context).

!!! tip "Downloading large amounts of data"
    `download()` stores the data as a local dataset. To process parts of a dataset directly instead, read it in 3D blocks that are aligned to the dataset's chunks and shards. [Download Image Data in Blocks](download_in_blocks.md) shows how to do this efficiently.

```python
--8<--
webknossos/examples/download_image_data.py
--8<--
```
