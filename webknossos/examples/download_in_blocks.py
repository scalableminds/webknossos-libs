import webknossos as wk

DATASET_NAME = "l4_sample"
LAYER_NAME = "color"
MAG = wk.Mag("4-4-1")


def process_block(args: tuple[wk.View, int]) -> None:
    block, _block_index = args
    data = block.read()  # shape: (channels, x, y, z)
    print(f"Read {block.bounding_box} with shape {data.shape}")
    # Process or save the block here, e.g. write its z-slices as images.


def main() -> None:
    dataset = wk.RemoteDataset.open(
        DATASET_NAME,
        organization_id="scalable_minds",
        webknossos_url="https://webknossos.org",
        # Usually much faster for downloads than ZARR_STREAMING
        access_mode=wk.RemoteAccessMode.PROXY_PATH,
    )
    mag_view = dataset.get_layer(LAYER_NAME).get_mag(MAG)

    # How the data is stored, in voxels of this mag
    chunk_shape = mag_view.info.chunk_shape
    shard_shape = mag_view.info.shard_shape
    print(f"Chunk shape: {chunk_shape}, shard shape: {shard_shape}")

    # Read a multiple of the chunk shape per request, but at most one shard.
    # Increase the factor if memory allows, e.g. to read a whole shard at once.
    block_shape = (chunk_shape * 8).pairmin(shard_shape)

    # Read only a part of the mag for this demo. Remove offset and size to read all.
    # Writable views only accept whole shards as blocks, so request a read-only one.
    view = mag_view.get_view(
        relative_offset=(0, 0, 0), size=(2048, 2048, 256), read_only=True
    )

    # `chunk_shape` is in mag-1 coordinates.
    # Pass an `executor` to read blocks in parallel.
    view.for_each_chunk(
        process_block,
        chunk_shape=block_shape * MAG.to_vec3_int(),
        progress_desc="Reading blocks",
    )


if __name__ == "__main__":
    main()
