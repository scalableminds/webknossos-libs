import io
import sys
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from cluster_tools import get_executor
from upath import UPath

import webknossos as wk
from webknossos import Annotation, DataFormat, SegmentationLayer
from webknossos.annotation._nml_conversion import annotation_to_nml
from webknossos.annotation.segment_group import SegmentGroup
from webknossos.annotation.volume_layer import SegmentInformation, VolumeLayerEditMode
from webknossos.geometry import BoundingBox, Vec3Int

from .constants import TESTDATA_DIR, TESTOUTPUT_DIR


def test_annotation_from_wkw_zip_file() -> None:
    annotation = wk.Annotation.load(
        TESTDATA_DIR
        / "annotations"
        / "l4dense_motta_et_al_demo_v2__explorational__4a6356.zip"
    )

    assert annotation.dataset_name == "l4dense_motta_et_al_demo_v2"
    assert annotation.organization_id == "scalable_minds"
    assert annotation.dataset_id == "67b7c81b0100004d00f5ab31"
    assert annotation.owner_name == "Philipp Otto"
    assert annotation.annotation_id == "61c20205010000cc004a6356"
    assert "timestamp" in annotation.metadata
    assert len(list(annotation.get_volume_layer_names())) == 1
    assert len(list(annotation.skeleton.flattened_trees())) == 1

    annotation.save(TESTOUTPUT_DIR / "test_dummy.zip")
    copied_annotation = wk.Annotation.load(TESTOUTPUT_DIR / "test_dummy.zip")

    assert copied_annotation.dataset_name == "l4dense_motta_et_al_demo_v2"
    assert copied_annotation.organization_id == "scalable_minds"
    assert copied_annotation.dataset_id == "67b7c81b0100004d00f5ab31"
    assert copied_annotation.owner_name == "Philipp Otto"
    assert copied_annotation.annotation_id == "61c20205010000cc004a6356"
    assert "timestamp" in copied_annotation.metadata
    assert len(list(copied_annotation.get_volume_layer_names())) == 1
    assert len(list(copied_annotation.skeleton.flattened_trees())) == 1

    copied_annotation.add_volume_layer(
        name="new_volume_layer",
        dtype=np.uint32,
    )
    assert len(list(copied_annotation.get_volume_layer_names())) == 2
    copied_annotation.delete_volume_layer(volume_layer_name="new_volume_layer")
    assert len(list(copied_annotation.get_volume_layer_names())) == 1

    with annotation.temporary_volume_layer_copy() as volume_layer:
        input_annotation_mag = volume_layer.get_finest_mag()
        voxel_id = input_annotation_mag.read(
            absolute_offset=Vec3Int(2830, 4356, 1792), size=Vec3Int.full(1)
        )

        assert voxel_id == 2504698


def test_annotation_from_zarr3_zip_file() -> None:
    annotation = wk.Annotation.load(
        TESTDATA_DIR / "annotations" / "l4_sample__explorational__suser__94b271.zip"
    )

    with annotation.temporary_volume_layer_copy() as volume_layer:
        assert volume_layer.data_format == DataFormat.Zarr3
        assert volume_layer.bounding_box == BoundingBox(
            (3072, 3072, 512), (1024, 1024, 1024)
        )
        input_annotation_mag = volume_layer.get_mag("2-2-1")
        voxel_id = input_annotation_mag.read(
            absolute_offset=Vec3Int(3630, 3502, 1024), size=Vec3Int(2, 2, 1)
        )

        assert np.array_equiv(voxel_id, 1)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows does not like file handles that are not properly closed. Should probably be fixed in the future.",
)
def test_annotation_from_nml_file() -> None:
    snapshot_path = TESTDATA_DIR / "nmls" / "generated_annotation_snapshot.nml"

    annotation = wk.Annotation.load(snapshot_path)

    assert annotation.dataset_name == "My Dataset"
    assert annotation.organization_id is None
    assert len(list(annotation.skeleton.flattened_trees())) == 3

    annotation.save(TESTOUTPUT_DIR / "test_dummy.zip")
    copied_annotation = wk.Annotation.load(TESTOUTPUT_DIR / "test_dummy.zip")
    assert copied_annotation.dataset_name == "My Dataset"
    assert copied_annotation.organization_id is None
    assert len(list(copied_annotation.skeleton.flattened_trees())) == 3


def test_annotation_from_file_with_multi_volume() -> None:
    annotation = wk.Annotation.load(
        TESTDATA_DIR / "annotations" / "multi_volume_example_CREMI.zip"
    )

    volume_names = sorted(annotation.get_volume_layer_names())

    assert volume_names == ["Volume", "Volume_2"]

    # Read from first layer
    with annotation.temporary_volume_layer_copy(
        volume_layer_name=volume_names[0]
    ) as layer:
        read_voxel = layer.get_finest_mag().read(
            absolute_offset=(590, 512, 16),
            size=(1, 1, 1),
        )
        assert read_voxel == 7718, (
            f"Expected to see voxel id 7718, but saw {read_voxel} instead."
        )

        read_voxel = layer.get_finest_mag().read(
            absolute_offset=(490, 512, 16),
            size=(1, 1, 1),
        )
        # When viewing the annotation online, this segment id will be 284.
        # However, this is fallback data which is not included in this annotation.
        # Therefore, we expect to read a 0 here.
        assert read_voxel == 0, (
            f"Expected to see voxel id 0, but saw {read_voxel} instead."
        )

    # Read from second layer
    with annotation.temporary_volume_layer_copy(
        volume_layer_name=volume_names[1]
    ) as layer:
        read_voxel = layer.get_finest_mag().read(
            absolute_offset=(590, 512, 16),
            size=(1, 1, 1),
        )
        assert read_voxel == 1, (
            f"Expected to see voxel id 1, but saw {read_voxel} instead."
        )

        read_voxel = layer.get_finest_mag().read(
            absolute_offset=(490, 512, 16),
            size=(1, 1, 1),
        )
        assert read_voxel == 0, (
            f"Expected to see voxel id 0, but saw {read_voxel} instead."
        )

    # Reading from not-existing layer should raise an error
    with pytest.raises(AssertionError):
        with annotation.temporary_volume_layer_copy(
            volume_layer_name="not existing name"
        ) as layer:
            pass


@pytest.mark.skip_on_windows
def test_dataset_access_via_annotation(tmp_path: Path) -> None:
    # This is a regression test for a bug occurring when the dataset name was changed
    # while it was referenced in an annotation.

    # upload a dataset of its own, because other tests use l4_sample at the same time
    source_ds = wk.Dataset(tmp_path / "ds", voxel_size=(11.24, 11.24, 25))
    source_ds.add_layer("color", wk.COLOR_CATEGORY).add_mag(1).write(
        absolute_offset=(0, 0, 0),
        data=np.zeros((16, 16, 16), dtype=np.uint8),
        allow_resize=True,
    )
    remote_ds = source_ds.upload(new_dataset_name="test_dataset_access_via_annotation")

    # upload an annotation with a reference to a remote dataset
    annotation_from_file = wk.Annotation.load(
        TESTDATA_DIR / "annotations" / "l4_sample__explorational__suser__94b271.zip"
    )
    annotation_from_file.organization_id = "Organization_X"
    annotation_from_file.dataset_name = remote_ds.name
    annotation_from_file.dataset_id = remote_ds._dataset_id
    url = annotation_from_file.upload()

    # change the name of the remote dataset
    remote_ds.name = "some_other_name"

    # check if the annotations dataset can be accessed
    wk.Annotation.open_as_remote_dataset(url)


@pytest.mark.skip_on_windows
def test_annotation_dataset_rejects_other_access_modes() -> None:
    """Annotation data is only served via zarr streaming, so mags cannot switch modes."""
    path = TESTDATA_DIR / "annotations" / "l4_sample__explorational__suser__94b271.zip"
    annotation_from_file = wk.Annotation.load(path)
    annotation_from_file.organization_id = "Organization_X"
    annotation = wk.Annotation.download(annotation_from_file.upload())

    ds = annotation.get_remote_annotation_dataset()
    assert ds.access_mode == wk.RemoteAccessMode.ZARR_STREAMING
    layer = ds.layers["Volume"]
    mag = layer.get_finest_mag()
    assert wk.RemoteAccessMode.DIRECT_PATH not in mag.paths_by_access_mode, (
        "An annotation's data source is not exposed by the api."
    )
    with pytest.raises(ValueError, match="not available for this dataset"):
        layer.get_mag(mag.mag, access_mode=wk.RemoteAccessMode.DIRECT_PATH)
    with pytest.raises(ValueError, match="only supported with zarr streaming"):
        layer.get_mag(mag.mag, access_mode=wk.RemoteAccessMode.PROXY_PATH)


@pytest.mark.skip_on_windows
def test_remote_annotation_list() -> None:
    path = TESTDATA_DIR / "annotations" / "l4_sample__explorational__suser__94b271.zip"
    annotation_from_file = wk.Annotation.load(path)
    annotation_from_file.organization_id = "Organization_X"
    annotation_from_file.upload()
    annotations = wk.AnnotationInfo.get_remote_annotations()

    assert annotation_from_file.name in [a.name for a in annotations]


@pytest.mark.skip_on_windows
@pytest.mark.skipif(sys.platform == "win32", reason="too slow on windows")
def test_annotation_upload_download_roundtrip() -> None:
    path = TESTDATA_DIR / "annotations" / "l4_sample__explorational__suser__94b271.zip"
    annotation_from_file = wk.Annotation.load(path)
    annotation_from_file.organization_id = "Organization_X"
    url = annotation_from_file.upload()
    annotation = wk.Annotation.download(url)
    assert annotation.dataset_name == "l4_sample"
    assert len(list(annotation.skeleton.flattened_trees())) == 1

    mag = wk.Mag("16-16-4")
    node_bbox = wk.BoundingBox.from_points(
        next(annotation.skeleton.flattened_trees()).get_node_positions()
    ).align_with_mag(mag, ceil=True)
    ds = annotation.get_remote_annotation_dataset()

    mag_view = ds.layers["Volume"].get_mag(mag)
    annotated_data = mag_view.read(absolute_bounding_box=node_bbox)
    assert annotated_data.size > 10
    # assert (annotated_data == 1).all()
    assert mag_view.read(absolute_offset=(0, 0, 0), size=(16, 16, 4))[0, 0, 0, 0] == 0
    assert (
        mag_view.read(absolute_offset=(3600, 3488, 1024), size=(16, 16, 4))[0, 0, 0, 0]
        == 1
    )
    segment_info = annotation.get_volume_layer_segments("Volume")[1]
    assert segment_info.anchor_position == (3395, 3761, 1024)
    segment_info.name = "Test Segment"
    segment_info.color = (1, 0, 0, 1)

    annotation.save(TESTOUTPUT_DIR / "test_dummy_downloaded.zip")
    annotation = wk.Annotation.load(TESTOUTPUT_DIR / "test_dummy_downloaded.zip")
    assert annotation.dataset_name == "l4_sample"
    assert len(list(annotation.skeleton.flattened_trees())) == 1
    segment_info = annotation.get_volume_layer_segments("Volume")[1]
    assert segment_info.anchor_position == (3395, 3761, 1024)
    assert segment_info.name == "Test Segment"
    assert segment_info.color == (1, 0, 0, 1)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows does not like file handles that are not properly closed. Should probably be fixed in the future.",
)
def test_reading_bounding_boxes() -> None:
    def check_properties(annotation: wk.Annotation) -> None:
        assert len(annotation.user_bounding_boxes) == 2
        assert annotation.user_bounding_boxes[0].topleft.x == 2371
        assert annotation.user_bounding_boxes[0].name == "Bounding box 1"
        assert annotation.user_bounding_boxes[0].is_visible

        assert annotation.user_bounding_boxes[1] == BoundingBox(
            (371, 4063, 1676), (891, 579, 232)
        )
        assert annotation.user_bounding_boxes[1].name == "Bounding box 2"
        assert not annotation.user_bounding_boxes[1].is_visible
        assert annotation.user_bounding_boxes[1].color == (
            0.2705882489681244,
            0.6470588445663452,
            0.19607843458652496,
            1.0,
        )

    # Check loading checked-in file
    input_path = TESTDATA_DIR / "annotations" / "bounding-boxes-example.zip"
    annotation = wk.Annotation.load(input_path)
    check_properties(annotation)

    # Check exporting and re-reading checked-in file (roundtrip)
    with tempfile.TemporaryDirectory() as tmp_dir:
        output_path = UPath(tmp_dir) / "serialized.zip"
        annotation.save(output_path)

        annotation_deserialized = wk.Annotation.load(output_path)
        check_properties(annotation_deserialized)


@pytest.mark.skip_on_windows
def test_bounding_box_roundtrip() -> None:
    ds = wk.RemoteDataset.open("l4_sample")

    annotation_before = wk.Annotation(
        name="test_bounding_box_roundtrip",
        dataset_name=ds.name,
        voxel_size=ds.voxel_size,
    )
    group = annotation_before.skeleton.add_group("a group")
    tree = group.add_tree("a tree")
    tree.add_node(position=(0, 0, 0), comment="node 1")

    annotation_before.user_bounding_boxes = [
        wk.BoundingBox((1024, 512, 128), (64, 64, 64))
    ]
    color = (0.5, 0, 0.2, 1)
    annotation_before.task_bounding_box = (
        wk.BoundingBox((10, 10, 10), (5, 5, 5)).with_name("task_bbox").with_color(color)
    )

    annotation_url = annotation_before.upload()
    _ = wk.RemoteDataset.open(annotation_id_or_url=annotation_url)
    annotation_after = wk.Annotation.download(annotation_url)

    # task bounding box is appended to user bounding boxes when uploading a normal annotation:
    assert (
        annotation_after.user_bounding_boxes
        == annotation_before.user_bounding_boxes + [annotation_before.task_bounding_box]
    )


@pytest.mark.skip_on_windows
def test_remote_fallback_layer_roundtrip() -> None:
    ds = wk.RemoteDataset.open("l4_sample")
    fallback_layer = ds.get_segmentation_layer("segmentation")

    annotation_before = wk.Annotation(
        name="test_remote_fallback_layer_roundtrip",
        dataset_name=ds.name,
        voxel_size=ds.voxel_size,
    )
    volume_layer = annotation_before.add_volume_layer(
        name="volume",
        dtype=fallback_layer.dtype,
        fallback_layer=fallback_layer,
    )
    assert volume_layer.fallback_layer_name == "segmentation"

    with volume_layer.edit() as layer:
        for mag in fallback_layer.mags:
            layer.add_mag(mag)

    annotation_after = wk.Annotation.download(annotation_before.upload())
    assert (
        annotation_after.get_volume_layer("volume").fallback_layer_name
        == "segmentation"
    )


def test_empty_volume_annotation() -> None:
    a = wk.Annotation.load(TESTDATA_DIR / "annotations" / "empty_volume_annotation.zip")
    with a.temporary_volume_layer_copy() as layer:
        assert layer.bounding_box == wk.BoundingBox.empty()
        assert layer.largest_segment_id == 0
        assert set(layer.mags) == set(
            [
                wk.Mag(1),
                wk.Mag((2, 2, 1)),
                wk.Mag((4, 4, 1)),
                wk.Mag((8, 8, 1)),
                wk.Mag((16, 16, 1)),
            ]
        )


@pytest.mark.parametrize(
    "nml_path",
    [
        TESTDATA_DIR / "annotations" / "nml_with_volumes.nml",
        TESTDATA_DIR / "annotations" / "nml_with_volumes.zip",
    ],
)
def test_nml_with_volumes(nml_path: UPath) -> None:
    if nml_path.suffix == ".zip":
        with pytest.warns(UserWarning, match="location is not referenced in the NML"):
            a = wk.Annotation.load(nml_path)
    else:
        a = wk.Annotation.load(nml_path)
    segment_info = a.get_volume_layer_segments("segmentation")
    assert set(segment_info) == set([2504698])
    assert segment_info[2504698] == wk.SegmentInformation(
        name="test_segment",
        anchor_position=Vec3Int(3581, 3585, 1024),
        color=None,
        metadata={},
    )


def test_segment_metadata(tmp_upath: UPath) -> None:
    annotation = wk.Annotation.load(
        TESTDATA_DIR / "annotations" / "nml_with_volumes.zip"
    )
    annotation.get_volume_layer_segments("segmentation")[2504698].metadata[
        "test_segment"
    ] = "test"
    annotation.save(tmp_upath / "test.zip")
    tmp_annotation = wk.Annotation.load(tmp_upath / "test.zip")
    assert (
        tmp_annotation.get_volume_layer_segments("segmentation")[2504698].metadata[
            "test_segment"
        ]
        == "test"
    )


def test_segment_groups(tmp_upath: UPath) -> None:
    nml = (TESTDATA_DIR / "annotations" / "nml_with_volumes.nml").read_text()
    nml = nml.replace(
        "<groups />", '<groups><group id="1" name="tree_group" /></groups>'
    )
    nml = nml.replace(
        'anchorPositionZ="1024" />',
        'anchorPositionZ="1024" groupId="3" />',
    )
    nml = nml.replace(
        "</segments>",
        '</segments><groups><group id="2" name="outer">'
        + '<group id="3" name="inner" /></group></groups>',
    )
    (tmp_upath / "in.nml").write_text(nml)

    annotation = wk.Annotation.load(tmp_upath / "in.nml")
    assert [g.name for g in annotation.skeleton.flattened_groups()] == ["tree_group"]
    volume_layer = annotation.get_volume_layer("segmentation")
    (outer,) = volume_layer.segment_groups
    (inner,) = outer.groups
    assert (outer.id, outer.name, inner.id, inner.name) == (2, "outer", 3, "inner")
    assert list(volume_layer.flattened_segment_groups()) == [outer, inner]
    assert volume_layer.get_segment_group_by_id(3) is inner
    assert volume_layer.segments[2504698].group is inner
    assert outer.segments == {}
    assert outer.flattened_segments() == {2504698: volume_layer.segments[2504698]}

    new_group = inner.add_group("new")
    assert new_group.id == 4
    volume_layer.segments[1] = SegmentInformation(
        name=None,
        anchor_position=None,
        color=None,
        metadata={},
        group=new_group,
    )
    assert set(outer.flattened_segments()) == {1, 2504698}

    other_layer = annotation.add_volume_layer(name="other", dtype="uint32")
    volume_layer.segments[2] = SegmentInformation(
        name=None,
        anchor_position=None,
        color=None,
        metadata={},
        group=other_layer.add_segment_group("foreign"),
    )
    (tmp_upath / "invalid.zip").write_bytes(b"existing")
    with pytest.raises(ValueError, match="does not belong"):
        annotation.save(tmp_upath / "invalid.zip")
    assert (tmp_upath / "invalid.zip").read_bytes() == b"existing"
    del volume_layer.segments[2]
    annotation.delete_volume_layer(volume_layer_id=other_layer.id)

    annotation.save(tmp_upath / "out.zip")
    reloaded = wk.Annotation.load(tmp_upath / "out.zip")
    reloaded_layer = reloaded.get_volume_layer("segmentation")
    reloaded_new_group = reloaded_layer.get_segment_group_by_id(4)
    assert reloaded_new_group.name == "new"
    assert list(reloaded_layer.get_segment_group_by_id(3).groups) == [
        reloaded_new_group
    ]
    assert reloaded_layer.segments == volume_layer.segments
    assert reloaded_layer.segments[1].group is reloaded_new_group
    assert [g.name for g in reloaded.skeleton.flattened_groups()] == ["tree_group"]


def test_segment_groups_invalid(tmp_upath: UPath) -> None:
    nml = (TESTDATA_DIR / "annotations" / "nml_with_volumes.nml").read_text()
    nml_dangling = nml.replace(
        'anchorPositionZ="1024" />', 'anchorPositionZ="1024" groupId="5" />'
    )
    (tmp_upath / "dangling.nml").write_text(nml_dangling)
    with pytest.warns(UserWarning, match="unknown segment group 5"):
        annotation = wk.Annotation.load(tmp_upath / "dangling.nml")
    volume_layer = annotation.get_volume_layer("segmentation")
    assert volume_layer.segments[2504698].group is None

    nml_duplicate = nml.replace(
        "</segments>",
        '</segments><groups><group id="2" name="a" /><group id="2" name="b" /></groups>',
    )
    (tmp_upath / "duplicate.nml").write_text(nml_duplicate)
    with pytest.raises(ValueError, match="id 2 already exists"):
        wk.Annotation.load(tmp_upath / "duplicate.nml")

    nml_negative = nml.replace(
        "</segments>", '</segments><groups><group id="-1" name="a" /></groups>'
    )
    (tmp_upath / "negative.nml").write_text(nml_negative)
    with pytest.raises(ValueError, match="must not be negative"):
        wk.Annotation.load(tmp_upath / "negative.nml")

    group = volume_layer.add_segment_group("a")
    other_layer = annotation.add_volume_layer(name="other", dtype="uint32")
    other_group = other_layer.add_segment_group("b")
    assert group.id == other_group.id
    volume_layer.segments[2504698].group = other_group
    assert group.segments == {}
    assert group.flattened_segments() == {}
    assert len({group, other_group}) == 1

    volume_layer.segments[2504698].group = SegmentGroup(
        "detached", volume_layer=volume_layer
    )
    with pytest.raises(ValueError, match="does not belong"):
        annotation.save(tmp_upath / "invalid.zip")


def test_volume_without_segment_groups_has_no_groups_element() -> None:
    annotation = wk.Annotation.load(
        TESTDATA_DIR / "annotations" / "nml_with_volumes.nml"
    )
    buffer = io.BytesIO()
    annotation_to_nml(annotation).write(buffer)
    nml = buffer.getvalue().decode()
    volume = nml[nml.index("<volume") : nml.index("</volume>")]
    assert "<groups" not in volume


def test_tree_metadata(tmp_upath: UPath) -> None:
    annotation = wk.Annotation.load(
        TESTDATA_DIR / "annotations" / "l4_sample__explorational__suser__94b271.zip"
    )
    list(annotation.skeleton.flattened_trees())[0].metadata["test_tree"] = "test"
    annotation.save(tmp_upath / "test.zip")
    tmp_annotation = wk.Annotation.load(tmp_upath / "test.zip")
    assert (
        list(tmp_annotation.skeleton.flattened_trees())[0].metadata["test_tree"]
        == "test"
    )


@pytest.mark.parametrize(
    "edit_mode", [VolumeLayerEditMode.MEMORY, VolumeLayerEditMode.TEMPORARY_DIRECTORY]
)
@pytest.mark.parametrize("executor", ["sequential", "multiprocessing"])
def test_edit_volume_annotation(
    edit_mode: VolumeLayerEditMode,
    executor: Literal["sequential", "multiprocessing"],
) -> None:
    dtype = np.uint32
    data = np.ones((1, 10, 10, 10), dtype=dtype)
    ann = wk.Annotation(
        name="my_annotation",
        dataset_name="sample_dataset",
        voxel_size=(11.2, 11.2, 25.0),
    )

    volume_layer = ann.add_volume_layer(
        name="segmentation",
        dtype=dtype,
    )
    if edit_mode == VolumeLayerEditMode.MEMORY and executor == "multiprocessing":
        with pytest.raises(ValueError, match="SequentialExecutor"):
            with volume_layer.edit(
                edit_mode=edit_mode, executor=get_executor(executor)
            ) as seg_layer:
                pass
    else:
        with volume_layer.edit(
            edit_mode=edit_mode, executor=get_executor(executor)
        ) as seg_layer:
            assert isinstance(seg_layer, SegmentationLayer)
            mag = seg_layer.add_mag(1)
            mag.write(data, absolute_offset=(0, 0, 0), allow_resize=True)
        with volume_layer.edit(edit_mode=edit_mode) as seg_layer:
            assert len(seg_layer.mags) == 1
            mag = seg_layer.get_mag(1)
            read_data = mag.read(absolute_offset=(0, 0, 0), size=(10, 10, 10))
            np.testing.assert_array_equal(data, read_data)


def test_edited_volume_annotation_format() -> None:
    import zipfile

    import tensorstore

    path = TESTDATA_DIR / "annotations" / "l4_sample__explorational__suser__94b271.zip"
    ann = Annotation.load(path)
    data = np.ones(shape=(10, 10, 10))

    volume_layer = ann.add_volume_layer(
        name="segmentation",
        dtype=np.uint32,
    )
    with volume_layer.edit() as seg_layer:
        mag_view = seg_layer.add_mag(1)
        mag_view.write(data, allow_resize=True)

    save_path = TESTOUTPUT_DIR / "saved_annotation.zip"
    ann.save(save_path)
    unpack_dir = TESTOUTPUT_DIR / "unpacked_annotation"
    with save_path.open("rb") as f:
        with zipfile.ZipFile(f) as zip_ref:
            zip_ref.extractall(str(unpack_dir))

    # test for the format assumptions as mentioned in https://github.com/scalableminds/webknossos/issues/8604
    ts = tensorstore.open(
        {
            "driver": "zarr3",
            "kvstore": {
                "driver": "zip",
                "path": "volumeAnnotationData/1/",
                "base": {
                    "driver": "file",
                    "path": str(unpack_dir / "data_1_segmentation.zip"),
                },
            },
        },
        create=False,
        open=True,
    ).result()
    metadata = ts.spec().to_json()["metadata"]

    assert metadata["chunk_key_encoding"] == {
        "configuration": {"separator": "."},
        "name": "default",
    }
    assert ["transpose", "bytes", "blosc"] == [
        codec["name"] for codec in metadata["codecs"]
    ]
    data_read = ts.read().result()[0, :10, :10, :10]
    np.testing.assert_array_equal(data, data_read)


@pytest.mark.parametrize(
    "edit_mode", [VolumeLayerEditMode.MEMORY, VolumeLayerEditMode.TEMPORARY_DIRECTORY]
)
def test_edited_volume_annotation_save_load(edit_mode: VolumeLayerEditMode) -> None:
    data = np.ones((1, 10, 10, 10))

    ann = wk.Annotation(
        name="my_annotation",
        dataset_name="sample_dataset",
        voxel_size=(11.2, 11.2, 25.0),
    )

    volume_layer = ann.add_volume_layer(name="segmentation", dtype=np.uint32)
    with volume_layer.edit(edit_mode=edit_mode) as seg_layer:
        mag_view = seg_layer.add_mag(1)
        mag_view.write(data, allow_resize=True)

    save_path = TESTOUTPUT_DIR / "annotation_saved.zip"
    ann.save(save_path)
    ann_loaded = Annotation.load(save_path)

    volume_layer_downloaded = ann_loaded.get_volume_layer("segmentation")

    with volume_layer_downloaded.edit(edit_mode=edit_mode) as seg_layer:
        assert len(seg_layer.mags) == 1
        mag = seg_layer.get_mag(1)
        read_data = mag.read(absolute_offset=(0, 0, 0), size=(10, 10, 10))
        np.testing.assert_array_equal(data, read_data)


def test_volume_layer_without_data_save_load() -> None:
    import zipfile

    ann = wk.Annotation(
        name="my_annotation",
        dataset_name="sample_dataset",
        voxel_size=(11.2, 11.2, 25.0),
    )
    volume_layer = ann.add_volume_layer(
        name="segmentation", dtype=np.uint16, fallback_layer="nuclei"
    )
    volume_layer.segments[42] = SegmentInformation(
        name="nucleus_42", anchor_position=(1, 2, 3), color=None, metadata={}
    )
    # Adding a mag without writing any data still counts as no data.
    with volume_layer.edit() as seg_layer:
        seg_layer.add_mag(1)

    save_path = TESTOUTPUT_DIR / "annotation_without_volume_data.zip"
    ann.save(save_path)

    # WEBKNOSSOS rejects data zips without any buckets, so none must be written.
    with save_path.open("rb") as f:
        with zipfile.ZipFile(f) as zip_ref:
            assert zip_ref.namelist() == ["my_annotation.nml"]
            nml_str = zip_ref.read("my_annotation.nml").decode("utf-8")
    assert 'fallbackLayer="nuclei"' in nml_str
    assert "location=" not in nml_str

    ann_loaded = Annotation.load(save_path)
    volume_layer_loaded = ann_loaded.get_volume_layer("segmentation")
    assert volume_layer_loaded.fallback_layer_name == "nuclei"
    assert volume_layer_loaded.zip is None
    assert volume_layer_loaded.segments == {
        42: SegmentInformation(
            name="nucleus_42", anchor_position=(1, 2, 3), color=None, metadata={}
        )
    }


@pytest.mark.skip_on_windows
def test_edited_volume_annotation_upload_download() -> None:
    data = np.ones((1, 10, 10, 10))

    ann = Annotation.load(
        TESTDATA_DIR / "annotations" / "l4_sample__explorational__suser__94b271.zip"
    )
    ann.organization_id = "Organization_X"

    volume_layer = ann.add_volume_layer(
        name="segmentation",
        dtype=np.uint32,
    )
    with volume_layer.edit() as seg_layer:
        mag_view = seg_layer.add_mag(1)
        mag_view.write(data, allow_resize=True)

    url = ann.upload()
    ann_downloaded = Annotation.download(
        url,
    )

    assert {layer.name for layer in ann_downloaded._volume_layers} == {
        "Volume",
        "segmentation",
    }

    volume_layer_downloaded = ann_downloaded.get_volume_layer("segmentation")

    with volume_layer_downloaded.edit() as seg_layer:
        assert len(seg_layer.mags) == 1
        mag = seg_layer.get_mag(1)
        read_data = mag.read(absolute_offset=(0, 0, 0), size=(10, 10, 10))
        np.testing.assert_array_equal(data, read_data)


@pytest.mark.parametrize(
    "entry_name",
    [
        "volumeAnnotationData/../../outside.txt",
        "volumeAnnotationData//outside.txt",
        "volumeAnnotationData/..\\..\\outside.txt",
    ],
)
def test_extract_zip_folder_rejects_path_traversal(
    tmp_upath: UPath, entry_name: str
) -> None:
    from zipfile import ZipFile

    from webknossos.annotation.volume_layer import _extract_zip_folder

    zip_buffer = io.BytesIO()
    with ZipFile(zip_buffer, "w") as zip_file:
        zip_file.writestr("volumeAnnotationData/1/zarr.json", "{}")
        zip_file.writestr(entry_name, "outside")

    out_path = tmp_upath / "dataset" / "layer"
    with ZipFile(zip_buffer) as zip_file:
        with pytest.raises(ValueError, match="outside of the target directory"):
            _extract_zip_folder(zip_file, out_path, "volumeAnnotationData/")

    assert not any(p.name == "outside.txt" for p in tmp_upath.rglob("*"))
