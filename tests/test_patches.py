import hashlib
import json
import sys

import numpy as np
import pytest
import SimpleITK as sitk

from petct.training.patches import crop, main, read_inputs, sample_patches


def inputs():
    mask = np.zeros((15, 17, 19), np.uint8)
    mask[1, 1, 1] = 1
    return {
        "pet_normalized": np.ones(mask.shape, np.float32),
        "ct_normalized": np.ones(mask.shape, np.float32) * 0.5,
        "mask": mask,
        "annotation_valid": np.ones_like(mask),
        "image_valid": np.ones_like(mask),
    }


def test_reproducible_exact_ratio_and_background():
    first = list(sample_patches(inputs(), size=(5, 5, 5), count=10, seed=3))
    second = list(sample_patches(inputs(), size=(5, 5, 5), count=10, seed=3))
    assert [r for _, r in first] == [r for _, r in second]
    assert sum(r["kind"] == "positive" for _, r in first) == 5
    for (patch, record), (repeated, _) in zip(first, second, strict=True):
        for name in patch:
            np.testing.assert_array_equal(patch[name], repeated[name])
            assert patch[name].shape == (5, 5, 5)
        assert record["supervised_voxels"] > 0
        if record["kind"] == "background":
            assert not patch["mask"].any()
        else:
            assert patch["mask"][2, 2, 2] == 1
    different = list(sample_patches(inputs(), size=(5, 5, 5), count=10, seed=4))
    assert [r for _, r in first] != [r for _, r in different]


def test_padding_and_unknown_voxels_not_supervised():
    arrays = inputs()
    arrays["annotation_valid"][0] = 0
    arrays["image_valid"][:, 0] = 0
    patch, record = next(sample_patches(arrays, size=(8, 8, 8), count=1, positive_fraction=1))
    assert record["center_zyx"] == [1, 1, 1]
    assert patch["mask"][4, 4, 4] == 1
    assert not patch["loss_valid"][:4].any()
    assert not patch["loss_valid"][:, :4].any()
    assert np.all(patch["loss_valid"] <= patch["image_valid"])
    assert np.all(patch["loss_valid"] <= patch["annotation_valid"])


def test_crop_larger_than_volume():
    array = np.ones((2, 3, 4), np.uint8)
    patch = crop(array, (0, 0, 0), (8, 8, 8))
    assert patch.shape == (8, 8, 8)
    assert patch.sum() == array.sum()


def test_missing_positive_cannot_change_requested_ratio():
    arrays = inputs()
    arrays["annotation_valid"][1] = 0
    with pytest.raises(ValueError, match="positive centers"):
        list(sample_patches(arrays))


def test_impossible_background_patch_fails():
    with pytest.raises(ValueError, match="background-only"):
        list(
            sample_patches(
                inputs(), size=(40, 40, 40), count=1, positive_fraction=0, max_attempts=3
            )
        )


@pytest.mark.parametrize(
    "options",
    [
        dict(size=(0, 2, 2)),
        dict(count=0),
        dict(seed=-1),
        dict(positive_fraction=float("nan")),
        dict(positive_fraction=1.1),
        dict(max_attempts=0),
    ],
)
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        list(sample_patches(inputs(), **options))


def test_nonbinary_validity_rejected():
    arrays = inputs()
    arrays["image_valid"][0, 0, 0] = 2
    with pytest.raises(ValueError, match="binary"):
        list(sample_patches(arrays))


def test_physical_grid_mismatch_rejected(tmp_path):
    for name, array in inputs().items():
        image = sitk.GetImageFromArray(array)
        if name == "ct_normalized":
            image.SetOrigin((1, 0, 0))
        sitk.WriteImage(image, str(tmp_path / (name + ".nii.gz")))
    with pytest.raises(ValueError, match="physical grid"):
        read_inputs(tmp_path)


def test_cli_rejects_stale_split_provenance(tmp_path, monkeypatch):
    from test_splits import rows

    from petct.data.splits import make_splits

    split = make_splits(rows(3), ratios=(1 / 3, 1 / 3, 1 / 3), smoke_test=True)
    (tmp_path / "splits.json").write_text(json.dumps(split))
    for row in split["partitions"]["train"]:
        folder = tmp_path / "preprocessed" / row["study_instance_uid"]
        folder.mkdir(parents=True)
        (folder / "provenance.json").write_text(json.dumps({"split_sha256": "stale"}))
    monkeypatch.setattr(sys, "argv", ["patches", "--outputs", str(tmp_path), "--smoke-test"])
    with pytest.raises(ValueError, match="frozen train split"):
        main()
    assert not (tmp_path / "reports" / "patch_sampling.json").exists()


def test_cli_smoke_gate_train_only_and_identical_rerun(tmp_path, monkeypatch):
    from test_splits import rows

    from petct.data.splits import make_splits

    split = make_splits(rows(3), ratios=(1 / 3, 1 / 3, 1 / 3), smoke_test=True)
    split_bytes = json.dumps(split).encode()
    (tmp_path / "splits.json").write_bytes(split_bytes)
    # Only create train inputs: touching validation/test would fail this test.
    for row in split["partitions"]["train"]:
        folder = tmp_path / "preprocessed" / row["study_instance_uid"]
        folder.mkdir(parents=True)
        (folder / "provenance.json").write_text(
            json.dumps(
                {
                    "study": row["study_instance_uid"],
                    "partition": "train",
                    "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
                    "training_ready": False,
                }
            )
        )
        for name, array in inputs().items():
            sitk.WriteImage(sitk.GetImageFromArray(array), str(folder / (name + ".nii.gz")))
    command = ["patches", "--outputs", str(tmp_path), "--size", "5", "5", "5"]
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(ValueError, match="not training-ready"):
        main()
    monkeypatch.setattr(sys, "argv", command + ["--smoke-test"])
    main()
    report = tmp_path / "reports" / "patch_sampling.json"
    original = report.read_bytes()
    main()
    assert report.read_bytes() == original
    monkeypatch.setattr(sys, "argv", command + ["--smoke-test", "--seed", "9"])
    with pytest.raises(ValueError, match="report differs"):
        main()
    assert report.read_bytes() == original
