import numpy as np
import pytest

from petct.evaluation.baseline import predict, voxel_metrics


def test_hand_calculated_scores():
    p = np.array([1, 1, 0, 0], np.uint8).reshape(1, 1, 4)
    t = np.array([1, 0, 1, 0], np.uint8).reshape(1, 1, 4)
    m = voxel_metrics(p, t, np.ones_like(t))
    assert (m["tp"], m["fp_voxels"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["dice"] == 0.5 and m["iou"] == 1 / 3
    assert m["precision"] == 0.5 and m["recall"] == 0.5


def test_unknown_voxels_do_not_change_scores():
    t = np.zeros((2, 2, 2), np.uint8)
    t[0, 0, 0] = 1
    valid = t.copy()
    assert voxel_metrics(np.ones_like(t), t, valid)["dice"] == 1
    assert voxel_metrics(np.ones_like(t), t, valid)["fp_voxels"] == 0


def test_empty_denominators_are_undefined():
    a = np.zeros((2, 2, 2), np.uint8)
    m = voxel_metrics(a, a, a)
    assert m["scored_voxels"] == 0
    assert all(m[k] is None for k in ["dice", "iou", "precision", "recall"])


def test_prediction_uses_image_support_and_inclusive_threshold():
    pet = np.array([0.9, 1.0, 2.0, 9.0]).reshape(1, 1, 4)
    valid = np.array([1, 1, 1, 0]).reshape(1, 1, 4)
    np.testing.assert_array_equal(predict(pet, valid).ravel(), [0, 1, 1, 0])


@pytest.mark.parametrize("threshold", [0, -1, float("nan"), float("inf")])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        predict(np.ones((2, 2, 2)), np.ones((2, 2, 2)), threshold)


def test_nonbinary_target_rejected():
    a = np.ones((2, 2, 2))
    with pytest.raises(ValueError):
        voxel_metrics(a, a * 2, a)


def test_cli_test_only_gates_and_rerun(tmp_path, monkeypatch):
    import hashlib
    import json
    import sys

    import SimpleITK as sitk
    from test_splits import rows

    from petct.data.splits import make_splits
    from petct.evaluation.baseline import main

    split = make_splits(rows(3), ratios=(1 / 3, 1 / 3, 1 / 3), smoke_test=True)
    raw = json.dumps(split).encode()
    (tmp_path / "splits.json").write_bytes(raw)
    row = split["partitions"]["test"][0]
    folder = tmp_path / "preprocessed" / row["study_instance_uid"]
    folder.mkdir(parents=True)
    provenance = {
        "split_sha256": hashlib.sha256(raw).hexdigest(),
        "partition": "test",
        "study": row["study_instance_uid"],
    }
    file = folder / "provenance.json"
    file.write_text(json.dumps(provenance))
    # No train or validation files exist, so accidental access fails.
    for name in ["pet_normalized", "ct_normalized", "mask", "annotation_valid", "image_valid"]:
        image = sitk.GetImageFromArray(np.ones((2, 2, 2), np.float32))
        sitk.WriteImage(image, str(folder / (name + ".nii.gz")))
    command = ["baseline", "--outputs", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(ValueError, match="Only smoke"):
        main()
    monkeypatch.setattr(sys, "argv", command + ["--smoke-test"])
    main()
    report = tmp_path / "reports" / "baseline_smoke.json"
    original = report.read_bytes()
    main()
    assert original == report.read_bytes()
    assert json.loads(original)["records"][0]["lesion_sensitivity"] is None
    provenance["partition"] = "train"
    file.write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match="frozen test"):
        main()
    assert original == report.read_bytes()
