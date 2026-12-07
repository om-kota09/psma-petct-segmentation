import numpy as np
import pytest

pytest.importorskip("SimpleITK")
from petct.evaluation.error_analysis import analyze  # noqa: E402


def test_slice_selection_and_component_recall():
    target = np.zeros((6, 6, 6), np.uint8)
    target[1, 1, 1] = 1
    target[4, 3:5, 3:5] = 1
    prediction = np.zeros_like(target)
    prediction[1, 1, 1] = 1
    prediction[2, :, :] = 1
    report = analyze(prediction, target, (2, 3, 4))
    slices = {r["reason"]: r["z"] for r in report["selected_slices"]}
    assert slices == {
        "maximum_FP": 2,
        "maximum_FN": 4,
        "smallest_reference": 1,
        "largest_reference": 4,
    }
    assert report["missed_reference_components_no_overlap"] == 1
    assert [r["voxel_recall"] for r in report["reference_components"]] == [1, 0]
    assert report["reference_components"][1]["volume_ml"] == pytest.approx(0.096)


def test_empty_masks_have_explicit_fallback():
    mask = np.zeros((3, 3, 3), np.uint8)
    result = analyze(mask, mask, (1, 1, 1))
    assert result["reference_components"] == []
    assert result["selected_slices"] == [{"reason": "empty_masks_midplane", "z": 1}]


def test_invalid_mask_rejected():
    with pytest.raises(ValueError):
        analyze(np.ones((3, 3, 3)) * 2, np.zeros((3, 3, 3)), (1, 1, 1))
