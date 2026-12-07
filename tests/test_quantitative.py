import csv

import numpy as np
import pytest

sitk = pytest.importorskip("SimpleITK")

from petct.evaluation.quantitative import measure_components, write_measurements  # noqa: E402


def measure(mask, spacing=(2, 3, 4)):
    grid = sitk.GetImageFromArray(mask)
    grid.SetSpacing(spacing)
    return measure_components(
        mask,
        grid,
        patient="patient",
        study="study",
        model="pet",
        prediction_sha256="hash",
        suv_status="unavailable_unvalidated_quantitation",
    )


def test_anisotropic_volume_and_diagonal_connectivity():
    mask = np.zeros((5, 5, 5), np.uint8)
    mask[0, 0, 0] = mask[1, 1, 1] = mask[4, 4, 4] = 1
    lesions, patient = measure(mask)
    assert [r["voxel_count"] for r in lesions] == [2, 1]
    assert [r["volume_mm3"] for r in lesions] == [48, 24]
    assert patient["predicted_component_count"] == 2
    assert patient["total_segmented_volume_ml"] == pytest.approx(0.072)
    assert sum(r["volume_ml"] for r in lesions) == pytest.approx(0.072)
    assert all(r["suvmax"] is None and r["suvmean"] is None for r in [*lesions, patient])


def test_empty_prediction_has_zero_volume_and_header_only_lesions(tmp_path):
    lesions, patient = measure(np.zeros((3, 3, 3), np.uint8))
    assert lesions == []
    assert patient["predicted_component_count"] == 0
    assert patient["total_segmented_volume_ml"] == 0
    write_measurements(tmp_path, lesions, [patient])
    with (tmp_path / "lesion_metrics.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        assert "suv_status" in reader.fieldnames
        assert list(reader) == []
    with (tmp_path / "patient_metrics.csv").open(newline="") as stream:
        assert next(csv.DictReader(stream))["suvmax"] == ""
    write_measurements(tmp_path, lesions, [patient])


def test_reject_nonbinary_or_mismatched_mask():
    with pytest.raises(ValueError, match="Binary"):
        measure(np.full((3, 3, 3), 2, np.uint8))
    with pytest.raises(ValueError, match="native PET grid"):
        measure_components(
            np.zeros((2, 2, 2)),
            sitk.Image([3, 3, 3], sitk.sitkUInt8),
            patient="p",
            study="s",
            model="m",
            prediction_sha256="h",
            suv_status="missing",
        )


def test_rotated_grid_preserves_physical_volume():
    mask = np.ones((2, 2, 2), np.uint8)
    grid = sitk.GetImageFromArray(mask)
    grid.SetSpacing((2, 3, 4))
    grid.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
    kwargs = dict(patient="p", study="s", model="m", prediction_sha256="h", suv_status="missing")
    _, patient = measure_components(mask, grid, **kwargs)
    assert patient["total_segmented_volume_mm3"] == 192
    grid.SetDirection((2, 0, 0, 0, 1, 0, 0, 0, 1))
    with pytest.raises(ValueError, match="orthonormal"):
        measure_components(mask, grid, **kwargs)


def test_differing_existing_report_preserved_before_any_write(tmp_path):
    lesions, patient = measure(np.ones((3, 3, 3), np.uint8))
    path = tmp_path / "patient_metrics.csv"
    path.write_text("previous measurements")
    with pytest.raises(ValueError, match="Existing measurements differ"):
        write_measurements(tmp_path, lesions, [patient])
    assert path.read_text() == "previous measurements"
    assert not (tmp_path / "lesion_metrics.csv").exists()
