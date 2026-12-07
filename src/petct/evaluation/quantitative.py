"""Physical measurements of predicted components; no unvalidated SUV conversion."""

import csv
import io

import numpy as np
import SimpleITK as sitk


def measure_components(prediction, native, *, patient, study, model, prediction_sha256, suv_status):
    """One patient row per study/model, not a sum across repeated examinations.

    Physical units are millimetres. Components use 26-connectivity without size
    filtering. These are predicted regions, not confirmed clinical lesions.
    SUV is deliberately unavailable until a validated quantitative input exists.
    """
    if native.GetDimension() != 3 or prediction.ndim != 3:
        raise ValueError("Three-dimensional native grid and mask required")
    if tuple(reversed(native.GetSize())) != prediction.shape:
        raise ValueError("Prediction must occupy the native PET grid")
    if not np.isin(prediction, [0, 1]).all():
        raise ValueError("Binary prediction required")
    spacing = np.asarray(native.GetSpacing())
    direction = np.asarray(native.GetDirection()).reshape(3, 3)
    if (
        not np.isfinite(spacing).all()
        or np.any(spacing <= 0)
        or not np.isfinite(direction).all()
        or not np.allclose(direction.T @ direction, np.eye(3), atol=1e-6)
    ):
        raise ValueError("Positive spacing and orthonormal direction required")
    voxel_mm3 = float(np.prod(spacing))
    labels = sitk.GetArrayFromImage(
        sitk.ConnectedComponent(sitk.GetImageFromArray(prediction.astype(np.uint8)), True)
    )
    counts = np.bincount(labels.ravel())[1:]
    common = {
        "patient": patient,
        "study": study,
        "model": model,
        "prediction_sha256": prediction_sha256,
        "scope": "technical_smoke_predicted_regions_not_confirmed_tumor",
        "component_definition": "26_connected_no_size_filter",
        "suvmax": None,
        "suvmean": None,
        "suv_status": suv_status,
    }
    lesions = [
        {
            **common,
            "component_id": i + 1,
            "voxel_count": int(count),
            "volume_mm3": int(count) * voxel_mm3,
            "volume_ml": int(count) * voxel_mm3 / 1000,
        }
        for i, count in enumerate(counts)
    ]
    total = int(np.count_nonzero(prediction))
    patient_row = {
        **common,
        "predicted_component_count": len(counts),
        "segmented_voxel_count": total,
        "total_segmented_volume_mm3": total * voxel_mm3,
        "total_segmented_volume_ml": total * voxel_mm3 / 1000,
        "voxel_volume_mm3": voxel_mm3,
        "tumor_burden_status": "not_established_predictions_not_validated_as_tumor",
    }
    return lesions, patient_row


def write_measurements(folder, lesions, patients):
    """Preflight both CSVs; preserve any existing differing measurements."""
    if not patients:
        raise ValueError("At least one measured study required")
    lesion_fields = list(patients[0])[:9] + [
        "component_id",
        "voxel_count",
        "volume_mm3",
        "volume_ml",
    ]
    pending = []
    for name, rows, fields in [
        ("lesion_metrics.csv", lesions, list(lesions[0]) if lesions else lesion_fields),
        ("patient_metrics.csv", patients, list(patients[0])),
    ]:
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        content = stream.getvalue()
        path = folder / name
        if path.exists():
            with path.open(newline="", encoding="utf-8") as existing:
                if existing.read() != content:
                    raise ValueError("Existing measurements differ; preserve prior reports")
        else:
            pending.append((path, content))
    for path, content in pending:
        with path.open("x", newline="", encoding="utf-8") as output:
            output.write(content)
