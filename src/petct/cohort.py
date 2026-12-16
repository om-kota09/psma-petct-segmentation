"""Cohort preparation for the full TCIA PSMA-PET-CT-Lesions download.

One study per patient. Each study is read from DICOM, converted to SUV,
resampled to a common isotropic grid, cropped to the body and stored as
plain .npy arrays so training can memory-map patches instead of holding the
cohort in RAM. Validation and test studies also keep their native PET-grid
SUV and reference mask, because final scores are computed on the native grid.

Folder names are keyed pseudonyms (HMAC of the TCIA patient ID with a local
key), so the outputs carry no source identifiers.
"""

import json
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

from petct.data.discovery import discover, group_series
from petct.data.pairing import pair_studies
from petct.data.privacy import Privacy
from petct.data.splits import make_splits
from petct.imaging.preprocess import load_mask, load_volume, preprocess
from petct.imaging.suv import suv_factor

BODY_HU = -500
CROP_MARGIN = 4
EVALUATION_PARTITIONS = ("validation", "test")
STORED_ARRAYS = ("suv", "ct", "mask", "annotation_valid", "image_valid")


def cohort_splits(cohort_rows, privacy, seed=42, ratios=(0.7, 0.15, 0.15)):
    """Patient-level split of the downloaded inventory, before any image is read."""
    studies = {}
    for row in cohort_rows:
        key = (row["PatientID"], row["StudyInstanceUID"])
        studies.setdefault(key, {})[row["Modality"]] = row["SeriesInstanceUID"]
    rows = [
        {
            "status": "complete",
            "issues": "[]",
            "patient_id": privacy.token("patient", patient),
            "study_instance_uid": privacy.token("study", study),
            "pet": privacy.token("series", series["PT"]),
            "ct": privacy.token("series", series["CT"]),
            "seg": privacy.token("series", series["SEG"]),
        }
        for (patient, study), series in sorted(studies.items())
    ]
    return make_splits(rows, seed=seed, ratios=ratios)


def body_box(valid, ct):
    body = valid & (ct > BODY_HU)
    if body.sum() < 1000:
        raise ValueError("Body region too small to crop")
    coords = np.nonzero(body)
    return [
        (max(int(c.min()) - CROP_MARGIN, 0), min(int(c.max()) + CROP_MARGIN + 1, n))
        for c, n in zip(coords, valid.shape, strict=True)
    ]


def model_grid_arrays(suv, ct, mask, known, spacing=(4.0, 4.0, 4.0)):
    """Resample to the model grid, crop to the body and cast the arrays as stored.

    Returns (images, stored, crop_zyx): the uncropped model-grid images from
    preprocess, the cropped arrays (float16 SUV, int16 CT, uint8 masks) and the box.
    """
    images, _ = preprocess(suv, ct, mask, known, list(spacing))
    arrays = {
        "suv": sitk.GetArrayFromImage(images["pet_recorded_units"]),
        "ct": sitk.GetArrayFromImage(images["ct_scaled"]),
        "mask": sitk.GetArrayFromImage(images["mask"]),
        "annotation_valid": sitk.GetArrayFromImage(images["annotation_valid"]),
        "image_valid": sitk.GetArrayFromImage(images["image_valid"]),
    }
    box = body_box(arrays["image_valid"] > 0, arrays["ct"])
    window = tuple(slice(a, b) for a, b in box)
    stored = {
        "suv": np.clip(arrays["suv"][window], 0, 6e4).astype(np.float16),
        "ct": np.clip(arrays["ct"][window], -1024, 3071).astype(np.int16),
    }
    for name in ("mask", "annotation_valid", "image_valid"):
        stored[name] = arrays[name][window].astype(np.uint8)
    return images, stored, box


def unlabelled_model_grid(suv, ct, spacing=(4.0, 4.0, 4.0)):
    """model_grid_arrays for a study without a reference segmentation.

    The empty mask only feeds the mask outputs; SUV, CT and image validity are the
    same as for a segmented study.
    """
    empty = sitk.Image(suv.GetSize(), sitk.sitkUInt8)
    empty.CopyInformation(suv)
    return model_grid_arrays(suv, ct, empty, empty, spacing)


def grid_record(grid):
    """JSON description of a SimpleITK grid, as stored in meta.json."""
    return {
        "size_xyz": list(grid.GetSize()),
        "spacing_xyz": list(grid.GetSpacing()),
        "origin_xyz": list(grid.GetOrigin()),
        "direction": list(grid.GetDirection()),
    }


def prepare_study(patient_dir, destination, partition, spacing=(4.0, 4.0, 4.0)):
    """Read one patient's CT/PT/SEG study and write the training arrays."""
    objects, _, _ = discover(patient_dir)
    pairs = [p for p in pair_studies(group_series(objects), objects) if p["status"] == "complete"]
    if len(pairs) != 1:
        raise ValueError(f"Expected one complete CT/PT/SEG study, found {len(pairs)}")
    selected = pairs[0]["selected"]
    header = pydicom.dcmread(selected["pet"]["objects"][0]["path"], stop_before_pixels=True)
    factor, suv_status, suv_details = suv_factor(header)
    if factor is None:
        raise ValueError(f"SUV conversion unavailable: {suv_status}")
    pet, frames = load_volume(selected["pet"])
    ct, _ = load_volume(selected["ct"])
    mask, known = load_mask(selected["seg"], pet, frames)
    suv = sitk.Cast(pet, sitk.sitkFloat32) * float(factor)
    images, stored, box = model_grid_arrays(suv, ct, mask, known, spacing)
    destination.mkdir(parents=True, exist_ok=False)
    for name in STORED_ARRAYS:
        np.save(destination / f"{name}.npy", stored[name])
    native_mask = sitk.GetArrayViewFromImage(mask)
    meta = {
        "partition": partition,
        "grid": grid_record(images["mask"]),
        "crop_zyx": box,
        "suv": {"factor": factor, **suv_details},
        "manufacturer": str(getattr(header, "Manufacturer", "")),
        "native_spacing_xyz": list(pet.GetSpacing()),
        "native_lesion_voxels": int(np.count_nonzero(native_mask)),
        "native_lesion_ml": float(np.count_nonzero(native_mask) * np.prod(pet.GetSpacing()) / 1000),
        "model_grid_lesion_voxels": int(sitk.GetArrayViewFromImage(images["mask"]).sum()),
    }
    if partition in EVALUATION_PARTITIONS:
        sitk.WriteImage(sitk.Cast(suv, sitk.sitkFloat32), str(destination / "native_suv.nii.gz"))
        sitk.WriteImage(mask, str(destination / "native_mask.nii.gz"), True)
        sitk.WriteImage(known, str(destination / "native_known.nii.gz"), True)
    (destination / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def study_assignments(root, privacy, splits):
    """Map each downloaded patient folder to (partition, pseudonym)."""
    partition_of = {
        row["patient_id"]: name for name, rows in splits["partitions"].items() for row in rows
    }
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        token = privacy.token("patient", folder.name)
        if token in partition_of:
            yield folder, token, partition_of[token]


def load_privacy(outputs):
    return Privacy.local(Path(outputs))
