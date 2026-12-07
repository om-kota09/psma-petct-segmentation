"""Conservative physical-space preprocessing for the inspected CT/PT/SEG subset."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from petct.data.discovery import discover, group_series
from petct.data.geometry import same_plane
from petct.data.pairing import pair_studies
from petct.data.privacy import Privacy
from petct.data.splits import validate_partitions
from petct.visualization.qa import read_frame


def image_from_array(array, frame, spacing_z):
    image = sitk.GetImageFromArray(array)
    x, y = np.array(frame["orientation"]).reshape(2, 3)
    image.SetDirection(np.column_stack((x, y, np.cross(x, y))).ravel().tolist())
    image.SetOrigin(frame["origin"])
    image.SetSpacing([frame["spacing"][1], frame["spacing"][0], spacing_z])
    return image


def load_volume(series):
    geometry = series["geometry"]
    if not geometry["valid"] or not geometry["slice_spacing"]:
        raise ValueError("Regular multi-slice geometry is required")
    frames = [(o, f) for o in series["objects"] for f in o["frames"]]
    normal = np.cross(frames[0][1]["orientation"][:3], frames[0][1]["orientation"][3:])
    frames.sort(key=lambda item: np.dot(item[1]["origin"], normal))
    volume = np.empty(
        (len(frames), int(frames[0][0]["rows"]), int(frames[0][0]["columns"])), np.float32
    )
    for index, (obj, frame) in enumerate(frames):
        slope, intercept = frame["slope"], frame["intercept"]
        if slope is None or intercept is None or not np.isfinite([slope, intercept]).all():
            raise ValueError("Explicit finite DICOM linear scaling is required")
        if slope <= 0:
            raise ValueError("Nonpositive intensity slope requires review")
        volume[index] = read_frame(obj, frame) * slope + intercept
    if not np.isfinite(volume).all():
        raise ValueError("Nonfinite scaled pixels")
    return image_from_array(volume, frames[0][1], geometry["slice_spacing"]), frames


def load_mask(series, pet, pet_frames):
    mask = np.zeros(tuple(reversed(pet.GetSize())), np.uint8)
    known = np.zeros_like(mask)
    for obj in series["objects"]:
        if obj["segmentation_type"] != "BINARY" or len(obj["segments"]) != 1:
            raise ValueError("Only single-segment binary SEG is supported")
        for frame in obj["frames"]:
            matches = [i for i, (o, f) in enumerate(pet_frames) if same_plane(obj, frame, o, f)]
            if len(matches) != 1 or known[matches[0]].any():
                raise ValueError("SEG source plane must map uniquely without duplicates")
            pixels = read_frame(obj, frame)
            if not np.isin(pixels, [0, 1]).all():
                raise ValueError("Nonbinary mask")
            mask[matches[0]] = pixels
            known[matches[0]] = 1
    outputs = [sitk.GetImageFromArray(array) for array in (mask, known)]
    for image in outputs:
        image.CopyInformation(pet)
    return outputs


def target_grid(pet, spacing):
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or min(spacing) <= 0:
        raise ValueError("Three positive finite spacing values required")
    corners = np.array(
        [
            pet.TransformIndexToPhysicalPoint(index)
            for index in itertools.product(*[(0, n - 1) for n in pet.GetSize()])
        ]
    )
    low, high = corners.min(axis=0), corners.max(axis=0)
    size = np.ceil((high - low) / spacing).astype(int) + 1
    if np.prod(size.astype(float)) > 100_000_000:
        raise ValueError("Target exceeds the 100 million voxel memory guard")
    grid = sitk.Image(size.tolist(), sitk.sitkFloat32)
    grid.SetOrigin(low.tolist())
    grid.SetSpacing(spacing.tolist())
    return grid


def resample(image, grid, labels=False, outside=0):
    return sitk.Resample(
        image,
        grid,
        sitk.Transform(3, sitk.sitkIdentity),
        sitk.sitkNearestNeighbor if labels else sitk.sitkLinear,
        outside,
        sitk.sitkUInt8 if labels else sitk.sitkFloat32,
    )


def preprocess(pet, ct, mask, known, spacing):
    """Return aligned images plus explicit image/annotation validity masks."""
    for image in (mask, known):
        if (image.GetSize(), image.GetOrigin(), image.GetSpacing(), image.GetDirection()) != (
            pet.GetSize(),
            pet.GetOrigin(),
            pet.GetSpacing(),
            pet.GetDirection(),
        ):
            raise ValueError("Native mask must match the PET grid")
        if not np.isin(sitk.GetArrayViewFromImage(image), [0, 1]).all():
            raise ValueError("Masks must be binary")
    if np.any((sitk.GetArrayViewFromImage(mask) > 0) & (sitk.GetArrayViewFromImage(known) == 0)):
        raise ValueError("Positive mask outside annotation support")
    grid = target_grid(pet, spacing)
    images = {
        "pet_recorded_units": resample(pet, grid),
        "ct_scaled": resample(ct, grid, outside=-1024),
        "mask": resample(mask, grid, True),
        "annotation_valid": resample(known, grid, True),
    }
    supports = []
    for image in (pet, ct):
        ones = sitk.Image(image.GetSize(), sitk.sitkUInt8) + 1
        ones.CopyInformation(image)
        supports.append(sitk.GetArrayFromImage(resample(ones, grid, True)).astype(bool))
    valid = supports[0] & supports[1]
    if not valid.any():
        raise ValueError("No PET/CT physical overlap")
    images["image_valid"] = sitk.GetImageFromArray(valid.astype(np.uint8))
    images["image_valid"].CopyInformation(grid)
    pet_array = sitk.GetArrayFromImage(images["pet_recorded_units"])
    scale = float(np.percentile(pet_array[valid], 99))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("PET normalization requires positive finite 99th percentile")
    for name, array in {
        "pet_normalized": np.maximum(pet_array, 0) / scale,
        "ct_normalized": (np.clip(sitk.GetArrayFromImage(images["ct_scaled"]), -1000, 1000) + 1000)
        / 2000,
    }.items():
        array[~valid] = 0
        images[name] = sitk.GetImageFromArray(array.astype(np.float32))
        images[name].CopyInformation(grid)
    metadata = {
        "spacing_mm": grid.GetSpacing(),
        "size_xyz": grid.GetSize(),
        "direction": grid.GetDirection(),
        "origin_lps_mm": grid.GetOrigin(),
        "pet_normalization_p99": scale,
        "image_overlap_fraction": float(valid.mean()),
        "source_positive_voxels": int(np.count_nonzero(sitk.GetArrayViewFromImage(mask))),
        "target_positive_voxels": int(np.count_nonzero(sitk.GetArrayViewFromImage(images["mask"]))),
        "training_ready": False,
        "anatomical_alignment": "requires_visual_review",
        "pet_units": "recorded_units_not_SUV",
        "unencoded_seg_planes": "unknown",
    }
    if metadata["source_positive_voxels"] and not metadata["target_positive_voxels"]:
        raise ValueError("Resampling removed all positive mask voxels")
    return images, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--spacing", type=float, nargs=3, required=True)
    args = parser.parse_args()
    split_bytes = (args.outputs / "splits.json").read_bytes()
    splits = json.loads(split_bytes)
    validate_partitions(splits["partitions"])
    if not (args.outputs / ".privacy_key").exists():
        raise ValueError("Existing inspection privacy key required")
    privacy = Privacy.local(args.outputs)
    objects, _, _ = discover(args.dataset_root)
    pairs = pair_studies(group_series(objects), objects)
    destination = args.outputs / "preprocessed"
    destination.mkdir(exist_ok=False)
    for partition, rows in splits["partitions"].items():
        for row in rows:
            matches = [
                p
                for p in pairs
                if privacy.token("study", p["key"][1]) == row["study_instance_uid"]
                and privacy.token("patient", p["key"][0]) == row["patient_id"]
            ]
            if len(matches) != 1 or matches[0]["status"] != "complete":
                raise ValueError("Frozen split cannot be resolved to a complete local study")
            selected = matches[0]["selected"]
            for name in ("pet", "ct", "seg"):
                if privacy.token("series", selected[name]["key"][2]) != row[name]:
                    raise ValueError("Frozen series identity mismatch")
            pet, frames = load_volume(selected["pet"])
            ct, _ = load_volume(selected["ct"])
            mask, known = load_mask(selected["seg"], pet, frames)
            images, metadata = preprocess(pet, ct, mask, known, args.spacing)
            folder = destination / row["study_instance_uid"]
            folder.mkdir()
            for name, image in images.items():
                sitk.WriteImage(image, str(folder / (name + ".nii.gz")))
            metadata.update(
                {
                    "partition": partition,
                    "study": row["study_instance_uid"],
                    "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
                    "SimpleITK_version": sitk.Version_VersionString(),
                }
            )
            (folder / "provenance.json").write_text(
                json.dumps(metadata, indent=2), encoding="utf-8"
            )
            print(json.dumps(metadata))


if __name__ == "__main__":
    main()
