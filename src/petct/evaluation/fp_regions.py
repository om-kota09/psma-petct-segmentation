"""Where do false-positive components sit? A landmark-based description.

No organ segmentation is used. The lungs, found on CT as large air regions
enclosed by the body, give two landmarks along the patient axis (apex and
base). Each false-positive component is then placed in a coarse band:

  head_neck        above the lung apex
  thorax           between lung apex and lung base
  upper_abdomen    within UPPER_ABDOMEN_MM below the lung base
                   (liver, spleen, kidneys, adrenals, upper bowel)
  lower_abdomen_pelvis  further down (lower bowel, ureters, bladder, pelvic nodes)

It is also tagged by CT density (bone vs soft tissue), by whether it lies next
to a reference lesion, and by its size and SUVmax. These bands are anatomical
approximations, not organ labels.
"""

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from petct.evaluation.radiomics import components

UPPER_ABDOMEN_MM = 150.0
LUNG_AIR_HU = -400.0
TABLE_MIN_WIDTH_MM = 250.0
LUNG_MIN_ML = 300.0
LUNG_MIN_AREA_CM2 = 80.0
LUNG_PEAK_FRACTION = 0.05
LUNG_REBOUND = 1.5
BONE_HU = 250.0
ADJACENT_MM = 10.0
REGIONS = ("head_neck", "thorax", "upper_abdomen", "lower_abdomen_pelvis", "unknown")


def native_ct(case, reference):
    """The cropped 4 mm CT mapped onto the native PET grid (air outside the crop)."""
    grid = case.meta["grid"]
    full = np.full(tuple(reversed(grid["size_xyz"])), -1024.0, np.float32)
    full[tuple(slice(a, b) for a, b in case.meta["crop_zyx"])] = np.asarray(case.arrays["ct"])
    image = sitk.GetImageFromArray(full)
    image.SetSpacing(grid["spacing_xyz"])
    image.SetOrigin(grid["origin_xyz"])
    image.SetDirection(grid["direction"])
    mapped = sitk.Resample(
        image, reference, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, -1024.0
    )
    return sitk.GetArrayFromImage(mapped)


def lung_slices(ct, spacing_zyx):
    """(lowest, highest) axial slice index covered by the lungs, or None.

    Air (HU < LUNG_AIR_HU) that does not touch the border of its axial slice is
    enclosed. A wide, flat enclosed slab (wider than TABLE_MIN_WIDTH_MM and under
    a third as tall) is the hollow table and is dropped; each lung is narrower
    than that and taller than it is wide. Enclosed air is grouped in 3D;
    a group is lung if it holds at least LUNG_MIN_ML, is at least
    LUNG_MIN_AREA_CM2 across on its widest slice, and does not reach either end of
    the scan. The lung range is walked out from the widest
    slice and stops where the area falls below LUNG_PEAK_FRACTION of the peak or
    rises again by LUNG_REBOUND after a dip, which drops stomach and bowel gas
    joined to the lungs through the blurred 4 mm CT.
    """
    enclosed = np.zeros(ct.shape, bool)
    for z in range(ct.shape[0]):
        labels, count = ndimage.label(ct[z] < LUNG_AIR_HU)
        if count == 0:
            continue
        border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
        inside = np.ones(count + 1, bool)
        inside[border] = False
        inside[0] = False
        for index, box in enumerate(ndimage.find_objects(labels), start=1):
            height = (box[0].stop - box[0].start) * spacing_zyx[1]
            width = (box[1].stop - box[1].start) * spacing_zyx[2]
            if width > TABLE_MIN_WIDTH_MM and height < width / 3:
                inside[index] = False  # wide, flat slab: the hollow table
        enclosed[z] = inside[labels]
    labels, count = ndimage.label(enclosed)
    if count == 0:
        return None
    voxel_ml = float(np.prod(spacing_zyx)) / 1000.0
    pixel_cm2 = spacing_zyx[1] * spacing_zyx[2] / 100.0
    keep = []
    for index, box in enumerate(ndimage.find_objects(labels), start=1):
        if box[0].start == 0 or box[0].stop == ct.shape[0]:
            continue  # reaches an end of the scan: the hollow table, not lung
        part = labels[box] == index
        widest = part.sum(axis=(1, 2)).max() * pixel_cm2
        if part.sum() * voxel_ml >= LUNG_MIN_ML and widest >= LUNG_MIN_AREA_CM2:
            keep.append(index)
    if not keep:
        return None
    area = np.isin(labels, keep).sum(axis=(1, 2))
    peak = int(np.argmax(area))
    return _walk(area, peak, -1), _walk(area, peak, 1)


def _walk(area, peak, step):
    """Walk away from the peak until the area is tiny or starts rising again."""
    floor = LUNG_PEAK_FRACTION * area[peak]
    position, lowest = peak, area[peak]
    while 0 <= position + step < len(area):
        nxt = area[position + step]
        if nxt < floor or nxt > LUNG_REBOUND * lowest + floor:
            break
        position += step
        lowest = min(lowest, nxt)
    return position


def region_of(z_mm, apex_mm, base_mm):
    """Band for a component centre; z grows towards the head (DICOM patient axis)."""
    if apex_mm is None:
        return "unknown"
    if z_mm > apex_mm:
        return "head_neck"
    if z_mm >= base_mm:
        return "thorax"
    if z_mm >= base_mm - UPPER_ABDOMEN_MM:
        return "upper_abdomen"
    return "lower_abdomen_pelvis"


def false_positive_components(prediction, target, suv, ct, reference_image):
    """One record per predicted component that touches no reference lesion."""
    spacing = tuple(reversed(reference_image.GetSpacing()))
    labels = components(prediction)
    count = int(labels.max(initial=0))
    if count == 0:
        return []
    index = np.arange(1, count + 1)
    touches = np.asarray(ndimage.maximum(target > 0, labels, index)) > 0
    sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    peaks = np.asarray(ndimage.maximum(suv, labels, index))
    ct_mean = np.asarray(ndimage.mean(ct, labels, index))
    centres = ndimage.center_of_mass(np.ones_like(labels), labels, index)
    if (target > 0).any():
        distance = ndimage.distance_transform_edt(target == 0, sampling=spacing)
        nearest = np.asarray(ndimage.minimum(distance, labels, index))
    else:
        nearest = np.full(count, np.inf)
    run = lung_slices(ct, spacing)
    z_mm = lambda z: reference_image.TransformContinuousIndexToPhysicalPoint(  # noqa: E731
        (0.0, 0.0, float(z))
    )[2]
    apex_mm = base_mm = None
    if run is not None:
        apex_mm, base_mm = sorted((z_mm(run[0]), z_mm(run[1])), reverse=True)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    records = []
    for i in range(count):
        if touches[i]:
            continue
        records.append(
            {
                "region": region_of(z_mm(centres[i][0]), apex_mm, base_mm),
                "bone": bool(ct_mean[i] >= BONE_HU),
                "adjacent_to_lesion": bool(nearest[i] <= ADJACENT_MM),
                "volume_ml": float(sizes[i] * voxel_ml),
                "suv_max": float(peaks[i]),
            }
        )
    return records


def summarize_false_positives(records_by_case):
    """Share of false-positive components per band and tag, pooled over patients."""
    flat = [r for records in records_by_case for r in records]
    total = len(flat)
    share = lambda n: n / total if total else None  # noqa: E731
    patients = len(records_by_case)
    return {
        "patients": patients,
        "components": total,
        "per_patient": total / patients if patients else None,
        "region_share": {k: share(sum(r["region"] == k for r in flat)) for k in REGIONS},
        "bone_share": share(sum(r["bone"] for r in flat)),
        "adjacent_to_lesion_share": share(sum(r["adjacent_to_lesion"] for r in flat)),
        "under_0_5_ml_share": share(sum(r["volume_ml"] < 0.5 for r in flat)),
        "suv_max_over_10_share": share(sum(r["suv_max"] > 10 for r in flat)),
        "median_volume_ml": float(np.median([r["volume_ml"] for r in flat])) if flat else None,
        "median_suv_max": float(np.median([r["suv_max"] for r in flat])) if flat else None,
    }
