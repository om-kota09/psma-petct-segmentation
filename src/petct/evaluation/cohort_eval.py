"""Native-grid scoring and radiomic agreement for the full-cohort experiment.

Predictions made on the 4 mm model grid are mapped back to each study's own
PET grid (linear interpolation of the probability, then a threshold), so
Dice and lesion detection are measured against the original manual masks,
not a resampled copy. Thresholds for both the U-Net and the SUV baseline are
chosen on validation patients and then applied unchanged to test patients.
"""

import math

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from scipy.stats import spearmanr

from petct.evaluation.baseline import voxel_metrics
from petct.evaluation.lesions import lesion_metrics
from petct.evaluation.radiomics import components, lesion_features
from petct.training.streaming import Case, predict_volume


def native_reference(folder):
    read = lambda name: sitk.ReadImage(str(folder / name))  # noqa: E731
    suv, mask, known = (
        read(n) for n in ("native_suv.nii.gz", "native_mask.nii.gz", "native_known.nii.gz")
    )
    return suv, mask, known


def native_probability(model, folder, modality, patch, reference):
    """Probability map on the study's native PET grid."""
    case = Case(folder, mmap=False)
    probability = predict_volume(model, case, modality, patch)
    grid = case.meta["grid"]
    full = np.zeros(tuple(reversed(grid["size_xyz"])), np.float32)
    full[tuple(slice(a, b) for a, b in case.meta["crop_zyx"])] = probability
    image = sitk.GetImageFromArray(full)
    image.SetSpacing(grid["spacing_xyz"])
    image.SetOrigin(grid["origin_xyz"])
    image.SetDirection(grid["direction"])
    mapped = sitk.Resample(
        image, reference, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0.0
    )
    return sitk.GetArrayFromImage(mapped)


def filter_components(prediction, suv, spacing_zyx, min_volume_ml=0.0, min_suvmax=0.0):
    """Keep predicted 26-connected components at least min_volume_ml large whose
    SUVmax reaches min_suvmax. Both floors are chosen on validation patients."""
    prediction = (np.asarray(prediction) > 0).astype(np.uint8)
    if min_volume_ml <= 0 and min_suvmax <= 0:
        return prediction
    labels = components(prediction)
    count = int(labels.max(initial=0))
    if count == 0:
        return prediction
    voxel_ml = float(np.prod(spacing_zyx)) / 1000.0
    volumes = np.bincount(labels.ravel(), minlength=count + 1)[1:] * voxel_ml
    peaks = np.asarray(ndimage.maximum(suv, labels, index=np.arange(1, count + 1)))
    keep = np.zeros(count + 1, bool)
    keep[1:] = (volumes >= min_volume_ml) & (peaks >= min_suvmax)
    return keep[labels].astype(np.uint8)


def case_scores(prediction, target, known):
    voxels = voxel_metrics(prediction, target, known)
    lesions = lesion_metrics(prediction, target)
    return {
        "dice": voxels["dice"],
        "precision": voxels["precision"],
        "recall": voxels["recall"],
        "reference_components": lesions["reference_components"],
        "matched_components": lesions["matched_components"],
        "false_positive_components": lesions["false_positives_per_scan"],
    }


def dice_on_volume(prediction, target):
    """Voxel Dice over the whole volume, ignoring which planes the SEG encodes.

    Returns the same keys as case_scores' voxel part, so summarize() works on it.
    """
    voxels = voxel_metrics(prediction, target, np.ones(np.shape(target), dtype=np.uint8))
    return {k: voxels[k] for k in ("dice", "precision", "recall")}


def summarize(rows, seed=0, resamples=2000):
    """Mean per-patient Dice with a patient bootstrap 95% CI, plus pooled detection."""
    dice = np.array(
        [r["dice"] if r["dice"] is not None else 0.0 for r in rows if r["reference_components"]]
    )
    rng = np.random.default_rng(seed)
    boot = (
        [dice[rng.integers(len(dice), size=len(dice))].mean() for _ in range(resamples)]
        if len(dice)
        else []
    )
    reference = sum(r["reference_components"] for r in rows)
    matched = sum(r["matched_components"] for r in rows)
    return {
        "patients": len(rows),
        "patients_with_lesions": int(len(dice)),
        "mean_dice": float(dice.mean()) if len(dice) else None,
        "median_dice": float(np.median(dice)) if len(dice) else None,
        "dice_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
        if boot
        else None,
        "lesion_sensitivity": matched / reference if reference else None,
        "false_positive_components_per_patient": float(
            np.mean([r["false_positive_components"] for r in rows])
        ),
        "mean_precision": float(
            np.nanmean([r["precision"] if r["precision"] is not None else np.nan for r in rows])
        ),
        "mean_recall": float(
            np.nanmean([r["recall"] if r["recall"] is not None else np.nan for r in rows])
        ),
    }


def patient_features(suv, mask, spacing_zyx):
    """Whole-body burden features commonly reported for PSMA PET."""
    voxel_ml = float(np.prod(spacing_zyx)) / 1000
    m = mask > 0
    count = int(components(m).max(initial=0)) if m.any() else 0
    return {
        "total_tumor_volume_ml": float(m.sum() * voxel_ml),
        "total_lesion_uptake": float(suv[m].sum() * voxel_ml) if m.any() else 0.0,
        "suv_max": float(suv[m].max()) if m.any() else 0.0,
        "suv_mean": float(suv[m].mean()) if m.any() else 0.0,
        "lesion_count": count,
    }


LESION_FEATURES = (
    "volume_ml",
    "suv_max",
    "suv_mean",
    "suv_peak",
    "total_lesion_uptake",
    "sphericity",
    "max_diameter_mm",
    "first_order_entropy",
    "glcm_joint_entropy",
    "glcm_contrast",
    "glcm_homogeneity",
)


def matched_lesion_pairs(suv, prediction, target, spacing_zyx):
    """Features of each reference lesion and the predicted component overlapping it most."""
    t_labels, p_labels = components(target > 0), components(prediction > 0)
    reference_rows = lesion_features(suv, target, spacing_zyx, labels=t_labels)
    best = {}
    for row in reference_rows:
        overlap = p_labels[(t_labels == row["component"]) & (p_labels > 0)]
        if overlap.size:
            best[row["component"]] = int(np.bincount(overlap).argmax())
    predicted = {
        r["component"]: r
        for r in lesion_features(suv, prediction, spacing_zyx, set(best.values()), p_labels)
    }
    pairs = [
        (row, predicted[best[row["component"]]])
        for row in reference_rows
        if row["component"] in best
    ]
    return pairs


def icc_a1(a, b):
    """ICC(2,1): two-way random effects, absolute agreement, single rater."""
    x = np.column_stack([a, b]).astype(float)
    x = x[np.isfinite(x).all(axis=1)]
    n, k = x.shape
    if n < 3:
        return None
    grand = x.mean()
    ms_rows = k * ((x.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    ms_cols = n * ((x.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    sse = ((x - x.mean(axis=1, keepdims=True) - x.mean(axis=0, keepdims=True) + grand) ** 2).sum()
    ms_err = sse / ((n - 1) * (k - 1))
    denominator = ms_rows + (k - 1) * ms_err + k * (ms_cols - ms_err) / n
    return float((ms_rows - ms_err) / denominator) if denominator else None


def agreement(reference, predicted):
    a, b = np.asarray(reference, float), np.asarray(predicted, float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if len(a) < 3:
        return {"n": int(len(a)), "icc": None, "spearman": None, "median_relative_difference": None}
    relative = np.abs(b - a) / np.where(np.abs(a) > 0, np.abs(a), np.nan)
    rho = spearmanr(a, b).statistic
    return {
        "n": int(len(a)),
        "icc": icc_a1(a, b),
        "spearman": None if math.isnan(rho) else float(rho),
        "median_relative_difference": float(np.nanmedian(relative))
        if np.isfinite(relative).any()
        else None,
    }
