"""Per-lesion radiomic features from a binary mask on a PET SUV volume.

Feature definitions follow the Image Biomarker Standardisation Initiative
(IBSI) where one exists. Arrays are z/y/x and spacing is z/y/x in mm.

- Shape: volume, mesh surface area, sphericity, maximum 3D diameter,
  elongation and flatness (from the principal axes of the voxel coordinates).
- Uptake: SUVmax, SUVmean, SUVpeak (highest mean SUV in a 1 mL sphere centred
  on any lesion voxel) and total lesion uptake (SUVmean x volume).
- Intensity distribution and texture: first-order entropy, skewness and
  kurtosis, and a 3D grey-level co-occurrence matrix (13 directions, symmetric,
  averaged) on SUV discretized with a fixed bin width: contrast, homogeneity,
  joint energy, joint entropy and correlation.

Texture needs enough voxels to mean anything, so lesions smaller than
MIN_TEXTURE_VOXELS get NaN texture values rather than noisy numbers.
"""

import itertools
import math

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import convolve
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from skimage.measure import marching_cubes, mesh_surface_area

BIN_WIDTH_SUV = 0.5
MIN_TEXTURE_VOXELS = 27
PEAK_VOLUME_ML = 1.0
DIRECTIONS = [
    d
    for d in itertools.product((-1, 0, 1), repeat=3)
    if d > (0, 0, 0)  # one of each opposite pair: 13 directions
]


def components(mask):
    labels = sitk.ConnectedComponent(sitk.GetImageFromArray(mask.astype(np.uint8)), True)
    return sitk.GetArrayFromImage(labels)


def shape_features(roi, spacing):
    voxel_ml = float(np.prod(spacing)) / 1000.0
    volume_ml = roi.sum() * voxel_ml
    padded = np.pad(roi.astype(np.uint8), 1)
    vertices, faces, _, _ = marching_cubes(padded, 0.5, spacing=tuple(spacing))
    area = float(mesh_surface_area(vertices, faces))
    volume_mm3 = volume_ml * 1000.0
    sphericity = (36 * math.pi * volume_mm3**2) ** (1 / 3) / area if area else float("nan")
    try:
        hull = vertices[ConvexHull(vertices).vertices]
    except Exception:  # flat or tiny meshes
        hull = vertices
    diameter = float(pdist(hull).max()) if len(hull) > 1 else 0.0
    coords = np.argwhere(roi) * np.asarray(spacing)
    if len(coords) >= 3:
        eig = np.sort(np.linalg.eigvalsh(np.cov(coords.T)))[::-1]
        eig = np.clip(eig, 0, None)
        elongation = math.sqrt(eig[1] / eig[0]) if eig[0] > 0 else float("nan")
        flatness = math.sqrt(eig[2] / eig[0]) if eig[0] > 0 else float("nan")
    else:
        elongation = flatness = float("nan")
    return {
        "volume_ml": volume_ml,
        "surface_area_mm2": area,
        "sphericity": sphericity,
        "max_diameter_mm": diameter,
        "elongation": elongation,
        "flatness": flatness,
    }


def uptake_features(suv, roi, spacing, volume_ml):
    """SUVpeak is the IBSI global intensity peak: highest 1 mL sphere mean centred in the ROI."""
    values = suv[roi]
    radius = (3 * PEAK_VOLUME_ML * 1000 / (4 * math.pi)) ** (1 / 3)  # 6.2 mm
    reach = [int(math.ceil(radius / s)) for s in spacing]
    grid = np.meshgrid(
        *[np.arange(-r, r + 1) * s for r, s in zip(reach, spacing, strict=True)], indexing="ij"
    )
    kernel = (sum(g**2 for g in grid) <= radius**2).astype(float)
    local = convolve(suv.astype(float), kernel / kernel.sum(), mode="constant", cval=0.0)
    mean = float(values.mean())
    return {
        "suv_max": float(values.max()),
        "suv_mean": mean,
        "suv_peak": float(local[roi].max()),
        "total_lesion_uptake": mean * volume_ml,
    }


def first_order(values):
    bins = np.floor(values / BIN_WIDTH_SUV).astype(int)
    _, counts = np.unique(bins, return_counts=True)
    p = counts / counts.sum()
    std = values.std()
    centred = values - values.mean()
    return {
        "entropy": float(-(p * np.log2(p)).sum()),
        "skewness": float((centred**3).mean() / std**3) if std > 0 else float("nan"),
        "kurtosis": float((centred**4).mean() / std**4 - 3) if std > 0 else float("nan"),
    }


def glcm_features(suv, roi):
    """IBSI 3D GLCM, features averaged over 13 directions."""
    levels = np.full(suv.shape, -1, dtype=int)
    grey = np.floor(suv[roi] / BIN_WIDTH_SUV).astype(int)
    grey -= grey.min()
    levels[roi] = grey
    n = int(grey.max()) + 1
    if n < 2:
        return dict.fromkeys(
            ("contrast", "homogeneity", "joint_energy", "joint_entropy", "correlation"),
            float("nan"),
        )
    results = []
    i_idx, j_idx = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    for d in DIRECTIONS:
        a = levels[
            max(0, -d[0]) : levels.shape[0] - max(0, d[0]),
            max(0, -d[1]) : levels.shape[1] - max(0, d[1]),
            max(0, -d[2]) : levels.shape[2] - max(0, d[2]),
        ]
        b = levels[
            max(0, d[0]) : levels.shape[0] - max(0, -d[0]) or None,
            max(0, d[1]) : levels.shape[1] - max(0, -d[1]) or None,
            max(0, d[2]) : levels.shape[2] - max(0, -d[2]) or None,
        ]
        pair = (a >= 0) & (b >= 0)
        if not pair.any():
            continue
        m = np.zeros((n, n))
        np.add.at(m, (a[pair], b[pair]), 1)
        m = m + m.T
        p = m / m.sum()
        mu_i = (i_idx * p).sum()
        sigma = math.sqrt(((i_idx - mu_i) ** 2 * p).sum())
        nz = p[p > 0]
        results.append(
            {
                "contrast": float(((i_idx - j_idx) ** 2 * p).sum()),
                "homogeneity": float((p / (1 + np.abs(i_idx - j_idx))).sum()),
                "joint_energy": float((p**2).sum()),
                "joint_entropy": float(-(nz * np.log2(nz)).sum()),
                "correlation": float(((i_idx - mu_i) * (j_idx - mu_i) * p).sum() / sigma**2)
                if sigma > 0
                else float("nan"),
            }
        )
    return {k: float(np.mean([r[k] for r in results])) for k in results[0]}


def lesion_features(suv, mask, spacing, only=None, labels=None):
    """One feature row per 26-connected component of ``mask`` (or just the ``only`` labels)."""
    labels = components(mask) if labels is None else labels
    rows = []
    wanted = range(1, int(labels.max(initial=0)) + 1) if only is None else sorted(only)
    for label in wanted:
        roi_full = labels == label
        box = tuple(slice(s.min(), s.max() + 1) for s in np.nonzero(roi_full))
        pad = [int(math.ceil(7 / s)) + 1 for s in spacing]
        box = tuple(
            slice(max(b.start - p, 0), min(b.stop + p, n))
            for b, p, n in zip(box, pad, suv.shape, strict=True)
        )
        roi, local = roi_full[box], suv[box]
        row = {"component": label, "voxels": int(roi.sum())}
        row.update(shape := shape_features(roi, spacing))
        row.update(uptake_features(local, roi, spacing, shape["volume_ml"]))
        row.update({f"first_order_{k}": v for k, v in first_order(local[roi]).items()})
        texture = (
            glcm_features(local, roi)
            if row["voxels"] >= MIN_TEXTURE_VOXELS
            else dict.fromkeys(
                ("contrast", "homogeneity", "joint_energy", "joint_entropy", "correlation"),
                float("nan"),
            )
        )
        row.update({f"glcm_{k}": v for k, v in texture.items()})
        rows.append(row)
    return rows
