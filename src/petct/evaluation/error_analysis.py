"""Descriptive native-grid errors and deterministic slice panels."""

import numpy as np
import SimpleITK as sitk

from petct.evaluation.baseline import voxel_metrics


def analyze(prediction, target, spacing):
    metrics = voxel_metrics(prediction, target, np.ones_like(target))
    fp = (prediction > 0) & (target == 0)
    fn = (prediction == 0) & (target > 0)
    labels = sitk.GetArrayFromImage(
        sitk.ConnectedComponent(sitk.GetImageFromArray(target.astype(np.uint8)), True)
    )
    counts = np.bincount(labels.ravel())[1:]
    components = []
    for i, count in enumerate(counts, 1):
        region = labels == i
        hit = int(np.count_nonzero(prediction[region]))
        components.append(
            {
                "id": i,
                "voxels": int(count),
                "volume_ml": float(count * np.prod(spacing) / 1000),
                "overlapping_predicted_voxels": hit,
                "voxel_recall": hit / int(count),
            }
        )
    selections = []
    for reason, mask in [("maximum_FP", fp), ("maximum_FN", fn)]:
        if mask.any():
            selections.append({"reason": reason, "z": int(mask.sum(axis=(1, 2)).argmax())})
    if components:
        ordered = sorted(components, key=lambda r: (r["voxels"], r["id"]))
        for reason, component in [
            ("smallest_reference", ordered[0]),
            ("largest_reference", ordered[-1]),
        ]:
            region = labels == component["id"]
            selections.append({"reason": reason, "z": int(region.sum(axis=(1, 2)).argmax())})
    if not selections:
        selections = [{"reason": "empty_masks_midplane", "z": target.shape[0] // 2}]
    return {
        "voxel_metrics": metrics,
        "reference_components": components,
        "selected_slices": selections,
        "missed_reference_components_no_overlap": sum(
            r["overlapping_predicted_voxels"] == 0 for r in components
        ),
    }


def panel(pet, ct, prediction, target, analysis, spacing, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selections = analysis["selected_slices"]
    fig, axes = plt.subplots(
        len(selections),
        6,
        figsize=(18, 3.5 * len(selections)),
        squeeze=False,
        constrained_layout=True,
    )
    vmax = max(float(np.percentile(pet, 99)), 1e-6)
    masks = [
        target > 0,
        prediction > 0,
        (prediction > 0) & (target == 0),
        (prediction == 0) & (target > 0),
    ]
    for row, selection in enumerate(selections):
        z = selection["z"]
        for col, ax in enumerate(axes[row]):
            ax.imshow(
                ct[z] if col == 1 else pet[z],
                cmap="gray" if col == 1 else "magma",
                vmin=-1000 if col == 1 else 0,
                vmax=1000 if col == 1 else vmax,
                aspect=spacing[1] / spacing[0],
                interpolation="nearest",
            )
            if col >= 2:
                overlay = np.zeros((*target[z].shape, 4))
                colors = [(0, 1, 0), (0, 1, 1), (1, 0, 0), (0, 0.5, 1)]
                overlay[..., :3] = colors[col - 2]
                overlay[..., 3] = masks[col - 2][z] * 0.7
                ax.imshow(overlay, aspect=spacing[1] / spacing[0], interpolation="nearest")
            ax.set_title(
                [
                    "PET recorded units",
                    "CT HU (alignment unverified)",
                    "Reference (green)",
                    "Prediction (cyan)",
                    "FP (red)",
                    "FN (blue)",
                ][col],
                fontsize=9,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        axes[row, 0].set_ylabel(f"{selection['reason']} / z={z}", fontsize=9)
    fig.suptitle(title + " | technical smoke; native axial array view", fontsize=12)
    fig.savefig(path, dpi=110)
    plt.close(fig)
