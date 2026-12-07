"""Native-grid visual QA only. Never resample, register, or write source pixels."""

import warnings
from pathlib import Path

import matplotlib
import numpy as np
from pydicom.pixels import iter_pixels, pixel_array

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from petct.data.geometry import same_plane


def read_frame(obj, frame):
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        image = pixel_array(obj["path"], index=frame["index"])
    if image.ndim != 2:
        raise ValueError("Only monochrome 2D frames supported for QA")
    return image.astype(float)


def validate_pixels(objects):
    """Decode one frame at a time; distinguish decoder failure from confirmed corruption."""
    rows = []
    for obj in objects:
        status = "pixels_valid"
        count = 0
        nonzero = 0
        try:
            with warnings.catch_warnings(record=True) as notices:
                warnings.simplefilter("always")
                for array in iter_pixels(obj["path"]):
                    count += 1
                    if array.shape != (obj["rows"], obj["columns"]) or not np.isfinite(array).all():
                        status = "invalid_pixel_dimensions_or_values"
                    if obj["modality"] == "SEG":
                        nonzero += int(np.count_nonzero(array))
                        if (
                            obj["segmentation_type"] == "BINARY"
                            and not np.isin(array, [0, 1]).all()
                        ):
                            status = "invalid_binary_seg_values"
                if notices:
                    status = "pixel_decode_warning_requires_review"
            if count != obj["num_frames"]:
                status = "pixel_frame_count_mismatch"
        except Exception as error:
            status = "pixel_decode_failed_" + type(error).__name__
        rows.append({"path": obj["path"], "issue": status})
        obj["pixel_status"] = status
        if obj["modality"] == "SEG":
            obj["seg_nonzero_samples"] = nonzero if status == "pixels_valid" else None
    return rows


def make_qa(pair: dict, directory: Path, privacy) -> dict:
    study = privacy.token("study", pair["key"][1])
    result = {
        "study_instance_uid": study,
        "status": "skipped",
        "figure": None,
        "details": "incomplete_or_ambiguous_pair",
    }
    if pair["status"] != "complete":
        return result
    chosen = pair["selected"]
    if any(o["segmentation_type"] != "BINARY" for o in chosen["seg"]["objects"]):
        result["details"] = "nonbinary_SEG_QA_not_supported"
        return result
    try:
        # Choose maximal nonzero-area SEG frame deterministically, retaining only one array.
        best = None
        for obj in chosen["seg"]["objects"]:
            for frame in obj["frames"]:
                mask = read_frame(obj, frame)
                if not np.isin(mask, [0, 1]).all():
                    raise ValueError("Invalid binary SEG")
                score = np.count_nonzero(mask)
                if best is None or score > best[0]:
                    best = score, obj, frame, mask
        if best is None:
            result["details"] = "SEG_has_no_frames"
            return result
        _, seg_obj, seg_frame, mask = best
        pet_planes = [
            (o, f)
            for o in chosen["pet"]["objects"]
            for f in o["frames"]
            if same_plane(seg_obj, seg_frame, o, f)
        ]
        if len(pet_planes) != 1:
            result["details"] = "no_unique_PET_plane_for_SEG"
            return result
        pet_obj, pet_frame = pet_planes[0]
        ct_planes = [(o, f) for o in chosen["ct"]["objects"] for f in o["frames"]]
        exact = [(o, f) for o, f in ct_planes if same_plane(seg_obj, seg_frame, o, f)]
        ct_overlay = len(exact) == 1
        if ct_overlay:
            ct_obj, ct_frame = exact[0]
        else:
            parallel = [
                (o, f)
                for o, f in ct_planes
                if f["origin"] is not None
                and f["orientation"] is not None
                and np.allclose(f["orientation"], seg_frame["orientation"], atol=1e-4, rtol=0)
            ]
            if not parallel:
                result["details"] = "no_parallel_CT_plane_QA_requires_viewer"
                return result
            normal = np.cross(seg_frame["orientation"][:3], seg_frame["orientation"][3:])
            ct_obj, ct_frame = min(
                parallel,
                key=lambda item: abs(
                    np.dot(np.array(item[1]["origin"]) - seg_frame["origin"], normal)
                ),
            )
        ct = read_frame(ct_obj, ct_frame)
        pet = read_frame(pet_obj, pet_frame)
        # Apply explicitly present DICOM linear display scale, never SUV normalization.
        if ct_frame["slope"] is not None and ct_frame["intercept"] is not None:
            ct = ct * ct_frame["slope"] + ct_frame["intercept"]
        if pet_frame["slope"] is not None and pet_frame["intercept"] is not None:
            pet = pet * pet_frame["slope"] + pet_frame["intercept"]
        fig, axes = plt.subplots(1, 5, figsize=(18, 4), layout="constrained")

        def show(ax, array, title, cmap="gray"):
            finite = array[np.isfinite(array)]
            lo, hi = np.percentile(finite, [1, 99]) if finite.size else (0, 1)
            ax.imshow(array, cmap=cmap, vmin=lo, vmax=max(hi, lo + 1e-6))
            ax.set_title(title, fontsize=10)
            ax.axis("off")

        show(
            axes[0],
            ct,
            "CT native plane" if ct_overlay else "CT nearest parallel plane (diagnostic)",
        )
        show(axes[1], pet, "PET native plane; units not assumed SUV", "magma")
        axes[2].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[2].set_title("Binary SEG frame", fontsize=10)
        axes[2].axis("off")
        show(axes[3], ct, "CT + SEG" if ct_overlay else "CT overlay withheld: different grid")
        if ct_overlay:
            axes[3].imshow(np.ma.masked_equal(mask, 0), cmap="autumn", alpha=0.5, vmin=0, vmax=1)
        show(axes[4], pet, "PET + SEG (verified source plane)", "magma")
        axes[4].imshow(np.ma.masked_equal(mask, 0), cmap="autumn", alpha=0.5, vmin=0, vmax=1)
        fig.suptitle(
            "QA ONLY | " + study + " | no resampling; anatomy requires review", fontsize=11
        )
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / (study + ".png")
        fig.savefig(target, dpi=120)
        plt.close(fig)
        result.update(
            status="created",
            figure=target.name,
            details="native_grid_overlays" if ct_overlay else "CT_overlay_withheld_diagnostic_only",
        )
    except Exception as error:
        plt.close("all")
        result.update(status="failed", details="QA_" + type(error).__name__)
    return result
