"""Dataset-specific full native-PET threshold evaluation for reviewed TCIA v2 SEG."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

from petct.data.discovery import discover, group_series
from petct.data.pairing import pair_studies
from petct.data.privacy import Privacy
from petct.data.splits import validate_partitions
from petct.evaluation.baseline import predict, voxel_metrics
from petct.evaluation.lesions import lesion_metrics
from petct.imaging.preprocess import load_mask, load_volume


def write_projection_qa(values, target, prediction, spacing, path):
    """Whole-volume coronal/sagittal projections for technical review, not diagnosis."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 9), layout="constrained")
    for row, (axis, aspect, name) in enumerate(
        [(1, spacing[2] / spacing[0], "coronal"), (2, spacing[2] / spacing[1], "sagittal")]
    ):
        pet = values.max(axis=axis)
        for col, (array, title) in enumerate(
            [
                (pet, "PET MIP"),
                (target.max(axis=axis), "reference projection"),
                (prediction.max(axis=axis), "threshold prediction projection"),
            ]
        ):
            ax = axes[row, col]
            ax.imshow(
                array,
                origin="lower",
                aspect=aspect,
                cmap="magma" if col == 0 else "gray",
                vmin=0,
                vmax=max(float(np.percentile(pet, 99)), 1) if col == 0 else 1,
            )
            ax.set_title(f"{name}: {title}", fontsize=9)
            ax.axis("off")
    fig.suptitle("Native PET reference and fixed threshold; technical subset only")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def reviewed_seg(series):
    """Require the exact reviewed manual tumor category, never generic unknown SEG."""
    if len(series["objects"]) != 1:
        raise ValueError("Expected one reviewed SEG object")
    obj = series["objects"][0]
    ds = pydicom.dcmread(obj["path"], stop_before_pixels=True)
    if ds.SegmentationType != "BINARY" or len(ds.SegmentSequence) != 1:
        raise ValueError("Expected one binary tumor segment")
    segment = ds.SegmentSequence[0]
    codes = {
        (str(c.CodingSchemeDesignator), str(c.CodeValue))
        for c in segment.SegmentedPropertyTypeCodeSequence
    }
    if (
        str(segment.SegmentLabel) != "Tumor lesions"
        or str(segment.SegmentAlgorithmType) != "MANUAL"
        or ("SCT", "108369006") not in codes
    ):
        raise ValueError("SEG semantics differ from reviewed TCIA tumor protocol")
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--audit-highdicom", action="store_true")
    parser.add_argument("--tcia-v2-complete-tumor-protocol", action="store_true", required=True)
    args = parser.parse_args()
    raw = (args.outputs / "splits.json").read_bytes()
    split = json.loads(raw)
    validate_partitions(split["partitions"])
    if not (args.outputs / ".privacy_key").exists():
        raise ValueError("Existing inspection privacy key required")
    privacy = Privacy.local(args.outputs)
    objects, _, _ = discover(args.dataset_root)
    pairs = pair_studies(group_series(objects), objects)
    audit, scores = [], []
    for partition, rows in split["partitions"].items():
        for row in rows:
            matches = [
                p
                for p in pairs
                if privacy.token("patient", p["key"][0]) == row["patient_id"]
                and privacy.token("study", p["key"][1]) == row["study_instance_uid"]
            ]
            if len(matches) != 1 or matches[0]["status"] != "complete":
                raise ValueError("Complete frozen study not found")
            chosen = matches[0]["selected"]
            for name in ["pet", "ct", "seg"]:
                if privacy.token("series", chosen[name]["key"][2]) != row[name]:
                    raise ValueError("Frozen series mismatch")
            obj = reviewed_seg(chosen["seg"])
            pet, frames = load_volume(chosen["pet"])
            mask, _ = load_mask(chosen["seg"], pet, frames)
            target = sitk.GetArrayFromImage(mask)
            independent = None
            if args.audit_highdicom:
                import highdicom as hd

                seg = hd.seg.segread(obj["path"])
                if any(o["num_frames"] != 1 for o, _ in frames):
                    raise ValueError("Independent source-instance audit needs single-frame PET")
                reconstructed = seg.get_pixels_by_source_instance(
                    [o["SOPInstanceUID"] for o, _ in frames],
                    assert_missing_frames_are_empty=True,
                    combine_segments=True,
                    dtype=np.uint8,
                )
                if not np.array_equal(reconstructed, target):
                    raise ValueError("Independent SEG reconstruction disagrees")
                independent = {
                    "library": "highdicom",
                    "version": hd.__version__,
                    "exact_match": True,
                }
            record = {
                "study": row["study_instance_uid"],
                "partition": partition,
                "source_pet_planes": len(frames),
                "encoded_seg_planes": obj["num_frames"],
                "foreground_voxels": int(target.sum()),
                "independent_audit": independent,
                "reference_sha256": hashlib.sha256(target.tobytes()).hexdigest(),
            }
            audit.append(record)
            if partition != "test":
                continue
            values = sitk.GetArrayFromImage(pet)
            scale = float(np.percentile(values, 99))
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Positive finite PET p99 required")
            valid = np.ones(target.shape, np.uint8)
            prediction = predict(np.maximum(values, 0) / scale, valid)
            write_projection_qa(
                values,
                target,
                prediction,
                pet.GetSpacing(),
                args.outputs / "figures" / "baseline_native" / (row["study_instance_uid"] + ".png"),
            )
            scores.append(
                {
                    "study": row["study_instance_uid"],
                    "partition": "test",
                    "voxel_metrics": voxel_metrics(prediction, target, valid),
                    "lesion_metrics": lesion_metrics(prediction, target),
                    "p99_recorded_units": scale,
                    "spacing_xyz": pet.GetSpacing(),
                    "size_xyz": pet.GetSize(),
                    "pet_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
                    "prediction_sha256": hashlib.sha256(prediction.tobytes()).hexdigest(),
                }
            )
    result = {
        "schema_version": 1,
        "scope": "native_PET_complete_reference_subset_smoke",
        "benchmark_validated": False,
        "split_sha256": hashlib.sha256(raw).hexdigest(),
        "method": "PET_at_least_full_native_volume_p99_fixed_no_test_tuning",
        "annotation_policy": "TCIA_v2_all_avid_tumors_omitted_SEG_planes_are_background",
        "reference": "https://www.cancerimagingarchive.net/collection/psma-pet-ct-lesions/",
        "audit": audit,
        "test_scores": scores,
    }
    path = args.outputs / "reports" / "baseline_native.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(result)):
            raise ValueError("Existing native report differs; preserve before a new run")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
