"""Fixed normalized-PET threshold baseline, with explicit partial-label scoring."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from petct.data.splits import validate_partitions
from petct.training.patches import read_inputs


def voxel_metrics(prediction, target, valid):
    """Score known voxels only; undefined denominators remain null, not perfect."""
    if prediction.shape != target.shape or target.shape != valid.shape or target.ndim != 3:
        raise ValueError("Expected equal 3D shapes")
    if any(not np.isin(a, [0, 1]).all() for a in (prediction, target, valid)):
        raise ValueError("Prediction, target and validity must be binary")
    p, t, v = prediction.astype(bool), target.astype(bool), valid.astype(bool)
    tp = int(np.count_nonzero(p & t & v))
    fp = int(np.count_nonzero(p & ~t & v))
    fn = int(np.count_nonzero(~p & t & v))
    tn = int(np.count_nonzero(~p & ~t & v))

    def ratio(n, d):
        return n / d if d else None

    return {
        "tp": tp,
        "fp_voxels": fp,
        "fn": fn,
        "tn": tn,
        "scored_voxels": int(v.sum()),
        "dice": ratio(2 * tp, 2 * tp + fp + fn),
        "iou": ratio(tp, tp + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
    }


def predict(pet, image_valid, threshold=1.0):
    """Threshold only image inputs; no annotation mask enters prediction."""
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Threshold must be positive and finite")
    if pet.ndim != 3 or pet.shape != image_valid.shape or not np.isfinite(pet).all():
        raise ValueError("Expected finite PET and matching 3D validity")
    if not np.isin(image_valid, [0, 1]).all():
        raise ValueError("Image validity must be binary")
    return ((pet >= threshold) & (image_valid > 0)).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    # Fix the protocol before accessing held-out labels; no test-set threshold search.
    threshold = 1.0
    split_bytes = (args.outputs / "splits.json").read_bytes()
    split_hash = hashlib.sha256(split_bytes).hexdigest()
    split = json.loads(split_bytes)
    validate_partitions(split["partitions"])
    records = []
    for row in sorted(split["partitions"]["test"], key=lambda r: r["study_instance_uid"]):
        folder = args.outputs / "preprocessed" / row["study_instance_uid"]
        provenance_bytes = (folder / "provenance.json").read_bytes()
        provenance = json.loads(provenance_bytes)
        if (
            provenance.get("split_sha256") != split_hash
            or provenance.get("partition") != "test"
            or provenance.get("study") != row["study_instance_uid"]
        ):
            raise ValueError("Preprocessing does not match frozen test identities")
        if not args.smoke_test:
            raise ValueError("Only smoke evaluation supported until complete labels are validated")
        arrays = read_inputs(folder)
        prediction = predict(arrays["pet_normalized"], arrays["image_valid"], threshold)
        valid = (arrays["annotation_valid"] > 0) & (arrays["image_valid"] > 0)
        metrics = voxel_metrics(prediction, arrays["mask"], valid)
        records.append(
            {
                "study": row["study_instance_uid"],
                "patient": row["patient_id"],
                "metrics_on_known_voxels_only": metrics,
                "scored_fraction_of_grid": float(valid.mean()),
                "predicted_positive_voxels_in_image_support": int(prediction.sum()),
                "lesion_sensitivity": None,
                "false_positives_per_scan": None,
                "lesion_metric_status": "unavailable_incomplete_annotation_semantics",
                "prediction_sha256": hashlib.sha256(prediction.tobytes()).hexdigest(),
                "source_array_sha256": {
                    n: hashlib.sha256(a.tobytes()).hexdigest() for n, a in arrays.items()
                },
                "provenance_sha256": hashlib.sha256(provenance_bytes).hexdigest(),
            }
        )
    result = {
        "schema_version": 1,
        "method": "fixed_normalized_PET_greater_equal_1",
        "threshold": threshold,
        "threshold_units": "per_volume_p99_normalized_not_SUV",
        "threshold_selection": "fixed_before_test_scoring_not_tuned",
        "scope": "partial_annotation_technical_smoke_only",
        "benchmark_validated": False,
        "split_sha256": split_hash,
        "numpy_version": np.__version__,
        "test_studies": len(records),
        "records": records,
    }
    path = args.outputs / "reports" / "baseline_smoke.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise ValueError("Existing baseline report differs; preserve it before a new run")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(
        json.dumps(
            {
                "scope": result["scope"],
                "test_studies": len(records),
                "metrics": [r["metrics_on_known_voxels_only"] for r in records],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
