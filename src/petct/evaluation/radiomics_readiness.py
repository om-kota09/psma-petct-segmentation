"""Record why radiomics extraction is deferred for the current technical models.

This is a feasibility report, not a PyRadiomics extractor or feature surrogate.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


def assess(patients, comparisons):
    """Require linked experiment/measurement evidence; never invent extracted features."""
    if not patients or not comparisons:
        raise ValueError("Completed patient measurements and comparisons required")
    indexed = {}
    for row in comparisons:
        key = (row["study"], row["modality"])
        if key in indexed:
            raise ValueError("Duplicate comparison")
        indexed[key] = row
    seen, result = set(), []
    for row in patients:
        key = (row["study"], row["model"])
        if key in seen:
            raise ValueError("Duplicate patient/model measurement")
        seen.add(key)
        comparison = indexed.get(key)
        if comparison is None or comparison["prediction_sha256"] != row["prediction_sha256"]:
            raise ValueError("Measurement prediction does not match comparison")
        if (
            row["scope"] != "technical_smoke_predicted_regions_not_confirmed_tumor"
            or comparison["scope"] != "three_patient_technical_smoke_not_generalizable"
            or row["tumor_burden_status"] != "not_established_predictions_not_validated_as_tumor"
        ):
            raise ValueError("This assessment applies only to the current unvalidated smoke masks")
        result.append(
            {
                "patient": row["patient"],
                "study": row["study"],
                "model": row["model"],
                "prediction_sha256": row["prediction_sha256"],
                "status": "deferred_no_features_extracted",
                "feature_count": 0,
                "feature_names": "[]",
                "shape_status": "deferred_no_validated_tumor_roi",
                "intensity_texture_status": "deferred_no_validated_tumor_roi_or_intensity_protocol",
                "pet_quantitation_status": row["suv_status"],
                "scope": "feasibility_assessment_not_radiomic_measurements",
            }
        )
    if seen != set(indexed):
        raise ValueError("Patient report does not cover the completed comparisons")
    return sorted(result, key=lambda r: (r["study"], r["model"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    folder = args.outputs / "reports"
    inputs, hashes = {}, {}
    for name in ("patient_metrics.csv", "modality_comparison.csv"):
        raw = (folder / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        inputs[name] = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    rows = assess(inputs["patient_metrics.csv"], inputs["modality_comparison.csv"])
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    evidence = {
        "status": "deferred_no_features_extracted",
        "source_sha256": hashes,
        "total_extracted_feature_values": 0,
        "feature_names": [],
        "pyradiomics_executed": False,
        "extraction_settings": None,
        "settings_status": "not_selected_until_roi_and_intensity_protocol_validated",
        "required_before_extraction": [
            "Reviewed tumor ROIs with adequate three-dimensional extent",
            "Explicit image units and modality-specific discretization protocol",
            "Frozen geometry, resampling, feature classes and software versions",
            "Synthetic/phantom checks and justified scientific analysis design",
        ],
    }
    pending = []
    for name, content in [
        ("radiomic_features.csv", stream.getvalue()),
        ("radiomics_readiness.json", json.dumps(evidence, indent=2) + "\n"),
    ]:
        path = folder / name
        if path.exists():
            with path.open(encoding="utf-8", newline="") as existing:
                if existing.read() != content:
                    raise ValueError("Existing radiomics assessment differs; preserve it")
        else:
            pending.append((path, content))
    for path, content in pending:
        with path.open("x", encoding="utf-8", newline="") as output:
            output.write(content)
    print(f"Assessed {len(rows)} study/model predictions; zero features extracted")


if __name__ == "__main__":
    main()
