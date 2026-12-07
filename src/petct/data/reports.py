"""Public-safe report schema; raw DICOM objects never pass directly to writers."""

import csv
import json
from collections import Counter
from pathlib import Path

from petct.data.metadata import PET_FIELDS, RADIO_FIELDS, number
from petct.data.pet_audit import audit_pet

SCHEMAS = {
    "dataset_manifest": [
        "patient_id",
        "study_instance_uid",
        "study_date",
        "series_instance_uid",
        "modality",
        "series_description",
        "frame_of_reference_uid",
        "num_instances",
        "rows",
        "columns",
        "num_slices_or_frames",
        "pixel_spacing_x",
        "pixel_spacing_y",
        "slice_spacing",
        "pet_units",
        "radionuclide",
        "manufacturer",
        "model_name",
        "referenced_series_uid",
        "seg_segment_count",
        "path",
        "issues",
    ],
    "pairing_audit": [
        "patient_id",
        "study_instance_uid",
        "status",
        "issues",
        "evidence",
        "pet",
        "ct",
        "seg",
    ],
    "geometry_audit": [
        "study_instance_uid",
        "series_instance_uid",
        "pair",
        "status",
        "reason",
        "details",
    ],
    "annotation_audit": [
        "study_instance_uid",
        "series_instance_uid",
        "segment_count",
        "segment_labels",
        "segmentation_type",
        "representation",
        "primary_vs_metastatic",
        "negative_representation",
        "frames_verified_on_source_grid",
        "frame_mapping",
        "pixel_observations",
        "references",
        "issues",
    ],
    "pet_metadata_audit": [
        "study_instance_uid",
        "series_instance_uid",
        "units",
        "radionuclide",
        "suv_readiness",
        "reason",
        "inconsistent_fields",
        "metadata_presence",
        "quantitative_values",
        "radiopharmaceuticals",
        "correction_metadata",
        "per_instance_numeric_metadata",
    ],
    "quality_audit": ["path", "issue"],
    "qa_audit": ["study_instance_uid", "status", "figure", "details"],
}


def write_csv(path: Path, rows: list[dict], fields: list[str]):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in row.items()
                }
            )


def tables(series, pairs, quality, privacy):
    output = {key: [] for key in SCHEMAS}
    token = privacy.token
    for item in series:
        obj = item["objects"][0]
        geo = item["geometry"]
        pet = audit_pet(item) if item["modality"] == "PT" else None
        output["dataset_manifest"].append(
            {
                "patient_id": token("patient", item["key"][0]),
                "study_instance_uid": token("study", item["key"][1]),
                "study_date": "present_redacted" if obj["date"] else "missing",
                "series_instance_uid": token("series", item["key"][2]),
                "modality": item["modality"]
                if item["modality"] in {"PT", "CT", "SEG"}
                else "other_or_missing",
                "series_description": token("description", obj["description"]),
                "frame_of_reference_uid": token("frame", geo["frame_of_reference"]),
                "num_instances": len(item["objects"]),
                "rows": obj["rows"],
                "columns": obj["columns"],
                "num_slices_or_frames": sum(o["num_frames"] for o in item["objects"]),
                # DICOM PixelSpacing = row spacing, column spacing.
                "pixel_spacing_x": geo["spacing"][1] if geo["spacing"] else None,
                "pixel_spacing_y": geo["spacing"][0] if geo["spacing"] else None,
                "slice_spacing": geo["slice_spacing"],
                "pet_units": pet["units"] if pet else None,
                "radionuclide": pet["radionuclide"] if pet else None,
                "manufacturer": token("manufacturer", obj["manufacturer"]),
                "model_name": token("model", obj["model"]),
                "referenced_series_uid": sorted(
                    {token("series", uid) for o in item["objects"] for uid in o["refs"]["series"]}
                ),
                "seg_segment_count": [len(o["segments"]) for o in item["objects"]]
                if item["modality"] == "SEG"
                else None,
                "path": [token("file", o["path"]) for o in item["objects"]],
                "issues": item["issues"],
            }
        )
        safe_geo = dict(geo)
        safe_geo["frame_of_reference"] = token("frame", geo["frame_of_reference"])
        output["geometry_audit"].append(
            {
                "study_instance_uid": token("study", item["key"][1]),
                "series_instance_uid": token("series", item["key"][2]),
                "pair": "within_series",
                "status": "valid_grid" if geo["valid"] else "ambiguous",
                "reason": geo["issues"],
                "details": safe_geo,
            }
        )
        if pet:
            numeric = {
                k: number(pet["metadata"][k])
                for k in (
                    "PatientWeight",
                    "RescaleSlope",
                    "RescaleIntercept",
                    "ActualFrameDuration",
                    "DecayFactor",
                    "DoseCalibrationFactor",
                )
            }
            radios = [
                {
                    "metadata_presence": {k: r[k] is not None for k in RADIO_FIELDS},
                    "label_token": token("tracer", r["Radiopharmaceutical"]),
                    "total_dose": number(r["RadionuclideTotalDose"]),
                    "half_life": number(r["RadionuclideHalfLife"]),
                }
                for r in pet["metadata"]["radiopharmaceuticals"]
            ]
            output["pet_metadata_audit"].append(
                {
                    "study_instance_uid": token("study", item["key"][1]),
                    "series_instance_uid": token("series", item["key"][2]),
                    **{
                        k: pet[k]
                        for k in (
                            "units",
                            "radionuclide",
                            "suv_readiness",
                            "reason",
                            "inconsistent_fields",
                        )
                    },
                    "metadata_presence": {k: pet["metadata"][k] is not None for k in PET_FIELDS},
                    "quantitative_values": numeric,
                    "radiopharmaceuticals": radios,
                    "correction_metadata": {
                        key: pet["metadata"][key]
                        if pet["metadata"][key] in allowed
                        else "unknown_or_other"
                        for key, allowed in {
                            "SUVType": {"BW", "BSA", "LBM", "IBW", "LBMJAMES128", "LBMJANMA"},
                            "DecayCorrection": {"START", "ADMIN", "NONE"},
                        }.items()
                    }
                    | {
                        "CorrectedImage": [
                            v
                            for v in (pet["metadata"]["CorrectedImage"] or [])
                            if v in {"ATTN", "DECY", "SCAT", "DTIM", "NORM", "RAN", "RADL", "DCAL"}
                        ]
                    },
                    "per_instance_numeric_metadata": [
                        {
                            "sop": token("sop", o["SOPInstanceUID"]),
                            "values": {k: number(o["pet"][k]) for k in numeric},
                            "presence": {k: o["pet"][k] is not None for k in PET_FIELDS},
                            "frame_scaling": [
                                {
                                    "frame": f["index"] + 1,
                                    "slope": f["slope"],
                                    "intercept": f["intercept"],
                                }
                                for f in o["frames"]
                            ],
                        }
                        for o in item["objects"]
                    ],
                }
            )
    for pair in pairs:
        study = token("study", pair["key"][1])
        output["pairing_audit"].append(
            {
                "patient_id": token("patient", pair["key"][0]),
                "study_instance_uid": study,
                "status": pair["status"],
                "issues": pair["issues"],
                "evidence": pair["evidence"],
                **{
                    m: token("series", pair["selected"][m]["key"][2])
                    if m in pair["selected"]
                    else None
                    for m in ("pet", "ct", "seg")
                },
            }
        )
        for comparison in pair["comparisons"]:
            output["geometry_audit"].append(
                {
                    "study_instance_uid": study,
                    "series_instance_uid": None,
                    "pair": comparison["pair"],
                    "status": comparison["status"],
                    "reason": comparison["reason"],
                    "details": {},
                }
            )
        segs = [s for s in pair["series"] if s["modality"] == "SEG"]
        if not segs:
            output["annotation_audit"].append(
                {
                    "study_instance_uid": study,
                    "series_instance_uid": None,
                    "segment_count": [],
                    "segment_labels": [],
                    "segmentation_type": None,
                    "representation": "no_SEG_discovered",
                    "primary_vs_metastatic": "not_inferred",
                    "negative_representation": "missing_SEG_does_not_establish_negative_study",
                    "frames_verified_on_source_grid": 0,
                    "frame_mapping": [],
                    "pixel_observations": [],
                    "references": [],
                    "issues": ["missing_seg"],
                }
            )
        for seg, reference in zip(segs, pair["references"], strict=True):
            obj = seg["objects"][0]
            output["annotation_audit"].append(
                {
                    "study_instance_uid": study,
                    "series_instance_uid": token("series", seg["key"][2]),
                    "segment_count": [len(o["segments"]) for o in seg["objects"]],
                    "segment_labels": [
                        {
                            "number": s["number"],
                            "label": token("label", s["label"]),
                            "property_code_tokens": [token("code", c) for c in s["property_codes"]],
                        }
                        for o in seg["objects"]
                        for s in o["segments"]
                    ],
                    "segmentation_type": obj["segmentation_type"]
                    if obj["segmentation_type"] in {"BINARY", "FRACTIONAL", "LABELMAP"}
                    else "unknown",
                    "representation": "single_segment_semantics_unverified"
                    if len(obj["segments"]) == 1
                    else "multiple_segments_semantics_unverified",
                    "primary_vs_metastatic": "not_inferred",
                    "negative_representation": "not_established_by_headers",
                    "frames_verified_on_source_grid": reference["frames_verified_on_source_grid"],
                    "frame_mapping": [
                        {
                            "seg_sop": token("sop", o["SOPInstanceUID"]),
                            "frame": f["index"] + 1,
                            "segment": f["segment"],
                            "origin": f["origin"],
                            "sources": [
                                {"sop": token("sop", r["sop"]), "frames": r["frames"]}
                                for r in f["sources"]
                            ],
                        }
                        for o in seg["objects"]
                        for f in o["frames"]
                    ],
                    "pixel_observations": [
                        {
                            "sop": token("sop", o["SOPInstanceUID"]),
                            "status": o.get("pixel_status", "not_decoded"),
                            "nonzero_samples": o.get("seg_nonzero_samples"),
                        }
                        for o in seg["objects"]
                    ],
                    "references": [token("series", uid) for uid in reference["source_series"]],
                    "issues": sorted(set(reference["issues"] + seg["issues"])),
                }
            )
    output["quality_audit"] = [
        {"path": token("file", q["path"]), "issue": q["issue"]} for q in quality
    ]
    return output


def summary(objects, series, pairs, stats, root_present, max_studies):
    def counts(values):
        return dict(sorted(Counter(values).items()))

    return {
        "scope": "local_discovery_only",
        "dataset_root_configured": root_present,
        "status": "local_metadata_inspected_real_data_review_required"
        if root_present
        else "dataset_not_configured",
        **stats,
        "patients_discovered": len({o["PatientID"] for o in objects if o["PatientID"]}),
        "studies_discovered": len(
            {(o["PatientID"], o["StudyInstanceUID"]) for o in objects if o["StudyInstanceUID"]}
        ),
        "studies_audited": len(pairs),
        "max_studies": max_studies,
        "series_counts_audited": counts(
            s["modality"] if s["modality"] in {"PT", "CT", "SEG"} else "other_or_missing"
            for s in series
        ),
        "complete_groups": sum(p["status"] == "complete" for p in pairs),
        "incomplete_groups": sum(p["status"] != "complete" for p in pairs),
        "pairing_status_counts": counts(p["status"] for p in pairs),
        "pet_units_audited": counts(audit_pet(s)["units"] for s in series if s["modality"] == "PT"),
        "radionuclides_audited": counts(
            audit_pet(s)["radionuclide"] for s in series if s["modality"] == "PT"
        ),
        "geometry_status_counts": counts(c["status"] for p in pairs for c in p["comparisons"]),
        "published_source_statistics_included": False,
        "pixel_integrity": "not_checked_unless_explicit_pixel_validation_requested",
        "anatomical_alignment": "not_established_by_metadata",
    }
