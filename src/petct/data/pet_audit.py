"""Conservative PET unit readiness; no SUV values are computed."""

from datetime import datetime

from petct.data.metadata import number


def radionuclide(pet):
    codes = {
        (c["scheme"], c["code"])
        for r in pet["radiopharmaceuticals"]
        for c in r["radionuclide_codes"]
    }
    known = {
        ("SRT", "C-111A1"): "18F",
        ("SRT", "C-131A3"): "68Ga",
        ("SCT", "77004003"): "18F",
        ("SCT", "35337001"): "68Ga",
    }
    values = {known[c] for c in codes if c in known}
    return next(iter(values)) if len(values) == 1 and len(codes) == 1 else "other_or_unknown"


def readiness(pet: dict) -> tuple[str, str]:
    units = pet["Units"]
    if not units:
        return "units_unknown", "Units_missing"
    if units == "GML":
        if pet["SUVType"] == "BW":
            return "already_suv", "GML_and_explicit_BW_scaling_still_requires_validation"
        return "requires_manual_review", "GML_does_not_establish_SUV_normalization"
    if units != "BQML":
        return "requires_manual_review", "unsupported_units_or_private_scaling"
    radios = pet["radiopharmaceuticals"]
    if len(radios) != 1:
        return "metadata_incomplete", "requires_one_unambiguous_radiopharmaceutical"
    radio = radios[0]
    if any(
        number(v) is None or number(v) <= 0
        for v in (
            pet["PatientWeight"],
            radio["RadionuclideTotalDose"],
            radio["RadionuclideHalfLife"],
            pet["RescaleSlope"],
        )
    ):
        return "metadata_incomplete", "missing_or_invalid_weight_dose_half_life_or_scale"
    if number(pet["RescaleIntercept"]) is None:
        return "metadata_incomplete", "rescale_intercept_missing"
    start, acquisition = radio["RadiopharmaceuticalStartDateTime"], pet["AcquisitionDateTime"]
    if not start or not acquisition:
        return "requires_manual_review", "date_time_and_midnight_ambiguity_requires_review"
    try:
        # Conservative supported subset: full second precision, same unambiguous date,
        # no timezone differences. Other valid DICOM DT encodings require review.
        injection = datetime.strptime(start, "%Y%m%d%H%M%S")
        scan = datetime.strptime(acquisition, "%Y%m%d%H%M%S")
        if scan < injection or (scan - injection).total_seconds() > 86400:
            raise ValueError("Ambiguous timing")
    except ValueError:
        return "requires_manual_review", "timing_not_supported_or_implausible"
    corrected = pet["CorrectedImage"] or []
    if isinstance(corrected, str):
        corrected = [corrected]
    if pet["DecayCorrection"] != "START" or not {"ATTN", "DECY"}.issubset(corrected):
        return "requires_manual_review", "decay_or_attenuation_correction_requires_review"
    return (
        "suvbw_computable",
        "metadata_candidate_only_validate_vendor_time_and_scale_before_conversion",
    )


def audit_pet(series: dict) -> dict:
    pets = [o["pet"] for o in series["objects"]]
    statuses = [readiness(p) for p in pets]
    stable = ("Units", "SUVType", "PatientWeight", "DecayCorrection", "radiopharmaceuticals")
    inconsistent = [key for key in stable if any(p[key] != pets[0][key] for p in pets)]
    status, reason = statuses[0]
    if inconsistent or len(set(statuses)) > 1:
        status, reason = "requires_manual_review", "inconsistent_series_quantitative_metadata"
    if any(o["num_frames"] > 1 for o in series["objects"]):
        status, reason = "requires_manual_review", "enhanced_PET_frame_quantitation_requires_review"
    return {
        "suv_readiness": status,
        "reason": reason,
        "inconsistent_fields": inconsistent,
        "radionuclide": radionuclide(pets[0])
        if len({radionuclide(p) for p in pets}) == 1
        else "inconsistent",
        "units": "inconsistent"
        if "Units" in inconsistent
        else pets[0]["Units"]
        if pets[0]["Units"] in {"BQML", "GML", "CNTS", "CPS", "NONE"}
        else "unknown_or_other",
        "metadata": pets[0],
    }
