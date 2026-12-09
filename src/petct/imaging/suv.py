"""Body-weight SUV conversion factor from PET DICOM headers.

SUVbw = activity concentration [Bq/mL] * body weight [g] / decay-corrected
injected dose [Bq]. The scanners in PSMA-PET-CT-Lesions store activity in
BQML with decay correction to the series start (DecayCorrection = START), so
the injected dose is decayed from injection time to the series time.

Anything the conversion cannot trust returns a factor of None with a reason,
rather than a guessed value.
"""

import math
from datetime import datetime, timedelta

MAX_UPTAKE = timedelta(hours=6)


def _datetime(date, time):
    if not date or not time:
        return None
    text = str(time).split(".")[0].ljust(6, "0")
    return datetime.strptime(str(date)[:8] + text[:6], "%Y%m%d%H%M%S")


def tracer_from_half_life(seconds):
    if abs(seconds - 6586) < 60:
        return "18F"
    if abs(seconds - 4062) < 60:
        return "68Ga"
    return "unknown"


def suv_factor(ds):
    """Return (factor, status, details) for one PET series' header dataset."""
    details = {}
    if str(getattr(ds, "Units", "")).upper() != "BQML":
        return None, "units_not_bqml", details
    if str(getattr(ds, "DecayCorrection", "")).upper() != "START":
        return None, "decay_correction_not_start", details
    weight = float(getattr(ds, "PatientWeight", 0) or 0)
    sequence = getattr(ds, "RadiopharmaceuticalInformationSequence", None)
    if not sequence or weight <= 0:
        return None, "missing_weight_or_radiopharmaceutical", details
    info = sequence[0]
    dose = float(getattr(info, "RadionuclideTotalDose", 0) or 0)
    half_life = float(getattr(info, "RadionuclideHalfLife", 0) or 0)
    if dose <= 0 or half_life <= 0:
        return None, "missing_dose_or_half_life", details
    start = getattr(info, "RadiopharmaceuticalStartDateTime", None)
    injected = (
        _datetime(str(start)[:8], str(start)[8:])
        if start
        else _datetime(
            getattr(ds, "SeriesDate", None), getattr(info, "RadiopharmaceuticalStartTime", None)
        )
    )
    reference = _datetime(getattr(ds, "SeriesDate", None), getattr(ds, "SeriesTime", None))
    if injected is None or reference is None:
        return None, "missing_injection_or_series_time", details
    uptake = reference - injected
    details = {
        "uptake_minutes": round(uptake.total_seconds() / 60, 1),
        "tracer": tracer_from_half_life(half_life),
        "weight_kg": weight,
        "dose_mbq": round(dose / 1e6, 1),
    }
    if not timedelta(0) < uptake < MAX_UPTAKE:
        return None, "implausible_uptake_time", details
    decayed = dose * math.pow(2.0, -uptake.total_seconds() / half_life)
    return weight * 1000.0 / decayed, "ok", details
