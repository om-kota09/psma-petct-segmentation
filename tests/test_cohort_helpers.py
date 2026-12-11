import importlib.util
from pathlib import Path

import numpy as np
import pytest

from petct.cohort import CROP_MARGIN, body_box, cohort_splits
from petct.data.privacy import Privacy

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_tcia_cohort.py"
spec = importlib.util.spec_from_file_location("download_tcia_cohort", SCRIPT)
downloader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(downloader)


def series(patient, study, modality):
    return {
        "PatientID": patient,
        "StudyInstanceUID": study,
        "SeriesInstanceUID": f"{patient}.{study}.{modality}",
        "Modality": modality,
    }


def full_study(patient, study):
    return [series(patient, study, m) for m in ("CT", "PT", "SEG")]


def test_choose_studies_keeps_one_complete_study_per_patient():
    inventory = (
        full_study("A", "1")
        + full_study("A", "2")
        + full_study("B", "1")
        + [series("C", "1", "CT"), series("C", "1", "PT")]  # no SEG
        + full_study("D", "1")
        + [series("D", "1", "CT")]  # duplicate CT makes the study ambiguous
    )
    chosen = downloader.choose_studies(inventory, seed=2026, limit=None)
    studies = {(r["PatientID"], r["StudyInstanceUID"]) for r in chosen}
    assert {p for p, _ in studies} == {"A", "B"}
    assert len(studies) == 2
    assert len(chosen) == 6
    assert downloader.choose_studies(inventory, seed=2026, limit=None) == chosen


def test_choose_studies_limit_samples_whole_patients():
    inventory = [row for p in "ABCDEF" for row in full_study(p, "1")]
    chosen = downloader.choose_studies(inventory, seed=7, limit=2)
    assert len({r["PatientID"] for r in chosen}) == 2
    assert len(chosen) == 6


def test_cohort_splits_are_patient_level_deterministic_and_pseudonymous():
    rows = [row for i in range(40) for row in full_study(f"PSMA_{i:03d}", f"study{i}")]
    privacy = Privacy(b"k" * 32)
    first = cohort_splits(rows, privacy, seed=42)
    assert first == cohort_splits(rows, privacy, seed=42)
    patients = {
        name: {r["patient_id"] for r in first["partitions"][name]}
        for name in ("train", "validation", "test")
    }
    assert sum(len(p) for p in patients.values()) == 40
    assert not patients["train"] & patients["validation"]
    assert not patients["train"] & patients["test"]
    assert not patients["validation"] & patients["test"]
    assert "PSMA_" not in str(first)


def test_body_box_crops_to_body_with_margin_and_clips_to_volume():
    shape = (40, 50, 60)
    valid = np.ones(shape, dtype=bool)
    ct = np.full(shape, -1000, dtype=np.int16)
    ct[10:20, 2:30, 30:59] = 0
    box = body_box(valid, ct)
    assert box == [
        (10 - CROP_MARGIN, 20 + CROP_MARGIN),
        (0, 30 + CROP_MARGIN),
        (30 - CROP_MARGIN, 60),
    ]


def test_body_box_rejects_volume_without_body():
    valid = np.ones((20, 20, 20), dtype=bool)
    ct = np.full((20, 20, 20), -1000, dtype=np.int16)
    with pytest.raises(ValueError, match="too small"):
        body_box(valid, ct)
