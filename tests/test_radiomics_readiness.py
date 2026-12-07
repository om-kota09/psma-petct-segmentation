import pytest

from petct.evaluation.radiomics_readiness import assess


def evidence():
    return [
        {
            "patient": "p",
            "study": "s",
            "model": "pet",
            "prediction_sha256": "h",
            "scope": "technical_smoke_predicted_regions_not_confirmed_tumor",
            "tumor_burden_status": "not_established_predictions_not_validated_as_tumor",
            "suv_status": "unavailable",
        }
    ], [
        {
            "study": "s",
            "modality": "pet",
            "prediction_sha256": "h",
            "scope": "three_patient_technical_smoke_not_generalizable",
        }
    ]


def test_explicit_deferral_does_not_manufacture_features():
    rows = assess(*evidence())
    assert len(rows) == 1
    assert rows[0]["feature_count"] == 0
    assert rows[0]["feature_names"] == "[]"
    assert rows[0]["status"] == "deferred_no_features_extracted"


def test_reject_stale_prediction_hash():
    patients, comparisons = evidence()
    patients[0]["prediction_sha256"] = "changed"
    with pytest.raises(ValueError, match="does not match"):
        assess(patients, comparisons)


def test_reject_duplicate_and_incomplete_evidence():
    patients, comparisons = evidence()
    with pytest.raises(ValueError, match="Duplicate comparison"):
        assess(patients, comparisons * 2)
    with pytest.raises(ValueError, match="Duplicate patient"):
        assess(patients * 2, comparisons)
    with pytest.raises(ValueError, match="does not cover"):
        assess(patients, comparisons + [{**comparisons[0], "modality": "ct"}])
    with pytest.raises(ValueError, match="required"):
        assess([], comparisons)


def test_changed_scientific_scope_requires_new_assessment():
    patients, comparisons = evidence()
    patients[0]["tumor_burden_status"] = "reviewed"
    with pytest.raises(ValueError, match="only to the current"):
        assess(patients, comparisons)
