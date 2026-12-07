import copy

import pytest

from petct.data.splits import make_splits, save_splits, validate_partitions


def rows(n=20):
    return [
        {
            "patient_id": f"patient_{i:024x}",
            "study_instance_uid": f"study_{i:024x}",
            "pet": f"series_{3 * i:024x}",
            "ct": f"series_{3 * i + 1:024x}",
            "seg": f"series_{3 * i + 2:024x}",
            "status": "complete",
            "issues": "[]",
        }
        for i in range(n)
    ]


def test_reproducible_complete_patient_groups():
    cohort = rows()
    repeat = rows(21)[-1]
    repeat["patient_id"] = cohort[0]["patient_id"]
    cohort.append(repeat)
    result = make_splits(cohort)
    assert result == make_splits(list(reversed(cohort)))
    assert [c["patients"] for c in result["counts"].values()] == [14, 3, 3]
    assert sum(c["studies"] for c in result["counts"].values()) == 21
    validate_partitions(result["partitions"])
    assert result["partitions"] != make_splits(cohort, seed=43)["partitions"]


def test_explicit_smoke_test():
    result = make_splits(rows(3), ratios=(1 / 3, 1 / 3, 1 / 3), smoke_test=True)
    assert all(c["patients"] == 1 for c in result["counts"].values())
    assert all(c["lesion_count"] is None for c in result["counts"].values())
    assert not result["benchmark_validated"]
    with pytest.raises(ValueError, match="empty partition"):
        make_splits(rows(3))


@pytest.mark.parametrize(
    "field,value",
    [
        ("patient_id", ""),
        ("patient_id", "raw-name"),
        ("status", "incomplete"),
        ("issues", '["bad_geometry"]'),
        ("seg", ""),
    ],
)
def test_reject_invalid_cohort(field, value):
    cohort = rows()
    cohort[0][field] = value
    with pytest.raises(ValueError):
        make_splits(cohort)


@pytest.mark.parametrize("field", ["patient_id", "study_instance_uid", "pet"])
def test_leakage_is_rejected(field):
    partitions = copy.deepcopy(make_splits(rows())["partitions"])
    partitions["test"][0][field] = partitions["train"][0][field]
    with pytest.raises(ValueError):
        validate_partitions(partitions)


def test_duplicate_study_rejected():
    cohort = rows()
    with pytest.raises(ValueError, match="Repeated study"):
        make_splits(cohort + [cohort[0]])


@pytest.mark.parametrize("ratios", [(0.8, 0.2, 0.2), (1, 0, 0), (float("nan"), 0.5, 0.5)])
def test_invalid_ratios(ratios):
    with pytest.raises(ValueError):
        make_splits(rows(), ratios=ratios)


def test_frozen_output(tmp_path):
    path = tmp_path / "splits.json"
    result = make_splits(rows())
    save_splits(path, result)
    original = path.read_bytes()
    save_splits(path, result)
    with pytest.raises(ValueError, match="Existing split differs"):
        save_splits(path, make_splits(rows(), seed=3))
    assert path.read_bytes() == original
