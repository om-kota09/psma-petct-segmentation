import numpy as np

from petct.evaluation.lesions import lesion_metrics


def test_exact_and_empty_components():
    a = np.zeros((8, 8, 8), np.uint8)
    a[1, 1, 1] = a[6, 6, 6] = 1
    result = lesion_metrics(a, a)
    assert result["reference_components"] == 2
    assert result["lesion_sensitivity"] == 1
    assert result["false_positives_per_scan"] == 0
    empty = lesion_metrics(a, np.zeros_like(a))
    assert empty["lesion_sensitivity"] is None
    assert empty["false_positives_per_scan"] == 2


def test_merge_is_one_match():
    t = np.zeros((3, 3, 7), np.uint8)
    t[1, 1, 1] = t[1, 1, 5] = 1
    p = t.copy()
    p[1, 1, 1:6] = 1
    result = lesion_metrics(p, t)
    assert result["matched_components"] == 1
    assert result["lesion_sensitivity"] == 0.5
    assert result["false_positives_per_scan"] == 0
    split = lesion_metrics(t, p)
    assert split["matched_components"] == 1
    assert split["false_positives_per_scan"] == 1


def test_diagonals_are_26_connected():
    t = np.eye(3, dtype=np.uint8)[None]
    assert lesion_metrics(t, t)["reference_components"] == 1


def test_false_positive_and_missed_lesion():
    t = np.zeros((8, 8, 8), np.uint8)
    p = t.copy()
    t[1, 1, 1] = 1
    p[6, 6, 6] = 1
    r = lesion_metrics(p, t)
    assert r["lesion_sensitivity"] == 0
    assert r["false_positives_per_scan"] == 1


def test_matching_reassigns_to_maximize_hits():
    target = np.zeros((3, 8, 9), np.uint8)
    target[1, 1:6, 1] = 1
    target[1, 1, 6] = 1
    prediction = np.zeros_like(target)
    prediction[1, 1, 1:7] = 1  # This component overlaps both references.
    prediction[1, 5, 1] = 1  # This one overlaps only the first reference.
    result = lesion_metrics(prediction, target)
    assert result["matched_components"] == 2
    assert result["false_positives_per_scan"] == 0
