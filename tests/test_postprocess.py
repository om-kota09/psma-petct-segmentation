import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("monai")

from petct.evaluation.cohort_eval import filter_components  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_cohort.py"
spec = importlib.util.spec_from_file_location("run_cohort", SCRIPT)
run_cohort = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_cohort)

SPACING = (2.0, 2.0, 2.0)  # 8 mm3 voxels, so 125 voxels make 1 mL


def scene():
    prediction = np.zeros((30, 30, 30), np.uint8)
    suv = np.ones(prediction.shape, np.float32)
    prediction[2:7, 2:7, 2:7] = 1  # 125 voxels = 1 mL, hot
    suv[2:7, 2:7, 2:7] = 10.0
    prediction[20, 20, 20] = 1  # one voxel = 0.008 mL, hot
    suv[20, 20, 20] = 12.0
    prediction[12:17, 12:17, 12:17] = 1  # 1 mL, cold
    suv[12:17, 12:17, 12:17] = 2.0
    return prediction, suv


def test_no_floors_returns_the_binary_prediction_unchanged():
    prediction, suv = scene()
    kept = filter_components(prediction * 3, suv, SPACING)
    assert kept.dtype == np.uint8
    assert np.array_equal(kept, prediction)


def test_volume_floor_drops_only_small_components():
    prediction, suv = scene()
    kept = filter_components(prediction, suv, SPACING, min_volume_ml=0.5)
    assert kept[20, 20, 20] == 0
    assert kept[2:7, 2:7, 2:7].all() and kept[12:17, 12:17, 12:17].all()


def test_suv_floor_uses_component_maximum():
    prediction, suv = scene()
    suv[3, 3, 3] = 0.0  # one cold voxel inside a hot component keeps it
    kept = filter_components(prediction, suv, SPACING, min_suvmax=4.0)
    assert kept[2:7, 2:7, 2:7].all() and kept[20, 20, 20] == 1
    assert not kept[12:17, 12:17, 12:17].any()


def test_both_floors_apply_together_and_empty_input_is_safe():
    prediction, suv = scene()
    kept = filter_components(prediction, suv, SPACING, min_volume_ml=0.5, min_suvmax=4.0)
    assert kept.sum() == 125 and kept[2:7, 2:7, 2:7].all()
    empty = np.zeros_like(prediction)
    assert not filter_components(empty, suv, SPACING, 1.0, 4.0).any()


def summary(dice, sensitivity, fp):
    return {
        "mean_dice": dice,
        "lesion_sensitivity": sensitivity,
        "false_positive_components_per_patient": fp,
    }


def test_choose_filter_takes_fewest_false_positives_within_tolerances():
    summaries = {
        (0.0, 0.0): summary(0.60, 0.75, 40.0),
        (0.5, 0.0): summary(0.595, 0.74, 20.0),  # allowed
        (1.0, 4.0): summary(0.58, 0.74, 5.0),  # loses too much Dice
        (2.0, 0.0): summary(0.61, 0.70, 3.0),  # loses too many lesions
    }
    assert run_cohort.choose_filter(summaries) == (0.5, 0.0)


def test_choose_filter_keeps_unfiltered_when_nothing_qualifies():
    summaries = {
        (0.0, 0.0): summary(0.60, 0.75, 40.0),
        (1.0, 0.0): summary(0.50, 0.60, 1.0),
    }
    assert run_cohort.choose_filter(summaries) == (0.0, 0.0)
