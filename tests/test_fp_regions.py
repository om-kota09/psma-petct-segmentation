import numpy as np
import SimpleITK as sitk

from petct.evaluation.fp_regions import (
    false_positive_components,
    lung_slices,
    region_of,
    summarize_false_positives,
)

SPACING = (4.0, 4.0, 4.0)  # z, y, x in mm


def phantom():
    """Torso slab in air, two lungs in the middle third, a hollow table below.

    z index grows towards the head, as on the DICOM patient axis.
    """
    ct = np.full((90, 80, 100), -1000.0, np.float32)
    ct[:, 10:55, 10:90] = 40.0  # body
    ct[45:75, 15:45, 20:45] = -850.0  # right lung, 120 mm long
    ct[45:75, 15:45, 55:80] = -850.0  # left lung
    ct[:, 60:75, 5:95] = 200.0  # table shell, 360 mm wide
    ct[:, 63:72, 8:92] = -1000.0  # hollow core
    ct[30:34, 25:35, 40:50] = -1000.0  # small bowel gas pocket below the lungs
    return ct


def reference_image(shape):
    image = sitk.Image(shape[2], shape[1], shape[0], sitk.sitkUInt8)
    image.SetSpacing(tuple(reversed(SPACING)))
    return image


def test_lung_slices_finds_lungs_and_ignores_table_and_bowel_gas():
    assert lung_slices(phantom(), SPACING) == (45, 74)


def test_lung_slices_returns_none_without_lungs():
    ct = phantom()
    ct[45:75, 15:45, 20:80] = 40.0
    assert lung_slices(ct, SPACING) is None


def test_region_bands_follow_the_lung_landmarks():
    apex, base = 300.0, 180.0
    assert region_of(320.0, apex, base) == "head_neck"
    assert region_of(250.0, apex, base) == "thorax"
    assert region_of(100.0, apex, base) == "upper_abdomen"
    assert region_of(0.0, apex, base) == "lower_abdomen_pelvis"
    assert region_of(0.0, None, None) == "unknown"


def test_false_positive_components_skip_true_hits_and_tag_the_rest():
    ct = phantom()
    suv = np.ones(ct.shape, np.float32)
    target = np.zeros(ct.shape, np.uint8)
    prediction = np.zeros(ct.shape, np.uint8)
    target[60:63, 20:23, 30:33] = 1  # a reference lesion in the chest
    prediction[60:63, 20:23, 30:33] = 1  # found: not a false positive
    prediction[60:62, 20:22, 34:36] = 1  # next to it, separate component
    prediction[85:87, 20:22, 50:52] = 1  # in the head
    suv[85:87, 20:22, 50:52] = 12.0
    prediction[2:5, 20:23, 50:53] = 1  # low pelvis, in bone-dense tissue
    ct[2:5, 20:23, 50:53] = 700.0
    records = false_positive_components(prediction, target, suv, ct, reference_image(ct.shape))
    by_region = {r["region"]: r for r in records}
    assert len(records) == 3
    assert by_region["thorax"]["adjacent_to_lesion"]
    assert by_region["head_neck"]["suv_max"] == 12.0
    assert not by_region["head_neck"]["adjacent_to_lesion"]
    assert by_region["lower_abdomen_pelvis"]["bone"]
    assert by_region["lower_abdomen_pelvis"]["volume_ml"] == 27 * 64 / 1000


def test_summary_pools_components_over_patients():
    one = {
        "region": "thorax",
        "bone": True,
        "adjacent_to_lesion": False,
        "volume_ml": 0.2,
        "suv_max": 4.0,
    }
    two = {**one, "region": "upper_abdomen", "bone": False, "suv_max": 20.0, "volume_ml": 2.0}
    summary = summarize_false_positives([[one, two], []])
    assert summary["patients"] == 2 and summary["components"] == 2
    assert summary["per_patient"] == 1.0
    assert summary["region_share"]["thorax"] == 0.5
    assert summary["bone_share"] == 0.5
    assert summary["under_0_5_ml_share"] == 0.5
    assert summary["suv_max_over_10_share"] == 0.5
    assert summarize_false_positives([[]])["region_share"]["thorax"] is None
