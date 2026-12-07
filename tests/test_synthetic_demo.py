import importlib.util
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

pytest.importorskip("torch")
pytest.importorskip("monai")

spec = importlib.util.spec_from_file_location(
    "synthetic_demo", Path(__file__).parents[1] / "scripts" / "synthetic_demo.py"
)
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


def test_phantom_lesions_match_mask_and_survive_preprocessing():
    case = demo.make_case(3)
    pet, ct, mask, lesions = case
    assert pet.GetSize() == mask.GetSize() == (64, 64, 64)
    assert ct.GetSpacing() == (2.0, 2.0, 2.0)
    target = sitk.GetArrayFromImage(mask)
    assert 4 <= len(lesions) <= 8
    labels = sitk.GetArrayFromImage(sitk.ConnectedComponent(mask, True))
    assert 1 <= labels.max() <= len(lesions)  # touching spheres may merge
    activity = sitk.GetArrayFromImage(pet)
    assert activity[target > 0].mean() > 3 * np.median(activity[activity > 0.5])
    arrays, grid = demo.prepared(case)
    assert arrays["mask"].sum() > 0
    assert arrays["image_valid"].all()
    assert 0 <= arrays["ct_normalized"].min() and arrays["ct_normalized"].max() <= 1


def test_demo_runs_end_to_end(tmp_path):
    import sys

    argv = sys.argv
    sys.argv = [
        "synthetic_demo.py",
        "--output",
        str(tmp_path / "run"),
        "--epochs",
        "1",
        "--train-cases",
        "1",
        "--patches",
        "4",
        "--modalities",
        "pet",
    ]
    try:
        demo.main()
    finally:
        sys.argv = argv
    assert (tmp_path / "run" / "results.json").is_file()
    assert (tmp_path / "run" / "comparison.png").is_file()
