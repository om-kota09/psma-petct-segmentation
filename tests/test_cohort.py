import math
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from petct.evaluation.cohort_eval import (  # noqa: E402
    agreement,
    case_scores,
    dice_on_volume,
    icc_a1,
    patient_features,
    summarize,
)
from petct.evaluation.radiomics import lesion_features  # noqa: E402
from petct.imaging.suv import suv_factor  # noqa: E402
from petct.models.unet import LesionUNet, UNetConfig  # noqa: E402
from petct.training.streaming import (  # noqa: E402
    Case,
    PatchStream,
    StreamingConfig,
    crop,
    network_inputs,
    predict_volume,
    same_run,
)


def pet_header(**overrides):
    info = SimpleNamespace(
        RadionuclideTotalDose=250e6,
        RadionuclideHalfLife=6586.2,
        RadiopharmaceuticalStartDateTime="20200101120000",
    )
    values = {
        "Units": "BQML",
        "DecayCorrection": "START",
        "PatientWeight": 80,
        "SeriesDate": "20200101",
        "SeriesTime": "130000",
        "RadiopharmaceuticalInformationSequence": [info],
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_suv_factor_decays_dose_to_series_start():
    factor, status, details = suv_factor(pet_header())
    decayed = 250e6 * 2 ** (-3600 / 6586.2)
    assert status == "ok" and details["tracer"] == "18F"
    assert factor == pytest.approx(80_000 / decayed)


@pytest.mark.parametrize(
    ("override", "status"),
    [
        ({"Units": "CNTS"}, "units_not_bqml"),
        ({"DecayCorrection": "ADMIN"}, "decay_correction_not_start"),
        ({"PatientWeight": 0}, "missing_weight_or_radiopharmaceutical"),
        ({"SeriesTime": "110000"}, "implausible_uptake_time"),
    ],
)
def test_suv_factor_refuses_untrustworthy_headers(override, status):
    factor, result, _ = suv_factor(pet_header(**override))
    assert factor is None and result == status


def sphere(radius_mm, spacing=2.0, size=40):
    z, y, x = (np.indices((size,) * 3) - size // 2) * spacing
    return np.sqrt(z**2 + y**2 + x**2) <= radius_mm


def test_radiomics_sphere_shape_and_uptake():
    mask = sphere(10)
    suv = np.where(mask, 6.0, 1.0)
    (row,) = lesion_features(suv, mask, (2.0, 2.0, 2.0))
    assert row["volume_ml"] == pytest.approx(4 / 3 * math.pi, rel=0.05)
    assert row["sphericity"] > 0.85
    assert row["max_diameter_mm"] == pytest.approx(20, abs=2.5)
    assert row["suv_max"] == row["suv_mean"] == 6.0
    assert row["suv_peak"] == pytest.approx(6.0)  # 1 mL sphere fits inside the 4 mL lesion
    assert row["elongation"] == pytest.approx(1, abs=0.05)
    assert math.isnan(row["glcm_contrast"])  # one grey level: texture undefined


def test_radiomics_one_row_per_component_and_texture_floor():
    mask = np.zeros((30, 30, 30), bool)
    mask[2:8, 2:8, 2:8] = True
    mask[20, 20, 20] = True
    rows = lesion_features(np.random.default_rng(0).uniform(1, 9, mask.shape), mask, (4, 4, 4))
    assert [r["voxels"] for r in rows] == [216, 1]
    assert np.isfinite(rows[0]["glcm_joint_entropy"])
    assert math.isnan(rows[1]["glcm_joint_entropy"])


def test_patient_features_and_agreement():
    mask = np.zeros((10, 10, 10), np.uint8)
    mask[1:3, 1:3, 1:3] = 1
    mask[6:8, 6:8, 6:8] = 1
    suv = np.full(mask.shape, 2.0)
    features = patient_features(suv, mask, (2, 2, 2))
    assert features["lesion_count"] == 2
    assert features["total_tumor_volume_ml"] == pytest.approx(16 * 8 / 1000)
    perfect = agreement([1, 2, 3, 4], [1, 2, 3, 4])
    assert perfect["icc"] == pytest.approx(1) and perfect["median_relative_difference"] == 0
    assert icc_a1([1, 2, 3, 4], [11, 12, 13, 14]) < 0.2  # absolute agreement penalises offsets


def test_summarize_counts_missed_patients_as_zero_dice():
    rows = [
        {
            "dice": 0.8,
            "precision": 1,
            "recall": 0.7,
            "reference_components": 2,
            "matched_components": 2,
            "false_positive_components": 1,
        },
        {
            "dice": None,
            "precision": None,
            "recall": 0,
            "reference_components": 1,
            "matched_components": 0,
            "false_positive_components": 0,
        },
    ]
    summary = summarize(rows, resamples=50)
    assert summary["mean_dice"] == pytest.approx(0.4)
    assert summary["lesion_sensitivity"] == pytest.approx(2 / 3)


def test_plane_scoring_ignores_false_positives_off_the_encoded_planes():
    target = np.zeros((6, 8, 8), np.uint8)
    target[1, 2:4, 2:4] = 1
    known = np.zeros_like(target)
    known[1] = 1  # the SEG encodes only the lesion plane
    prediction = target.copy()
    prediction[4, 5:7, 5:7] = 1  # a false positive on a plane the SEG left out
    planes = case_scores(prediction, target, known)
    volume = dice_on_volume(prediction, target)
    assert planes["dice"] == 1.0 and planes["precision"] == 1.0
    assert volume["dice"] == pytest.approx(2 * 4 / (2 * 4 + 4))
    assert volume["precision"] == 0.5 and volume["recall"] == 1.0
    assert planes["false_positive_components"] == 1  # detection still sees it
    assert dice_on_volume(np.zeros_like(target), np.zeros_like(target))["dice"] is None


def test_network_inputs_and_padding():
    x = network_inputs(np.array([[[100.0]]]), np.array([[[0]]]), "pet_ct")
    assert x.shape == (2, 1, 1, 1) and x[0].item() == 5.0 and x[1].item() == 0.5
    out = crop(np.ones((4, 4, 4)), (0, 0, 0), (4, 4, 4), fill=-1)
    assert out[0, 0, 0] == -1 and out[3, 3, 3] == 1


def write_case(folder, shape=(24, 24, 24)):
    import json

    mask = np.zeros(shape, np.uint8)
    mask[10:13, 10:13, 10:13] = 1
    arrays = {
        "suv": np.where(mask, 8, 1).astype(np.float16),
        "ct": np.full(shape, 40, np.int16),
        "mask": mask,
        "annotation_valid": np.ones(shape, np.uint8),
        "image_valid": np.ones(shape, np.uint8),
    }
    for name, array in arrays.items():
        np.save(folder / f"{name}.npy", array)
    (folder / "meta.json").write_text(json.dumps({"partition": "validation"}))


@pytest.mark.parametrize(("modality", "first"), [("pet", 0.8), ("ct", 0.52)])
def test_single_modality_runs_use_one_matching_channel(tmp_path, modality, first):
    x = network_inputs(np.array([[[8.0]]]), np.array([[[40]]]), modality)
    assert x.shape == (1, 1, 1, 1) and x[0].item() == pytest.approx(first)
    write_case(tmp_path)
    config = UNetConfig(modality=modality, channels=[4, 8], strides=[2], patch_size=[16, 16, 16])
    stream = PatchStream(
        [tmp_path], config.patch_size, modality, positive_fraction=1.0, augment=False
    )
    patch, _, _ = next(iter(stream))
    assert patch.shape == (1, 16, 16, 16)
    model = LesionUNet(config)
    assert model.input_channels == 1
    probability = predict_volume(model, Case(tmp_path), modality, config.patch_size)
    assert probability.shape == (24, 24, 24)
    assert np.all((probability >= 0) & (probability <= 1))


def test_patch_stream_yields_lesion_patches(tmp_path):
    import json

    shape = (24, 24, 24)
    mask = np.zeros(shape, np.uint8)
    mask[10:13, 10:13, 10:13] = 1
    arrays = {
        "suv": np.where(mask, 8, 1).astype(np.float16),
        "ct": np.zeros(shape, np.int16),
        "mask": mask,
        "annotation_valid": np.ones(shape, np.uint8),
        "image_valid": np.ones(shape, np.uint8),
    }
    for name, array in arrays.items():
        np.save(tmp_path / f"{name}.npy", array)
    (tmp_path / "meta.json").write_text(json.dumps({"partition": "train"}))
    config = UNetConfig(channels=[4, 8], strides=[2], patch_size=[16, 16, 16])
    stream = PatchStream(
        [tmp_path], config.patch_size, "pet_ct", positive_fraction=1.0, augment=False
    )
    x, y, v = next(iter(stream))
    assert x.shape == (2, 16, 16, 16) and y.shape == v.shape == (1, 16, 16, 16)
    assert y.sum() > 0 and x.dtype == torch.float32


def test_resume_allows_speed_settings_but_not_training_changes():
    base = StreamingConfig(model=UNetConfig(modality="pet")).model_dump()
    lighter = {**base, "workers": 1, "cpu_threads": 2}
    assert same_run(base, lighter)
    changed = {**base, "positive_fraction": 0.25}
    assert not same_run(base, changed)
    other_model = {**base, "model": {**base["model"], "modality": "pet_ct"}}
    assert not same_run(base, other_model)


def test_checkpoint_loader_checks_digest_and_refuses_pickled_objects(tmp_path):
    from petct.models.checkpoint import load_checkpoint, sha256

    good = tmp_path / "model.pt"
    torch.save({"model": {"w": torch.ones(2)}, "epoch": 3}, good)
    state, digest = load_checkpoint(good, sha256(good))
    assert state["epoch"] == 3 and digest == sha256(good)
    with pytest.raises(ValueError, match="SHA-256"):
        load_checkpoint(good, "0" * 64)
    released_name = tmp_path / "unet_petct_epoch40.pt"
    released_name.write_bytes(good.read_bytes())
    with pytest.raises(ValueError, match="not the released one"):
        load_checkpoint(released_name)

    unsafe = tmp_path / "unsafe.pt"
    torch.save({"model": {}, "extra": SimpleNamespace(a=1)}, unsafe)  # any non-tensor object
    with pytest.raises(Exception, match="(?i)weights_only|unsupported|global"):
        load_checkpoint(unsafe)
