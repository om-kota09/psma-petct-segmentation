import numpy as np
import pytest

from petct.training.augmentation import AugmentationConfig, augment_patch, translate


def patch():
    mask = np.zeros((9, 10, 11), np.uint8)
    mask[4, 5, 6] = 1
    valid = np.ones_like(mask)
    valid[0] = 0
    return {
        "mask": mask,
        "image_valid": valid.copy(),
        "annotation_valid": valid.copy(),
        "loss_valid": valid.copy(),
        "pet_normalized": mask.astype(np.float32),
        "ct_normalized": mask.astype(np.float32),
    }


def test_disabled_is_exact_independent_copy():
    source = patch()
    output, metadata = augment_patch(source, AugmentationConfig(), seed=42, partition="test")
    assert metadata == {"enabled": False}
    for name in source:
        np.testing.assert_array_equal(source[name], output[name])
        assert not np.shares_memory(source[name], output[name])


def test_spatial_channels_stay_synchronized():
    config = AugmentationConfig(
        enabled=True, intensity_scale=0.0, intensity_shift=0.0, noise_std=0.0
    )
    output, metadata = augment_patch(patch(), config, seed=42)
    assert any(metadata["translation_zyx"])
    assert output["mask"].sum() == 1
    np.testing.assert_array_equal(output["mask"], output["pet_normalized"])
    np.testing.assert_array_equal(output["mask"], output["ct_normalized"])
    np.testing.assert_array_equal(
        output["loss_valid"], output["image_valid"] * output["annotation_valid"]
    )


def test_reproducibility_no_mutation_and_invalid_fill():
    source = patch()
    before = {n: a.copy() for n, a in source.items()}
    config = AugmentationConfig(enabled=True)
    a, am = augment_patch(source, config, seed=7)
    b, bm = augment_patch(source, config, seed=7)
    c, _ = augment_patch(source, config, seed=8)
    assert am == bm
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])
        np.testing.assert_array_equal(source[name], before[name])
    assert not np.array_equal(a["pet_normalized"], c["pet_normalized"])
    assert not a["pet_normalized"][a["image_valid"] == 0].any()
    assert a["ct_normalized"].min() >= 0 and a["ct_normalized"].max() <= 1
    for name in ["mask", "annotation_valid", "image_valid", "loss_valid"]:
        assert np.isin(a[name], [0, 1]).all()


def test_edge_foreground_not_lost():
    source = patch()
    source["mask"][:] = 1
    output, metadata = augment_patch(source, AugmentationConfig(enabled=True), seed=42)
    assert metadata["translation_fallback"]
    np.testing.assert_array_equal(output["mask"], source["mask"])


def test_translation_does_not_wrap():
    source = np.zeros((3, 3, 3), np.uint8)
    source[2, 2, 2] = 1
    assert not translate(source, (1, 0, 0)).any()


@pytest.mark.parametrize("partition", ["validation", "test", "unknown"])
def test_evaluation_augmentation_rejected(partition):
    with pytest.raises(ValueError):
        augment_patch(patch(), AugmentationConfig(enabled=True), seed=42, partition=partition)


@pytest.mark.parametrize(
    "setting",
    [
        {"noise_std": -1.0},
        {"noise_std": float("nan")},
        {"translation_voxels": 9},
        {"enabled": "true"},
    ],
)
def test_invalid_config(setting):
    with pytest.raises(ValueError):
        AugmentationConfig(**setting)


def test_inconsistent_supervision_rejected():
    source = patch()
    source["loss_valid"][0] = 1
    with pytest.raises(ValueError, match="joint"):
        augment_patch(source, AugmentationConfig(enabled=True), seed=42)
