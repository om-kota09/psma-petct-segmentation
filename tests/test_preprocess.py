import numpy as np
import pytest
import SimpleITK as sitk

from petct.imaging.preprocess import preprocess, resample, target_grid


def fixture():
    pet = sitk.GetImageFromArray(np.ones((5, 6, 7), np.float32) * 10)
    pet.SetOrigin((10, -20, 30))
    pet.SetSpacing((2, 3, 4))
    ct = pet * 100 - 1000
    mask = sitk.Image(pet.GetSize(), sitk.sitkUInt8)
    mask.CopyInformation(pet)
    mask[3, 3, 2] = 1
    known = sitk.Image(mask) + 1
    known = sitk.Cast(known > 0, sitk.sitkUInt8)
    return pet, ct, mask, known


def test_identity_preserves_physical_mask_and_quantitative_pet():
    pet, ct, mask, known = fixture()
    images, metadata = preprocess(pet, ct, mask, known, pet.GetSpacing())
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(images["mask"]), sitk.GetArrayFromImage(mask)
    )
    np.testing.assert_array_equal(
        sitk.GetArrayFromImage(images["pet_recorded_units"]), sitk.GetArrayFromImage(pet)
    )
    assert metadata["target_positive_voxels"] == 1
    assert not metadata["training_ready"]
    assert images["mask"].TransformIndexToPhysicalPoint((3, 3, 2)) == (16, -11, 38)


def test_disjoint_ct_rejected():
    pet, ct, mask, known = fixture()
    ct.SetOrigin((1000, 1000, 1000))
    with pytest.raises(ValueError, match="overlap"):
        preprocess(pet, ct, mask, known, pet.GetSpacing())


def test_unknown_annotation_support_preserved():
    pet, ct, mask, known = fixture()
    known[:, :, 0] = 0
    images, _ = preprocess(pet, ct, mask, known, pet.GetSpacing())
    assert not sitk.GetArrayFromImage(images["annotation_valid"])[0].any()


def test_nonbinary_mask_rejected():
    pet, ct, mask, known = fixture()
    mask[0, 0, 0] = 2
    with pytest.raises(ValueError, match="binary"):
        preprocess(pet, ct, mask, known, pet.GetSpacing())


def test_flipped_orientation_keeps_physical_location():
    pet, _, mask, _ = fixture()
    pet.SetDirection((-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0))
    mask.CopyInformation(pet)
    grid = target_grid(pet, pet.GetSpacing())
    output = resample(mask, grid, labels=True)
    physical = mask.TransformIndexToPhysicalPoint((3, 3, 2))
    assert output[output.TransformPhysicalPointToIndex(physical)] == 1


@pytest.mark.parametrize("spacing", [(0, 1, 1), (float("nan"), 1, 1), (0.001, 0.001, 0.001)])
def test_invalid_or_excessive_grid(spacing):
    with pytest.raises(ValueError):
        target_grid(fixture()[0], spacing)


def test_rotated_ct_linear_physical_ramp_matches_pet_grid():
    pet, _, mask, known = fixture()
    # The same physical field of view stored with both in-plane axes reversed.
    ct = sitk.Image(pet.GetSize(), sitk.sitkFloat32)
    ct.SetSpacing(pet.GetSpacing())
    ct.SetOrigin((22, -5, 30))
    ct.SetDirection((-1, 0, 0, 0, -1, 0, 0, 0, 1))
    values = np.zeros((5, 6, 7), np.float32)
    expected = np.zeros_like(values)
    for z, y, x in np.ndindex(values.shape):
        px, py, pz = ct.TransformIndexToPhysicalPoint((x, y, z))
        values[z, y, x] = px + 2 * py + 3 * pz
        px, py, pz = pet.TransformIndexToPhysicalPoint((x, y, z))
        expected[z, y, x] = px + 2 * py + 3 * pz
    ct_values = sitk.GetImageFromArray(values)
    ct_values.CopyInformation(ct)
    images, _ = preprocess(pet, ct_values, mask, known, pet.GetSpacing())
    np.testing.assert_allclose(sitk.GetArrayFromImage(images["ct_scaled"]), expected)
    np.testing.assert_allclose(
        sitk.GetArrayFromImage(images["ct_normalized"]), (expected + 1000) / 2000
    )
    assert sitk.GetArrayFromImage(images["image_valid"]).all()


@pytest.mark.parametrize("change", ["origin", "spacing", "direction"])
@pytest.mark.parametrize("which", ["mask", "known"])
def test_same_array_shape_does_not_allow_misaligned_labels(change, which):
    pet, ct, mask, known = fixture()
    image = mask if which == "mask" else known
    if change == "origin":
        image.SetOrigin((11, -20, 30))
    elif change == "spacing":
        image.SetSpacing((3, 3, 4))
    else:
        image.SetDirection((-1, 0, 0, 0, -1, 0, 0, 0, 1))
    with pytest.raises(ValueError, match="Native mask must match"):
        preprocess(pet, ct, mask, known, pet.GetSpacing())


def test_partial_ct_coverage_zeroes_network_inputs_but_keeps_recorded_pet():
    pet, ct, mask, known = fixture()
    ct.SetOrigin((14, -20, 30))  # Two PET columns precede CT coverage.
    images, _ = preprocess(pet, ct, mask, known, pet.GetSpacing())
    valid = sitk.GetArrayFromImage(images["image_valid"])
    assert not valid[:, :, :2].any()
    assert valid[:, :, 2:].all()
    for name in ("pet_normalized", "ct_normalized"):
        assert not sitk.GetArrayFromImage(images[name])[:, :, :2].any()
    assert (sitk.GetArrayFromImage(images["pet_recorded_units"]) == 10).all()


def test_linear_intensity_and_nearest_label_resampling_are_distinct():
    array = np.zeros((3, 3, 4), np.float32)
    array[:, :, 2:] = 1
    image = sitk.GetImageFromArray(array)
    grid = sitk.Image(image.GetSize(), sitk.sitkFloat32)
    grid.SetOrigin((0.25, 0, 0))
    linear = sitk.GetArrayFromImage(resample(image, grid))
    labels = sitk.GetArrayFromImage(resample(sitk.Cast(image, sitk.sitkUInt8), grid, True))
    assert linear[1, 1, 1] == pytest.approx(0.25)
    assert labels[1, 1, 1] == 0
    assert set(np.unique(labels)) == {0, 1}
