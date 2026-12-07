import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from petct.models.unet import (  # noqa: E402 - optional dependencies checked above
    LesionUNet,
    UNetConfig,
    build_optimizer,
    stack_modalities,
)


@pytest.fixture(autouse=True)
def limit_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def small(**kwargs):
    return UNetConfig(channels=[4, 8, 16], strides=[2, 2], patch_size=[16, 16, 16], **kwargs)


@pytest.mark.parametrize("modality,channels", [("pet", 1), ("ct", 1), ("pet_ct", 2)])
def test_shape_probability_and_gradients(modality, channels):
    config = small(modality=modality)
    model = LesionUNet(config)
    pet, ct = torch.ones(1, 16, 16, 16), torch.ones(1, 16, 16, 16) * 2
    x = stack_modalities(pet, ct, modality)
    assert x.shape == (1, channels, 16, 16, 16)
    assert torch.equal(x[:, 0], ct if modality == "ct" else pet)
    if channels == 2:
        assert torch.equal(x[:, 1], ct)
    logits = model(x)
    assert logits.shape == (1, 1, 16, 16, 16)
    probabilities = model.probabilities(x)
    assert torch.isfinite(probabilities).all()
    assert probabilities.min() >= 0 and probabilities.max() <= 1
    logits.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_seed_reproducibility_preserves_rng():
    before = torch.random.get_rng_state().clone()
    first, second = LesionUNet(small()), LesionUNet(small())
    assert torch.equal(before, torch.random.get_rng_state())
    assert all(
        torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters(), strict=True)
    )
    different = LesionUNet(small(seed=43))
    assert not torch.equal(next(first.parameters()), next(different.parameters()))


@pytest.mark.parametrize("optimizer", ["adam", "adamw", "sgd"])
def test_optimizer_updates(optimizer):
    config = small(optimizer=optimizer, learning_rate=0.001)
    model = LesionUNet(config)
    opt = build_optimizer(model, config)
    assert opt.param_groups[0]["lr"] == 0.001
    before = next(model.parameters()).detach().clone()
    model(torch.ones(1, 2, 16, 16, 16)).square().mean().backward()
    opt.step()
    assert not torch.equal(before, next(model.parameters()))


@pytest.mark.parametrize(
    "settings",
    [
        {"channels": [4, 8]},
        {"patch_size": [31, 32, 32]},
        {"seed": -1},
        {"learning_rate": float("nan")},
        {"modality": "MRI"},
        {"batch_size": 0},
    ],
)
def test_invalid_config(settings):
    with pytest.raises(ValueError):
        UNetConfig(**settings)


def test_reject_wrong_channels_and_spatial_shape():
    model = LesionUNet(small())
    for shape in [(1, 1, 16, 16, 16), (1, 2, 15, 16, 16)]:
        with pytest.raises(ValueError):
            model(torch.ones(shape))


def test_single_modality_does_not_require_other_input():
    pet = torch.ones(1, 16, 16, 16)
    assert stack_modalities(pet, None, "pet").shape == (1, 1, 16, 16, 16)
