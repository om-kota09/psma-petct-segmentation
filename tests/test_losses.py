import pytest

torch = pytest.importorskip("torch")

from petct.training.losses import LossConfig, SegmentationLoss  # noqa: E402


@pytest.mark.parametrize("name", ["dice", "dice_bce", "tversky"])
def test_masked_values_and_gradients(name):
    criterion = SegmentationLoss(LossConfig(name=name))
    y = torch.tensor([1.0, 0.0, 0.0, 1.0]).reshape(1, 1, 1, 1, 4)
    valid = torch.tensor([1.0, 1.0, 0.0, 0.0]).reshape_as(y)
    z = torch.zeros_like(y, requires_grad=True)
    result = criterion(z, y, valid)
    result.backward()
    assert torch.isfinite(z.grad).all()
    assert not z.grad[valid == 0].any()
    changed = z.detach().clone()
    changed[valid == 0] = 100
    assert torch.equal(result.detach(), criterion(changed, 1 - (1 - y) * valid, valid))


def test_hand_calculated_values():
    y = torch.tensor([1.0, 0.0]).reshape(1, 1, 1, 1, 2)
    z, v = torch.zeros_like(y), torch.ones_like(y)
    smooth = 0.01
    dice = 1 - (1 + smooth) / (2 + smooth)
    tversky = 1 - (0.5 + smooth) / (0.5 + 0.3 * 0.5 + 0.7 * 0.5 + smooth)
    assert SegmentationLoss(LossConfig(name="dice", smooth=smooth))(
        z, y, v
    ).item() == pytest.approx(dice)
    assert SegmentationLoss(LossConfig(name="tversky", smooth=smooth))(
        z, y, v
    ).item() == pytest.approx(tversky)
    value = SegmentationLoss(LossConfig(name="dice_bce", smooth=smooth))(z, y, v)
    assert value.item() == pytest.approx(dice + torch.log(torch.tensor(2.0)).item())


@pytest.mark.parametrize("name", ["dice", "dice_bce", "tversky"])
def test_empty_background_and_extreme_logits_are_finite(name):
    criterion = SegmentationLoss(LossConfig(name=name))
    y = torch.zeros(1, 1, 2, 2, 2)
    for value in [-1000.0, 1000.0]:
        z = torch.full_like(y, value, requires_grad=True)
        loss = criterion(z, y, torch.ones_like(y))
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(z.grad).all()


def test_unsupervised_samples_excluded_and_empty_batch_rejected():
    criterion = SegmentationLoss(LossConfig())
    y = torch.zeros(2, 1, 2, 2, 2)
    v = torch.ones_like(y)
    v[1] = 0
    z = torch.zeros_like(y, requires_grad=True)
    assert torch.equal(criterion(z, y, v), criterion(z[:1], y[:1], v[:1]))
    with pytest.raises(ValueError, match="no supervised"):
        criterion(z, y, torch.zeros_like(v))


def test_padding_does_not_dilute_loss():
    criterion = SegmentationLoss(LossConfig())
    y = torch.ones(1, 1, 2, 2, 2)
    z, v = torch.zeros_like(y), torch.ones_like(y)
    padded = [torch.nn.functional.pad(a, (2, 2, 2, 2, 2, 2)) for a in [z, y, v]]
    assert torch.equal(criterion(z, y, v), criterion(*padded))


@pytest.mark.parametrize(
    "settings",
    [
        {"alpha": 0.8},
        {"smooth": 0.0},
        {"dice_weight": 0.0, "bce_weight": 0.0},
        {"beta": float("nan")},
    ],
)
def test_invalid_configuration(settings):
    with pytest.raises(ValueError):
        LossConfig(**settings)


@pytest.mark.parametrize("name", ["dice", "dice_bce", "tversky"])
def test_unet_loss_integration(name):
    pytest.importorskip("monai")
    from petct.models.unet import LesionUNet, UNetConfig

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        config = UNetConfig(channels=[4, 8, 16], strides=[2, 2], patch_size=[16, 16, 16], loss=name)
        model = LesionUNet(config)
        logits = model(torch.ones(1, 2, 16, 16, 16))
        target = torch.zeros_like(logits)
        target[..., 6:10, 6:10, 6:10] = 1
        valid = torch.ones_like(logits)
        valid[..., :2] = 0
        loss = SegmentationLoss(LossConfig(name=config.loss))(logits, target, valid)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    finally:
        torch.set_num_threads(previous)


def test_nonbinary_and_overflow_rejected():
    loss = SegmentationLoss(LossConfig())
    z = torch.zeros(1, 1, 2, 2, 2)
    with pytest.raises(ValueError, match="binary"):
        loss(z, torch.ones_like(z) * 2, torch.ones_like(z))
    with pytest.raises(ValueError, match="float32"):
        loss(torch.full_like(z, 1e100, dtype=torch.float64), z, torch.ones_like(z))
