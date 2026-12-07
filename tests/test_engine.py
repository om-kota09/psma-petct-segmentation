import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from petct.models.unet import UNetConfig  # noqa: E402
from petct.training.engine import TrainingRunConfig, fit, synthetic_batches  # noqa: E402


def config(epochs=3, **kwargs):
    return TrainingRunConfig(
        model=UNetConfig(
            channels=[4, 8, 16], strides=[2, 2], patch_size=[16, 16, 16], epochs=epochs
        ),
        **kwargs,
    )


def test_resume_matches_uninterrupted(tmp_path):
    settings = config()
    train, validation = synthetic_batches(settings)
    full, full_report = fit(settings, train, validation, tmp_path / "full")
    fit(config(epochs=1), train, validation, tmp_path / "resumed")
    resumed, report = fit(settings, train, validation, tmp_path / "resumed", resume=True)
    assert report["history"] == full_report["history"]
    for a, b in zip(full.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(a, b)
    assert (tmp_path / "resumed" / "best.pt").exists()
    assert len(report["history"]) == 3


def test_early_stop_and_resume_remains_stopped(tmp_path):
    settings = config(epochs=6, patience=1, min_delta=100.0)
    batches = synthetic_batches(settings)
    _, report = fit(settings, *batches, tmp_path / "run")
    assert report["early_stopped"] and len(report["history"]) == 2
    _, repeated = fit(settings, *batches, tmp_path / "run", resume=True)
    assert repeated["history"] == report["history"]
    best = torch.load(tmp_path / "run" / "best.pt", weights_only=True)
    assert best["epoch"] == 1


def test_resume_rejects_data_and_config_changes(tmp_path):
    settings = config(epochs=1)
    train, validation = synthetic_batches(settings)
    fit(settings, train, validation, tmp_path / "run")
    with pytest.raises(ValueError, match="mismatch"):
        fit(config(epochs=2, patience=7), train, validation, tmp_path / "run", resume=True)
    train[0]["inputs"][0, 0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match="mismatch"):
        fit(settings, train, validation, tmp_path / "run", resume=True)


def test_new_run_cannot_overwrite(tmp_path):
    settings = config(epochs=1)
    batches = synthetic_batches(settings)
    fit(settings, *batches, tmp_path / "run")
    with pytest.raises(FileExistsError):
        fit(settings, *batches, tmp_path / "run")


def test_real_data_gate_and_cpu_amp(tmp_path):
    settings = config(epochs=1)
    with pytest.raises(ValueError, match="Real-data"):
        fit(settings, *synthetic_batches(settings), tmp_path / "run", scope="real")
    with pytest.raises(ValueError, match="CUDA"):
        config(mixed_precision=True)
    assert not (tmp_path / "run").exists()
