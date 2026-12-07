import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

from petct.training.engine import fit  # noqa: E402
from petct.training.experiment import batches, load_partition  # noqa: E402


def test_modality_batches_preserve_targets_and_order():
    p = {
        "pet_normalized": np.ones((4, 4, 4), np.float32),
        "ct_normalized": np.ones((4, 4, 4), np.float32) * 2,
        "mask": np.zeros((4, 4, 4), np.uint8),
        "loss_valid": np.ones((4, 4, 4), np.uint8),
    }
    combined = batches([p], "pet_ct")[0]
    assert combined["inputs"].shape == (1, 2, 4, 4, 4)
    assert torch.all(combined["inputs"][:, 0] == 1)
    assert torch.all(combined["inputs"][:, 1] == 2)
    for mode in ["pet", "ct"]:
        single = batches([p], mode)[0]
        assert single["inputs"].shape == (1, 1, 4, 4, 4)
        assert torch.equal(single["target"], combined["target"])
        assert torch.equal(single["valid"], combined["valid"])


def test_stale_preprocessing_rejected_before_loading(tmp_path):
    folder = tmp_path / "preprocessed" / "study"
    folder.mkdir(parents=True)
    (folder / "provenance.json").write_text(json.dumps({"split_sha256": "wrong"}))
    split = {"partitions": {"train": [{"study_instance_uid": "study"}]}}
    with pytest.raises(ValueError, match="provenance"):
        load_partition(tmp_path, split, "train", "expected", (4, 4, 4))


def test_real_subset_patient_overlap_rejected(tmp_path):
    with pytest.raises(ValueError, match="disjoint"):
        fit(
            None,
            [],
            [],
            tmp_path / "run",
            scope="real_subset_smoke",
            data_provenance={
                "technical_smoke_only": True,
                "train_patients": ["p"],
                "validation_patients": ["p"],
                "test_patients": ["q"],
            },
        )
    assert not (tmp_path / "run").exists()


def test_partition_sampling_seed_and_source_hashes(tmp_path, monkeypatch):
    import petct.training.experiment as experiment

    folder = tmp_path / "preprocessed" / "study"
    folder.mkdir(parents=True)
    (folder / "provenance.json").write_text(
        json.dumps({"split_sha256": "expected", "partition": "train", "study": "study"})
    )
    mask = np.zeros((12, 12, 12), np.uint8)
    mask[6, 6, 6] = 1
    arrays = {
        "pet_normalized": np.arange(mask.size, dtype=np.float32).reshape(mask.shape),
        "ct_normalized": np.ones(mask.shape, np.float32),
        "mask": mask,
        "image_valid": np.ones_like(mask),
        "annotation_valid": np.ones_like(mask),
    }
    monkeypatch.setattr(experiment, "read_inputs", lambda folder: arrays)
    split = {"partitions": {"train": [{"study_instance_uid": "study"}]}}
    first, fingerprints = load_partition(tmp_path, split, "train", "expected", (4, 4, 4), seed=42)
    repeated, _ = load_partition(tmp_path, split, "train", "expected", (4, 4, 4), seed=42)
    changed, _ = load_partition(tmp_path, split, "train", "expected", (4, 4, 4), seed=43)
    assert len(first) == 8
    assert len(fingerprints["study"]["arrays"]) == 5
    assert all(
        np.array_equal(a["pet_normalized"], b["pet_normalized"])
        for a, b in zip(first, repeated, strict=True)
    )
    assert any(
        not np.array_equal(a["pet_normalized"], b["pet_normalized"])
        for a, b in zip(first, changed, strict=True)
    )


def test_ablation_control_rejects_changed_config_and_inputs():
    from petct.training.engine import TrainingRunConfig
    from petct.training.experiment import validate_ablation_control

    config = TrainingRunConfig()
    evidence = {"split_sha256": "frozen"}
    control = {"config": config.model_dump(), "evidence": evidence, "augmentation": False}
    validate_ablation_control(control, config, evidence)
    with pytest.raises(ValueError, match="inputs differ"):
        validate_ablation_control(control, config, {"split_sha256": "changed"})
    changed = config.model_copy(deep=True)
    changed.model.seed += 1
    with pytest.raises(ValueError, match="configuration"):
        validate_ablation_control(control, changed, evidence)
    control["augmentation"] = True
    with pytest.raises(ValueError, match="unaugmented"):
        validate_ablation_control(control, config, evidence)
