from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from petct.utils.config import load_config

DEFAULT = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def write_config(tmp_path, change):
    values = yaml.safe_load(DEFAULT.read_text())
    change(values)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(values))
    return path


def test_default_and_path_resolution(tmp_path, monkeypatch):
    expected = load_config(DEFAULT)
    monkeypatch.chdir(tmp_path)
    assert load_config(DEFAULT) == expected
    assert expected.data.root is None
    assert Path(expected.outputs_dir) == DEFAULT.parents[1] / "outputs"


@pytest.mark.parametrize(
    "key,value",
    [
        ("patch_size", [96, 0, 96]),
        ("patch_size", [96, 96]),
        ("batch_size", True),
        ("learning_rate", -1.0),
        ("learning_rate", float("nan")),
        ("modality", "mri"),
        ("augmentation", "false"),
        ("loss", "typo"),
        ("epochs", 0),
    ],
)
def test_invalid_training(tmp_path, key, value):
    path = write_config(tmp_path, lambda d: d["training"].update({key: value}))
    with pytest.raises(ValidationError):
        load_config(path)


def test_unknown_field(tmp_path):
    path = write_config(tmp_path, lambda d: d.update({"random_typo": 1}))
    with pytest.raises(ValidationError):
        load_config(path)


@pytest.mark.parametrize("text", ["", "[]", "seed: 1\nseed: 2", "!!python/object:foo {}"])
def test_unsafe_or_ambiguous_yaml(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises((ValueError, yaml.YAMLError)):
        load_config(path)


def test_data_paths(tmp_path):
    path = write_config(tmp_path, lambda d: d["data"].update(root="private-data"))
    assert load_config(path).data.root == str(tmp_path / "private-data")


def test_roundtrip(tmp_path):
    original = load_config(DEFAULT)
    path = tmp_path / "resolved.yaml"
    path.write_text(yaml.safe_dump(original.model_dump()))
    assert load_config(path) == original
