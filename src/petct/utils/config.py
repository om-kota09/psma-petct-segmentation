"""Strict YAML configuration; relative paths are anchored to the config file."""

import argparse
import json
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictInt

PositiveInt = Annotated[StrictInt, Field(gt=0)]
PositiveFloat = Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class DataConfig(StrictModel):
    root: str | None = None
    manifest: str | None = None
    pet_units: Literal["unknown", "SUVbw", "BQML", "other"] = "unknown"
    patient_id_field: str | None = None
    mask_semantics: str | None = None


class PreprocessingConfig(StrictModel):
    target_spacing_mm: list[PositiveFloat] | None = Field(default=None, min_length=3, max_length=3)


class TrainingConfig(StrictModel):
    modality: Literal["pet", "ct", "pet_ct"] = "pet_ct"
    patch_size: list[PositiveInt] = Field(default=[96, 96, 96], min_length=3, max_length=3)
    batch_size: PositiveInt = 1
    epochs: PositiveInt = 100
    learning_rate: PositiveFloat = 0.0001
    loss: Literal["dice", "dice_bce", "tversky"] = "dice_bce"
    augmentation: bool = False


class TrackingConfig(StrictModel):
    backend: Literal["mlflow"] = "mlflow"
    uri: Literal["sqlite:///outputs/mlflow.db"] = "sqlite:///outputs/mlflow.db"


class ProjectConfig(StrictModel):
    schema_version: Literal[1]
    seed: Annotated[StrictInt, Field(ge=0, le=4294967295)]
    data: DataConfig
    preprocessing: PreprocessingConfig
    training: TrainingConfig
    tracking: TrackingConfig
    outputs_dir: str


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject duplicate keys instead of silently overwriting experiment settings."""


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ValueError("Configuration keys must be strings")
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def load_config(path: str | Path) -> ProjectConfig:
    """Read safe YAML and reject unknown fields and invalid settings."""
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        values = yaml.load(stream, Loader=UniqueKeyLoader)
    if not isinstance(values, dict):
        raise ValueError("Configuration must be a YAML mapping")
    config = ProjectConfig.model_validate(values)
    for name in ("root", "manifest"):
        value = getattr(config.data, name)
        if value is not None:
            if not value.strip():
                raise ValueError(f"data.{name} must not be empty")
            setattr(config.data, name, str((path.parent / value).resolve()))
    if not config.outputs_dir.strip():
        raise ValueError("outputs_dir must not be empty")
    config.outputs_dir = str((path.parent / config.outputs_dir).resolve())
    return config


def main() -> None:
    """Validate and print resolved configuration; never run imaging or training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(load_config(args.config).model_dump(), indent=2))


if __name__ == "__main__":
    main()
