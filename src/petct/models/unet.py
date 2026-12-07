"""Configurable MONAI 3D U-Net and a synthetic CPU forward/backward smoke check."""

import argparse
import json
from pathlib import Path
from typing import Literal

import monai
import torch
from monai.networks.nets import UNet
from pydantic import Field, model_validator

from petct.utils.config import PositiveInt, StrictModel


class UNetConfig(StrictModel):
    modality: Literal["pet", "ct", "pet_ct"] = "pet_ct"
    channels: list[PositiveInt] = Field(default=[8, 16, 32, 64], min_length=2)
    strides: list[PositiveInt] = Field(default=[2, 2, 2], min_length=1)
    patch_size: list[PositiveInt] = Field(default=[32, 32, 32], min_length=3, max_length=3)
    batch_size: PositiveInt = 1
    epochs: PositiveInt = 100
    learning_rate: float = Field(default=0.0001, gt=0, allow_inf_nan=False)
    optimizer: Literal["adam", "adamw", "sgd"] = "adamw"
    loss: Literal["dice", "dice_bce", "tversky"] = "dice_bce"
    seed: int = Field(default=42, ge=0, le=4294967295)

    @model_validator(mode="after")
    def compatible_shape(self):
        if len(self.strides) != len(self.channels) - 1:
            raise ValueError("One stride required between each feature level")
        factor = 1
        for stride in self.strides:
            factor *= stride
        if any(n % factor or n // factor < 2 for n in self.patch_size):
            raise ValueError("Patch dimensions must divide by total stride and leave >=2 voxels")
        return self


def stack_modalities(pet, ct, modality):
    """Return B/C/Z/Y/X, with PET then CT for the combined model."""
    if modality not in {"pet", "ct", "pet_ct"}:
        raise ValueError("Unknown modality")
    selected = [pet, ct] if modality == "pet_ct" else [pet if modality == "pet" else ct]
    if any(a is None or a.ndim != 4 for a in selected):
        raise ValueError("Expected B/Z/Y/X tensors for selected modalities")
    if any(a.shape != selected[0].shape for a in selected):
        raise ValueError("Modality tensors must share shape")
    if any(not a.is_floating_point() or not torch.isfinite(a).all() for a in selected):
        raise ValueError("Expected finite floating point tensors")
    return torch.stack(selected, dim=1)


class LesionUNet(torch.nn.Module):
    """Forward returns one logit channel; probabilities() applies sigmoid."""

    def __init__(self, config):
        super().__init__()
        self.config = config.model_copy(deep=True)
        self.input_channels = 2 if config.modality == "pet_ct" else 1
        self.factor = 1
        for stride in config.strides:
            self.factor *= stride
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed)
            self.network = UNet(
                spatial_dims=3,
                in_channels=self.input_channels,
                out_channels=1,
                channels=config.channels,
                strides=config.strides,
                num_res_units=1,
                norm="INSTANCE",
            )

    def forward(self, x):
        if (
            x.ndim != 5
            or x.shape[1] != self.input_channels
            or any(n % self.factor or n // self.factor < 2 for n in x.shape[2:])
        ):
            raise ValueError("Expected compatible B/C/Z/Y/X input and configured channel count")
        return self.network(x)

    def probabilities(self, x):
        return torch.sigmoid(self(x))


def build_optimizer(model, config):
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
    return optimizers[config.optimizer](model.parameters(), lr=config.learning_rate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/unet_smoke.json"))
    parser.add_argument("--report", type=Path, default=Path("outputs/reports/unet_smoke.json"))
    args = parser.parse_args()
    config = UNetConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    generator = torch.Generator().manual_seed(config.seed)
    shape = (config.batch_size, *config.patch_size)
    pet, ct = torch.rand(shape, generator=generator), torch.rand(shape, generator=generator)
    results = []
    for modality in ["pet", "ct", "pet_ct"]:
        settings = config.model_copy(update={"modality": modality})
        model = LesionUNet(settings)
        optimizer = build_optimizer(model, settings)
        x = stack_modalities(pet, ct, modality)
        logits = model(x)
        target = torch.zeros_like(logits)
        target[
            (
                slice(None),
                slice(None),
                *[slice(n // 2 - 2, n // 2 + 2) for n in settings.patch_size],
            )
        ] = 1
        # Gradient wiring check only, not the configured loss comparison.
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
        optimizer.zero_grad()
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError("Missing or nonfinite gradient")
        before = next(model.parameters()).detach().clone()
        optimizer.step()
        if torch.equal(before, next(model.parameters()).detach()):
            raise ValueError("Optimizer did not update parameters")
        probabilities = torch.sigmoid(logits.detach())
        results.append(
            {
                "modality": modality,
                "input_shape": list(x.shape),
                "output_shape": list(logits.shape),
                "parameters": sum(p.numel() for p in model.parameters()),
                "finite_gradients": True,
                "optimizer_updated": True,
                "probability_range": [float(probabilities.min()), float(probabilities.max())],
            }
        )
    report = {
        "scope": "synthetic_CPU_wiring_only",
        "real_data_training": False,
        "config": config.model_dump(),
        "torch_version": torch.__version__,
        "monai_version": monai.__version__,
        "cuda_available": torch.cuda.is_available(),
        "smoke_loss": "BCE_with_logits_only_not_configured_research_loss",
        "results": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists():
        if json.loads(args.report.read_text(encoding="utf-8")) != report:
            raise ValueError("Existing model report differs; use a new report path")
    else:
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
