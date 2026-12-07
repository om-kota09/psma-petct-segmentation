"""Masked binary segmentation losses and a controlled synthetic comparison."""

import argparse
import json
from pathlib import Path
from typing import Literal

import torch
from pydantic import Field, model_validator

from petct.utils.config import StrictModel


class LossConfig(StrictModel):
    name: Literal["dice", "dice_bce", "tversky"] = "dice_bce"
    smooth: float = Field(default=1e-5, gt=0, allow_inf_nan=False)
    dice_weight: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    bce_weight: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    alpha: float = Field(default=0.3, gt=0, le=1, allow_inf_nan=False)
    beta: float = Field(default=0.7, gt=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def weights(self):
        if self.name == "dice_bce" and self.dice_weight + self.bce_weight == 0:
            raise ValueError("At least one combined-loss weight must be positive")
        if abs(self.alpha + self.beta - 1) > 1e-6:
            raise ValueError("Tversky alpha and beta must sum to one")
        return self


class SegmentationLoss(torch.nn.Module):
    """Equal mean over samples with supervision; no averaging over unknown voxels."""

    def __init__(self, config):
        super().__init__()
        self.config = config.model_copy(deep=True)

    def forward(self, logits, target, valid):
        if (
            logits.ndim != 5
            or logits.shape[1] != 1
            or logits.shape != target.shape
            or logits.shape != valid.shape
        ):
            raise ValueError("Expected matching B/1/Z/Y/X tensors")
        if logits.device != target.device or logits.device != valid.device:
            raise ValueError("Inputs must share a device")
        if not logits.is_floating_point() or not torch.isfinite(logits).all():
            raise ValueError("Logits must be finite floating point values")
        if any(not torch.all((a == 0) | (a == 1)) for a in (target, valid)):
            raise ValueError("Targets and validity must be binary")
        # Float32 accumulation protects overlap sums under future mixed precision.
        z, y, v = logits.float(), target.float(), valid.float()
        if not torch.isfinite(z).all():
            raise ValueError("Logits exceed float32 accumulation range")
        dims = (1, 2, 3, 4)
        counts = v.sum(dims)
        selected = counts > 0
        if not selected.any():
            raise ValueError("Batch contains no supervised voxels")
        p = torch.sigmoid(z)
        tp = (p * y * v).sum(dims)
        fp = (p * (1 - y) * v).sum(dims)
        fn = ((1 - p) * y * v).sum(dims)
        c = self.config
        dice = 1 - (2 * tp + c.smooth) / (2 * tp + fp + fn + c.smooth)
        if c.name == "dice":
            losses = dice
        elif c.name == "tversky":
            losses = 1 - (tp + c.smooth) / (tp + c.alpha * fp + c.beta * fn + c.smooth)
        else:
            bce = (
                torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none") * v
            ).sum(dims) / counts.clamp_min(1)
            losses = c.dice_weight * dice + c.bce_weight * bce
        return losses[selected].mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("outputs/reports/loss_comparison.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    target = torch.zeros(1, 1, 16, 16, 16)
    target[..., 6:10, 6:10, 6:10] = 1
    valid = torch.ones_like(target)
    valid[..., :2] = 0
    cases = {
        "near_correct": torch.where(target > 0, 5.0, -5.0),
        "missed_foreground": torch.full_like(target, -5.0),
        "all_foreground": torch.full_like(target, 5.0),
        "uncertain": torch.zeros_like(target),
    }
    results = []
    for name in ("dice", "dice_bce", "tversky"):
        config = LossConfig(name=name)
        criterion = SegmentationLoss(config)
        for case, values in cases.items():
            logits = values.clone().requires_grad_()
            loss = criterion(logits, target, valid)
            loss.backward()
            if not torch.isfinite(logits.grad).all() or logits.grad[valid == 0].count_nonzero():
                raise ValueError("Invalid or unmasked gradient")
            results.append(
                {
                    "config": config.model_dump(),
                    "case": case,
                    "loss": float(loss.detach()),
                    "invalid_gradient_nonzero": 0,
                    "valid_gradient_l1": float(logits.grad[valid > 0].abs().sum()),
                }
            )
    result = {
        "scope": "controlled_synthetic_comparison_not_model_ranking",
        "torch_version": torch.__version__,
        "supervised_voxels": int(valid.sum()),
        "supervised_foreground_voxels": int((target * valid).sum()),
        "reduction": "equal_mean_of_samples_with_supervision",
        "results": results,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists():
        if json.loads(args.report.read_text(encoding="utf-8")) != result:
            raise ValueError("Existing loss report differs; choose a new report path")
    else:
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
