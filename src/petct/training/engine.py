"""Small deterministic training engine; CLI runs synthetic data only."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import monai
import torch
from pydantic import Field, model_validator

from petct.models.unet import LesionUNet, UNetConfig, build_optimizer
from petct.training.losses import LossConfig, SegmentationLoss
from petct.utils.config import PositiveInt, StrictModel, UniqueKeyLoader


class TrainingRunConfig(StrictModel):
    model: UNetConfig = Field(default_factory=UNetConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    device: Literal["cpu", "cuda"] = "cpu"
    mixed_precision: bool = False
    patience: PositiveInt = 5
    min_delta: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    cpu_threads: PositiveInt = 2

    @model_validator(mode="after")
    def consistent(self):
        if self.loss.name != self.model.loss:
            raise ValueError("Model loss name and complete loss configuration must agree")
        if self.mixed_precision and self.device != "cuda":
            raise ValueError("Mixed precision is supported only for CUDA")
        return self


def fingerprint(batches):
    digest = hashlib.sha256()
    for batch in batches:
        for name in ("inputs", "target", "valid"):
            tensor = batch[name].detach().cpu().contiguous()
            digest.update(str((name, tuple(tensor.shape), str(tensor.dtype))).encode())
            digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def atomic_save(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def git_value(*args):
    result = subprocess.run(
        ["git", *args],
        capture_output=True,
        text=True,
        check=False,
        cwd=Path(__file__).resolve().parents[3],
    )
    return result.stdout.strip() if result.returncode == 0 else None


def fit(
    config, train, validation, run_dir, *, resume=False, scope="synthetic", data_provenance=None
):
    """Train fixed batches, validating each epoch; resume requires identical inputs.

    Real-data runs go through the experiment adapter, which enforces explicit
    patient/split and preprocessing gates.
    """
    if scope == "real_subset_smoke":
        if not data_provenance or data_provenance.get("technical_smoke_only") is not True:
            raise ValueError("Explicit technical subset provenance required")
        groups = [
            set(data_provenance.get(name, []))
            for name in ("train_patients", "validation_patients", "test_patients")
        ]
        if any(not group for group in groups) or any(
            groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)
        ):
            raise ValueError("Patient partitions must be nonempty and disjoint")
    elif scope != "synthetic":
        raise ValueError("Real-data adapter and review gates are not implemented yet")
    if not train or not validation:
        raise ValueError("Nonempty training and validation batches required")
    channels = 2 if config.model.modality == "pet_ct" else 1
    for batch in [*train, *validation]:
        if set(batch) != {"inputs", "target", "valid"} or any(
            not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.dtype != torch.float32
            for t in batch.values()
        ):
            raise ValueError("Batches must contain CPU float32 inputs, target and valid tensors")
        x, y, v = batch["inputs"], batch["target"], batch["valid"]
        if x.ndim != 5:
            raise ValueError("Inputs must have B/C/Z/Y/X dimensions")
        expected = (x.shape[0], 1, *config.model.patch_size)
        if (
            x.ndim != 5
            or not 1 <= x.shape[0] <= config.model.batch_size
            or tuple(x.shape[1:]) != (channels, *config.model.patch_size)
            or tuple(y.shape) != expected
            or tuple(v.shape) != expected
        ):
            raise ValueError("Batch shape disagrees with recorded model configuration")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    run_dir = Path(run_dir)
    if resume:
        if not (run_dir / "last.pt").is_file():
            raise ValueError("Resume checkpoint not found")
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config.cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config.model.seed)
    if config.device == "cuda":
        torch.cuda.manual_seed_all(config.model.seed)
        torch.cuda.reset_peak_memory_stats()
    device = torch.device(config.device)
    model = LesionUNet(config.model).to(device)
    optimizer = build_optimizer(model, config.model)
    criterion = SegmentationLoss(config.loss)
    scaler = torch.amp.GradScaler("cuda", enabled=config.mixed_precision)
    identity = {"train": fingerprint(train), "validation": fingerprint(validation)}
    history, best, bad_epochs, start, elapsed, stopped = [], math.inf, 0, 0, 0.0, False
    metadata = {
        "run_id": str(uuid.uuid4()),
        "run_label": run_dir.name,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_value("rev-parse", "HEAD"),
        "git_dirty": bool(git_value("status", "--porcelain")),
        "scope": scope,
        "torch_version": str(torch.__version__),
        "monai_version": monai.__version__,
        "source_hashes": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in {
                "engine": Path(__file__),
                "model": Path(__file__).parents[1] / "models" / "unet.py",
                "loss": Path(__file__).with_name("losses.py"),
            }.items()
        },
        "device": str(device),
        "data_hashes": identity,
        "data_provenance": data_provenance,
    }
    if resume:
        state = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        previous = state["config"]
        current = config.model_dump()
        previous["model"]["epochs"] = current["model"]["epochs"]
        if previous != current or state["metadata"]["data_hashes"] != identity:
            raise ValueError("Resume configuration or input data mismatch")
        if state["metadata"].get("data_provenance") != data_provenance:
            raise ValueError("Resume data provenance mismatch")
        if state["metadata"]["torch_version"] != str(torch.__version__):
            raise ValueError("Resume PyTorch version mismatch")
        if (
            state["metadata"].get("monai_version") != monai.__version__
            or state["metadata"].get("source_hashes") != metadata["source_hashes"]
        ):
            raise ValueError("Resume implementation or MONAI version mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if config.device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        history, best, bad_epochs = state["history"], state["best"], state["bad_epochs"]
        start, elapsed, stopped, metadata = (
            state["epoch"],
            state["elapsed"],
            state["stopped"],
            state["metadata"],
        )
        if config.model.epochs < start:
            raise ValueError("Requested epochs precede saved checkpoint")
    for epoch in range(start, config.model.epochs):
        if stopped:
            break
        begin = time.perf_counter()
        model.train()
        total, samples = 0.0, 0
        skipped_steps = 0
        for index in torch.randperm(len(train)).tolist():
            batch = {k: v.to(device) for k, v in train[index].items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=config.mixed_precision):
                logits = model(batch["inputs"])
                loss = criterion(logits, batch["target"], batch["valid"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            invalid_gradients = any(
                p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()
            )
            if invalid_gradients:
                if not config.mixed_precision:
                    raise ValueError("Nonfinite training gradient")
                skipped_steps += 1  # GradScaler skips this update and lowers its scale.
            scaler.step(optimizer)
            scaler.update()
            count = int((batch["valid"].flatten(1).sum(1) > 0).sum())
            total += float(loss.detach()) * count
            samples += count
        model.eval()
        val_total, val_samples, tp, fp, fn = 0.0, 0, 0, 0, 0
        with torch.inference_mode():
            for original in validation:
                batch = {k: v.to(device) for k, v in original.items()}
                with torch.autocast(device_type=device.type, enabled=config.mixed_precision):
                    logits = model(batch["inputs"])
                    loss = criterion(logits, batch["target"], batch["valid"])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite validation loss")
                count = int((batch["valid"].flatten(1).sum(1) > 0).sum())
                val_total += float(loss) * count
                val_samples += count
                p, y, v = logits >= 0, batch["target"].bool(), batch["valid"].bool()
                tp += int((p & y & v).sum())
                fp += int((p & ~y & v).sum())
                fn += int((~p & y & v).sum())
        val_loss = val_total / val_samples
        improved = val_loss < best - config.min_delta
        if improved:
            best, bad_epochs = val_loss, 0
        else:
            bad_epochs += 1
        stopped = bad_epochs >= config.patience
        elapsed += time.perf_counter() - begin
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": total / samples,
                "validation_loss": val_loss,
                "validation_micro_dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                "validation_tp": tp,
                "validation_fp": fp,
                "validation_fn": fn,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "skipped_amp_updates": skipped_steps,
            }
        )
        state = {
            "config": config.model_dump(),
            "metadata": metadata,
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if config.device == "cuda" else [],
            "best": best,
            "bad_epochs": bad_epochs,
            "stopped": stopped,
            "history": history,
            "elapsed": elapsed,
        }
        if improved:
            atomic_save(state, run_dir / "best.pt")
        atomic_save(state, run_dir / "last.pt")
    report = {
        "metadata": metadata,
        "config": config.model_dump(),
        "history": history,
        "early_stopped": stopped,
        "runtime_seconds": elapsed,
        "peak_gpu_bytes": torch.cuda.max_memory_allocated() if config.device == "cuda" else None,
    }
    temporary = run_dir / "run.json.tmp"
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary, run_dir / "run.json")
    return model, report


def synthetic_batches(config):
    generator = torch.Generator().manual_seed(config.model.seed + 1)

    def batch():
        shape = (config.model.batch_size, 1, *config.model.patch_size)
        pet = torch.rand(shape, generator=generator)
        ct = torch.rand(shape, generator=generator)
        inputs = (
            torch.cat([pet, ct], 1)
            if config.model.modality == "pet_ct"
            else (pet if config.model.modality == "pet" else ct)
        )
        target = (pet > 0.9).float()
        valid = torch.ones_like(target)
        valid[..., :2] = 0
        return {"inputs": inputs, "target": target, "valid": valid}

    return [batch(), batch()], [batch()]


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/training_smoke.yaml"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = TrainingRunConfig.model_validate(
        yaml.load(args.config.read_text(), Loader=UniqueKeyLoader)
    )
    _, report = fit(config, *synthetic_batches(config), args.run_dir, resume=args.resume)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
