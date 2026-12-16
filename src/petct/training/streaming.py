"""Streaming patch training for the full cohort.

The fixed-batch engine in engine.py holds every patch in memory, which works
for the synthetic demo and a three-patient smoke test but not for hundreds of
whole-body studies. Here each case's arrays are memory-mapped, and fresh
patches are cut on the fly by DataLoader workers: half centred on a reference
lesion voxel, half on a random body voxel. Model selection uses full-volume
sliding-window Dice on the validation patients, not patch loss.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from torch.utils.data import DataLoader, IterableDataset

from petct.models.unet import LesionUNet, UNetConfig, build_optimizer
from petct.training.losses import LossConfig, SegmentationLoss
from petct.utils.config import StrictModel

SUV_SCALE = 10.0
SUV_CLIP = 50.0


def network_inputs(suv, ct, modality):
    """Model input channels: SUV/10 (clipped at SUV 50) and CT HU mapped to [0, 1]."""
    channels = []
    if modality in ("pet", "pet_ct"):
        channels.append(np.clip(suv.astype(np.float32), 0, SUV_CLIP) / SUV_SCALE)
    if modality in ("ct", "pet_ct"):
        channels.append((np.clip(ct.astype(np.float32), -1000, 1000) + 1000) / 2000)
    return np.stack(channels)


class Case:
    def __init__(self, folder, mmap=True):
        self.folder = Path(folder)
        mode = "r" if mmap else None
        self.arrays = {
            name: np.load(self.folder / f"{name}.npy", mmap_mode=mode)
            for name in ("suv", "ct", "mask", "annotation_valid", "image_valid")
        }
        self.meta = json.loads((self.folder / "meta.json").read_text(encoding="utf-8"))

    @property
    def shape(self):
        return self.arrays["mask"].shape

    def supervised(self):
        a = self.arrays
        return (np.asarray(a["annotation_valid"]) > 0) & (np.asarray(a["image_valid"]) > 0)


def crop(array, center, size, fill):
    start = np.asarray(center) - np.asarray(size) // 2
    low = np.maximum(start, 0)
    high = np.minimum(start + size, array.shape)
    out = np.full(tuple(size), fill, dtype=array.dtype)
    out[tuple(slice(int(a), int(b)) for a, b in zip(low - start, high - start, strict=True))] = (
        array[tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True))]
    )
    return out


class PatchStream(IterableDataset):
    """Endless stream of (inputs, target, loss_valid) patches."""

    def __init__(self, folders, patch, modality, positive_fraction=0.5, seed=0, augment=True):
        self.folders = [str(f) for f in folders]
        self.patch = tuple(patch)
        self.modality = modality
        self.positive_fraction = positive_fraction
        self.seed = seed
        self.augment = augment

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker = info.id if info else 0
        rng = np.random.default_rng([self.seed, worker, int(time.time() * 1e3) % 2**31])
        cases = [Case(f) for f in self.folders]
        positives = [np.flatnonzero(np.asarray(c.arrays["mask"]) > 0) for c in cases]
        with_lesions = [i for i, p in enumerate(positives) if p.size]
        while True:
            if with_lesions and rng.random() < self.positive_fraction:
                index = with_lesions[rng.integers(len(with_lesions))]
                flat = positives[index][rng.integers(positives[index].size)]
                center = np.array(np.unravel_index(flat, cases[index].shape))
                center += rng.integers(-self.patch[0] // 4, self.patch[0] // 4 + 1, 3)
            else:
                index = int(rng.integers(len(cases)))
                center = np.array([rng.integers(n) for n in cases[index].shape])
            yield self.cut(cases[index], center, rng)

    def cut(self, case, center, rng):
        a = case.arrays
        suv = crop(a["suv"], center, self.patch, 0)
        ct = crop(a["ct"], center, self.patch, -1024)
        target = crop(a["mask"], center, self.patch, 0)
        valid = crop(a["annotation_valid"], center, self.patch, 0) & crop(
            a["image_valid"], center, self.patch, 0
        )
        if self.augment:
            suv = suv.astype(np.float32) * rng.uniform(0.85, 1.15)
            if rng.random() < 0.5:  # left-right flip
                suv, ct, target, valid = (np.flip(x, 2) for x in (suv, ct, target, valid))
        x = network_inputs(suv, ct, self.modality)
        return (
            torch.from_numpy(np.ascontiguousarray(x)),
            torch.from_numpy(np.ascontiguousarray(target[None], dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(valid[None], dtype=np.float32)),
        )


class StreamingConfig(StrictModel):
    model: UNetConfig
    loss: LossConfig = LossConfig()
    steps_per_epoch: int = 250
    validate_every: int = 5
    positive_fraction: float = 0.5
    workers: int = 3
    cpu_threads: int = 8
    window_overlap: float = 0.25


def predict_volume(model, case, modality, patch, overlap=0.25):
    """Sliding-window lesion probability on the case's cropped model grid."""
    a = case.arrays
    x = torch.from_numpy(network_inputs(np.asarray(a["suv"]), np.asarray(a["ct"]), modality))[None]
    model.eval()
    with torch.inference_mode():
        logits = sliding_window_inference(
            x, tuple(patch), 2, model, overlap=overlap, mode="gaussian"
        )
    probability = torch.sigmoid(logits)[0, 0].numpy()
    probability[np.asarray(a["image_valid"]) == 0] = 0
    return probability


def dice(prediction, target, valid):
    p, t = prediction & valid, target & valid
    denominator = p.sum() + t.sum()
    return (2 * (p & t).sum() / denominator) if denominator else None


def validate(model, cases, modality, patch, overlap):
    scores, tp, total = [], 0, 0
    for case in cases:
        probability = predict_volume(model, case, modality, patch, overlap)
        target = np.asarray(case.arrays["mask"]) > 0
        valid = case.supervised()
        prediction = probability >= 0.5
        value = dice(prediction, target, valid)
        if target.any():
            scores.append(value or 0.0)
        tp += int((prediction & target & valid).sum())
        total += int((prediction & valid).sum() + (target & valid).sum())
    return {
        "mean_case_dice": float(np.mean(scores)) if scores else None,
        "pooled_dice": 2 * tp / total if total else None,
    }


# Speed-only settings: a run may resume with fewer workers or threads.
RUNTIME_FIELDS = ("workers", "cpu_threads")


def config_differences(saved, current, prefix=""):
    """Fields that differ between two config dumps, as "field: saved X, now Y" lines.

    Speed-only settings (RUNTIME_FIELDS) at the top level are ignored.
    """
    missing = "<missing>"
    lines = []
    for key in sorted(set(saved) | set(current)):
        if not prefix and key in RUNTIME_FIELDS:
            continue
        old, new = saved.get(key, missing), current.get(key, missing)
        if isinstance(old, dict) and isinstance(new, dict):
            lines += config_differences(old, new, f"{prefix}{key}.")
        elif old != new:
            lines.append(f"{prefix}{key}: saved {old}, now {new}")
    return lines


def same_run(saved, current):
    """True when two config dumps differ at most in speed-only settings."""
    return not config_differences(saved, current)


def train(config, train_folders, validation_folders, run_dir, resume=True):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config.cpu_threads)
    torch.manual_seed(config.model.seed)
    model = LesionUNet(config.model)
    optimizer = build_optimizer(model, config.model)
    criterion = SegmentationLoss(config.loss)
    state = {"epoch": 0, "history": [], "best": -math.inf}
    if resume and (run_dir / "last.pt").exists():
        saved = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        differences = config_differences(saved["config"], config.model_dump())
        if differences:
            raise ValueError(
                "Saved run used a different configuration (only "
                + " and ".join(RUNTIME_FIELDS)
                + " may change on resume): "
                + "; ".join(differences)
            )
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = {k: saved[k] for k in state}
    (run_dir / "config.json").write_text(config.model_dump_json(indent=2), encoding="utf-8")
    stream = PatchStream(
        train_folders,
        config.model.patch_size,
        config.model.modality,
        config.positive_fraction,
        seed=config.model.seed + state["epoch"],
    )
    loader = iter(
        DataLoader(
            stream,
            batch_size=config.model.batch_size,
            num_workers=config.workers,
            persistent_workers=config.workers > 0,
            prefetch_factor=4 if config.workers else None,
        )
    )
    validation_cases = [Case(f, mmap=False) for f in validation_folders]
    epochs, base_lr = config.model.epochs, config.model.learning_rate
    for epoch in range(state["epoch"], epochs):
        for group in optimizer.param_groups:  # polynomial decay, as in nnU-Net
            group["lr"] = base_lr * (1 - epoch / epochs) ** 0.9
        model.train()
        begin, losses = time.perf_counter(), []
        for _ in range(config.steps_per_epoch):
            x, y, v = next(loader)
            if not v.any():
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y, v)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        record = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": round(time.perf_counter() - begin, 1),
            "of": epochs,
            "validation_seconds": 0.0,
        }
        if (epoch + 1) % config.validate_every == 0 or epoch + 1 == epochs:
            begin = time.perf_counter()
            record.update(
                validate(
                    model,
                    validation_cases,
                    config.model.modality,
                    config.model.patch_size,
                    config.window_overlap,
                )
            )
            record["validation_seconds"] = round(time.perf_counter() - begin, 1)
        state["history"].append(record)
        state["epoch"] = epoch + 1
        improved = (record.get("mean_case_dice") or -1) > state["best"]
        if "mean_case_dice" in record and improved:
            state["best"] = record["mean_case_dice"]
        checkpoint = {
            **state,
            "config": config.model_dump(),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        torch.save(checkpoint, run_dir / "last.tmp")
        Path(run_dir / "last.tmp").replace(run_dir / "last.pt")
        if "mean_case_dice" in record and improved:
            torch.save(checkpoint, run_dir / "best.pt")
        (run_dir / "history.json").write_text(
            json.dumps(state["history"], indent=1), encoding="utf-8"
        )
        print(json.dumps(record), flush=True)
    return model, state
