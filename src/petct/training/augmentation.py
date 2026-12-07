"""Conservative patch augmentation of normalized training inputs only."""

import numpy as np
from pydantic import Field

from petct.utils.config import StrictModel


class AugmentationConfig(StrictModel):
    enabled: bool = False
    translation_voxels: int = Field(default=2, ge=0, le=8)
    intensity_scale: float = Field(default=0.05, ge=0, le=0.2, allow_inf_nan=False)
    intensity_shift: float = Field(default=0.02, ge=0, le=0.1, allow_inf_nan=False)
    noise_std: float = Field(default=0.01, ge=0, le=0.1, allow_inf_nan=False)


def translate(array, offset):
    """Integer translation with zero fill; never wrap pixels across patch edges."""
    result = np.zeros_like(array)
    source, target = [], []
    for length, shift in zip(array.shape, offset, strict=True):
        if abs(shift) >= length:
            return result
        source.append(slice(max(0, -shift), min(length, length - shift)))
        target.append(slice(max(0, shift), min(length, length + shift)))
    result[tuple(target)] = array[tuple(source)]
    return result


def augment_patch(patch, config, *, seed, partition="train"):
    """Apply shared spatial shifts, independent modality intensity perturbations."""
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise ValueError("Seed must be in [0, 4294967295]")
    if partition not in {"train", "validation", "test"}:
        raise ValueError("Unknown partition")
    if config.enabled and partition != "train":
        raise ValueError("Augmentation is restricted to the training split")
    required = {
        "pet_normalized",
        "ct_normalized",
        "mask",
        "image_valid",
        "annotation_valid",
        "loss_valid",
    }
    if set(patch) != required:
        raise ValueError("Expected normalized modalities, mask and three validity maps")
    shape = patch["mask"].shape
    if len(shape) != 3 or min(shape) == 0 or any(a.shape != shape for a in patch.values()):
        raise ValueError("Patch arrays must share a nonempty 3D grid")
    if any(not np.isfinite(a).all() for a in patch.values()):
        raise ValueError("Nonfinite patch values")
    for name in required - {"pet_normalized", "ct_normalized"}:
        if not np.isin(patch[name], [0, 1]).all():
            raise ValueError("Labels and validity maps must be binary")
    expected = (patch["image_valid"] > 0) & (patch["annotation_valid"] > 0)
    if not np.array_equal(patch["loss_valid"], expected):
        raise ValueError("Loss validity must equal joint image and annotation support")
    if not config.enabled:
        return {n: a.copy() for n, a in patch.items()}, {"enabled": False}
    rng = np.random.Generator(np.random.PCG64(seed))
    offset = rng.integers(-config.translation_voxels, config.translation_voxels + 1, size=3)
    output = {n: translate(a, offset) for n, a in patch.items()}
    # Keep supervision and all labeled foreground, including edge-touching targets.
    fallback = output["mask"].sum() != patch["mask"].sum() or output["loss_valid"].sum() == 0
    if fallback:
        offset[:] = 0
        output = {n: a.copy() for n, a in patch.items()}
    metadata = {
        "enabled": True,
        "seed": seed,
        "translation_zyx": offset.tolist(),
        "translation_fallback": bool(fallback),
        "intensity": {},
    }
    valid = output["image_valid"] > 0
    for name in ("pet_normalized", "ct_normalized"):
        scale = float(rng.uniform(1 - config.intensity_scale, 1 + config.intensity_scale))
        shift = float(rng.uniform(-config.intensity_shift, config.intensity_shift))
        array = output[name].astype(np.float32)
        values = array[valid] * scale + shift
        values += rng.normal(0, config.noise_std, size=values.shape)
        array[:] = 0
        array[valid] = np.clip(values, 0, 1 if name == "ct_normalized" else np.inf)
        output[name] = array
        metadata["intensity"][name] = {
            "scale": scale,
            "shift": shift,
            "noise_std": config.noise_std,
        }
    return output, metadata
