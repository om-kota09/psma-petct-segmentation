"""Deterministic, validity-aware patch sampling; no model training."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from petct.data.splits import validate_partitions
from petct.training.augmentation import AugmentationConfig, augment_patch


def crop(array, center, size):
    """Crop z/y/x arrays with symmetric fixed-size zero padding at image edges."""
    start = np.asarray(center) - np.asarray(size) // 2
    stop = start + size
    low = np.maximum(start, 0)
    high = np.minimum(stop, array.shape)
    result = np.zeros(tuple(size), dtype=array.dtype)
    result[tuple(slice(int(a), int(b)) for a, b in zip(low - start, high - start, strict=True))] = (
        array[tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True))]
    )
    return result


def sample_patches(
    arrays, *, size=(96, 96, 96), count=16, positive_fraction=0.5, seed=42, max_attempts=1000
):
    """Yield patches with masked supervision; background means no encoded positives.

    Negative patches can contain unknown voxels, but those voxels always have
    zero loss weight. This is not a clinical negative-case classification.
    """
    if len(size) != 3 or any(type(n) is not int or n <= 0 for n in size):
        raise ValueError("Patch size must contain three positive integers in z/y/x order")
    if np.prod(np.asarray(size, dtype=float)) > 16_000_000:
        raise ValueError("Patch exceeds the 16 million voxel guard")
    if type(count) is not int or count <= 0 or type(max_attempts) is not int or max_attempts <= 0:
        raise ValueError("Count and max_attempts must be positive integers")
    if not np.isfinite(positive_fraction) or not 0 <= positive_fraction <= 1:
        raise ValueError("Positive fraction must be finite and in [0, 1]")
    if type(seed) is not int or not 0 <= seed <= 4294967295:
        raise ValueError("Seed must be an integer in [0, 4294967295]")
    required = {"pet_normalized", "ct_normalized", "mask", "annotation_valid", "image_valid"}
    if set(arrays) != required:
        raise ValueError("Expected normalized PET/CT, mask and both validity masks")
    shape = arrays["mask"].shape
    if len(shape) != 3 or min(shape) <= 0 or any(a.shape != shape for a in arrays.values()):
        raise ValueError("All inputs must share one nonempty 3D grid")
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("All input pixels must be finite")
    for name in ("mask", "annotation_valid", "image_valid"):
        if not np.isin(arrays[name], [0, 1]).all():
            raise ValueError("Mask and validity arrays must be binary")
    valid = (arrays["annotation_valid"] > 0) & (arrays["image_valid"] > 0)
    positives = np.flatnonzero(valid & (arrays["mask"] > 0))
    negatives = np.flatnonzero(valid & (arrays["mask"] == 0))
    positive_count = int(np.floor(count * positive_fraction + 0.5))
    if positive_count and not positives.size:
        raise ValueError("No supervised positive centers; requested ratio cannot be met")
    if count - positive_count and not negatives.size:
        raise ValueError("No supervised background centers; requested ratio cannot be met")
    rng = np.random.Generator(np.random.PCG64(seed))
    kinds = np.array([True] * positive_count + [False] * (count - positive_count))
    rng.shuffle(kinds)
    for index, positive in enumerate(kinds):
        pool = positives if positive else negatives
        for _ in range(max_attempts):
            center = tuple(int(v) for v in np.unravel_index(pool[rng.integers(pool.size)], shape))
            mask = crop(arrays["mask"], center, size)
            # Reject any encoded foreground, including outside supervised image coverage.
            if positive or not mask.any():
                break
        else:
            raise ValueError("No background-only patch found within max_attempts; ratio unchanged")
        patch = {name: crop(array, center, size) for name, array in arrays.items()}
        patch["loss_valid"] = crop(valid.astype(np.uint8), center, size)
        yield (
            patch,
            {
                "index": index,
                "center_zyx": list(center),
                "kind": "positive" if positive else "background",
                "supervised_voxels": int(patch["loss_valid"].sum()),
                "supervised_positive_voxels": int((mask * patch["loss_valid"]).sum()),
            },
        )


def read_inputs(folder):
    images = {
        name: sitk.ReadImage(str(folder / (name + ".nii.gz")))
        for name in ("pet_normalized", "ct_normalized", "mask", "annotation_valid", "image_valid")
    }
    reference = images["mask"]
    for image in images.values():
        if (
            image.GetDimension() != 3
            or image.GetSize() != reference.GetSize()
            or any(
                not np.allclose(
                    getattr(image, method)(), getattr(reference, method)(), atol=1e-6, rtol=0
                )
                for method in ("GetOrigin", "GetSpacing", "GetDirection")
            )
        ):
            raise ValueError("Preprocessed images do not share a physical grid")
    return {name: sitk.GetArrayFromImage(image) for name, image in images.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--size", type=int, nargs=3, default=(96, 96, 96), help="z y x")
    parser.add_argument("--count-per-study", type=int, default=16)
    parser.add_argument("--positive-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--augmentation", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--translation-voxels", type=int, default=2)
    parser.add_argument("--intensity-scale", type=float, default=0.05)
    parser.add_argument("--intensity-shift", type=float, default=0.02)
    parser.add_argument("--noise-std", type=float, default=0.01)
    args = parser.parse_args()
    augmentation = AugmentationConfig(
        enabled=args.augmentation,
        translation_voxels=args.translation_voxels,
        intensity_scale=args.intensity_scale,
        intensity_shift=args.intensity_shift,
        noise_std=args.noise_std,
    )
    if not 0 <= args.seed <= 4294967295:
        parser.error("Seed must be in [0, 4294967295]")
    split_bytes = (args.outputs / "splits.json").read_bytes()
    splits = json.loads(split_bytes)
    validate_partitions(splits["partitions"])
    split_hash = hashlib.sha256(split_bytes).hexdigest()
    records, sources = [], []
    for row in sorted(splits["partitions"]["train"], key=lambda r: r["study_instance_uid"]):
        folder = args.outputs / "preprocessed" / row["study_instance_uid"]
        provenance_bytes = (folder / "provenance.json").read_bytes()
        provenance = json.loads(provenance_bytes)
        if (
            provenance.get("split_sha256") != split_hash
            or provenance.get("partition") != "train"
            or provenance.get("study") != row["study_instance_uid"]
        ):
            raise ValueError("Preprocessing provenance does not match the frozen train split")
        if provenance.get("training_ready") is not True and not args.smoke_test:
            raise ValueError(
                "Preprocessing is not training-ready; only explicit smoke tests allowed"
            )
        arrays = read_inputs(folder)
        study_seed = int.from_bytes(
            hashlib.sha256(f"patch-v1:{args.seed}:{row['study_instance_uid']}".encode()).digest()[
                :4
            ],
            "big",
        )
        sources.append(
            {
                "study": row["study_instance_uid"],
                "seed": study_seed,
                "provenance_sha256": hashlib.sha256(provenance_bytes).hexdigest(),
                "array_sha256": {
                    n: hashlib.sha256(a.tobytes()).hexdigest() for n, a in arrays.items()
                },
            }
        )
        for patch, record in sample_patches(
            arrays,
            size=tuple(args.size),
            count=args.count_per_study,
            positive_fraction=args.positive_fraction,
            seed=study_seed,
        ):
            if augmentation.enabled:
                patch, transform = augment_patch(
                    patch, augmentation, seed=(study_seed + record["index"]) % 4294967296
                )
                record["augmentation"] = transform
                record["supervised_voxels"] = int(patch["loss_valid"].sum())
                record["supervised_positive_voxels"] = int(
                    (patch["mask"] * patch["loss_valid"]).sum()
                )
            record.update(
                {
                    "study": row["study_instance_uid"],
                    "patch_sha256": hashlib.sha256(
                        b"".join(patch[n].tobytes() for n in sorted(patch))
                    ).hexdigest(),
                }
            )
            records.append(record)
    result = {
        "schema_version": 1,
        "algorithm": "PCG64-valid-center-rejection-v1",
        "scope": "smoke_test" if args.smoke_test else "sampling_only",
        "model_trained": False,
        "split_sha256": split_hash,
        "seed": args.seed,
        "numpy_version": np.__version__,
        "patch_size_zyx": list(args.size),
        "requested_positive_fraction": args.positive_fraction,
        "total_patches_generated_in_memory": len(records),
        "positive_patches": sum(r["kind"] == "positive" for r in records),
        "background_patches": sum(r["kind"] == "background" for r in records),
        "average_lesions_per_batch": None,
        "lesion_count_status": "not_established",
        "sources": sources,
        "patches": records,
    }
    path = args.outputs / "reports" / "patch_sampling.json"
    if augmentation.enabled:
        result["augmentation_config"] = augmentation.model_dump()
        path = path.with_name("patch_sampling_augmented.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise ValueError("Existing sampling report differs; preserve it before a new run")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
    print(
        json.dumps({k: v for k, v in result.items() if k not in {"sources", "patches"}}, indent=2)
    )


if __name__ == "__main__":
    main()
