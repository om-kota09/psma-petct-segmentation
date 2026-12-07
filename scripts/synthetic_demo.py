"""End-to-end pipeline demo on synthetic PET/CT phantoms. No real data needed.

Builds simple torso phantoms (body, lungs, spine, liver, bladder, spherical
lesions) on separate PET and CT grids, then runs them through the same library
code the real experiment uses: physical-grid preprocessing, validity-aware
patch sampling, masked-loss U-Net training, sliding-window inference, mapping
back to the native PET grid, and voxel/lesion metrics. A PET 99th-percentile
threshold is scored alongside the networks as a baseline.

The phantoms are deliberately easy. Scores here show that the code path works;
they say nothing about performance on clinical scans.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from monai.inferers import sliding_window_inference

from petct.evaluation.baseline import voxel_metrics
from petct.evaluation.lesions import lesion_metrics
from petct.imaging.preprocess import preprocess
from petct.models.unet import UNetConfig
from petct.training.engine import TrainingRunConfig, fit
from petct.training.losses import LossConfig
from petct.training.patches import sample_patches

FIELD_MM = 256.0  # cubic field of view
PET_SPACING, CT_SPACING, MODEL_SPACING = 4.0, 2.0, 4.0
MODALITIES = {
    "pet": ["pet_normalized"],
    "ct": ["ct_normalized"],
    "pet_ct": ["pet_normalized", "ct_normalized"],
}


def grid_points(spacing):
    n = int(FIELD_MM / spacing)
    axis = (np.arange(n) + 0.5) * spacing
    return np.meshgrid(axis, axis, axis, indexing="ij")  # z, y, x in mm


def ellipsoid(z, y, x, center, radii):
    cz, cy, cx = center
    rz, ry, rx = radii
    return ((z - cz) / rz) ** 2 + ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2 <= 1


def anatomy(z, y, x):
    return {
        "body": ellipsoid(z, y, x, (128, 128, 128), (120, 70, 100)),
        "lungs": ellipsoid(z, y, x, (175, 120, 85), (45, 40, 28))
        | ellipsoid(z, y, x, (175, 120, 171), (45, 40, 28)),
        "spine": ((y - 175) ** 2 + (x - 128) ** 2 <= 12**2) & (np.abs(z - 128) < 115),
        "liver": ellipsoid(z, y, x, (130, 120, 85), (25, 35, 30)),
        "bladder": ellipsoid(z, y, x, (30, 120, 128), (16, 16, 16)),
    }


def make_case(seed, lesion_count=(4, 8)):
    """Return native PET, CT and lesion-mask SimpleITK images plus lesion records."""
    rng = np.random.default_rng(seed)
    lesions = []
    zp, yp, xp = grid_points(PET_SPACING)
    organs = anatomy(zp, yp, xp)
    allowed = organs["body"] & ~organs["lungs"] & ~organs["bladder"] & ~organs["spine"]
    candidates = np.argwhere(allowed)
    for _ in range(rng.integers(*lesion_count, endpoint=True)):
        center = (candidates[rng.integers(len(candidates))] + 0.5) * PET_SPACING
        lesions.append(
            {
                "center_mm": center.round(1).tolist(),
                "radius_mm": float(rng.uniform(6, 14)),
                "uptake": float(rng.uniform(5, 12)),
            }
        )

    def lesion_mask(z, y, x):
        mask = np.zeros(z.shape, bool)
        for lesion in lesions:
            mask |= ellipsoid(z, y, x, lesion["center_mm"], [lesion["radius_mm"]] * 3)
        return mask

    # PET: activity map, blurred to mimic scanner resolution, plus noise.
    pet = np.where(organs["body"], 1.0, 0.02)
    pet[organs["liver"]] = 2.5
    pet[organs["lungs"]] = 0.3
    pet[organs["bladder"]] = 15.0  # bright, physiological, not labelled
    for lesion in lesions:
        sphere = ellipsoid(zp, yp, xp, lesion["center_mm"], [lesion["radius_mm"]] * 3)
        pet[sphere] = lesion["uptake"]
    pet_image = sitk.SmoothingRecursiveGaussian(sitk.GetImageFromArray(pet.astype(np.float32)), 1.5)
    pet = sitk.GetArrayFromImage(pet_image)
    pet = np.maximum(pet + rng.normal(0, 0.15, pet.shape) * np.sqrt(np.maximum(pet, 0)), 0)
    mask = lesion_mask(zp, yp, xp).astype(np.uint8)

    # CT: Hounsfield units on a finer grid; lesions are only slightly denser.
    zc, yc, xc = grid_points(CT_SPACING)
    ct_organs = anatomy(zc, yc, xc)
    ct = np.full(zc.shape, -1000.0)
    ct[ct_organs["body"]] = 40
    ct[ct_organs["lungs"]] = -800
    ct[ct_organs["liver"]] = 60
    ct[ct_organs["bladder"]] = 10
    ct[ct_organs["spine"]] = 700
    ct[lesion_mask(zc, yc, xc)] += 25
    ct += rng.normal(0, 15, ct.shape)

    def to_image(array, spacing, dtype):
        image = sitk.GetImageFromArray(array.astype(dtype))
        image.SetSpacing([spacing] * 3)
        image.SetOrigin([spacing / 2] * 3)
        return image

    return (
        to_image(pet, PET_SPACING, np.float32),
        to_image(ct, CT_SPACING, np.float32),
        to_image(mask, PET_SPACING, np.uint8),
        lesions,
    )


def prepared(case):
    pet, ct, mask, _ = case
    known = sitk.Image(mask.GetSize(), sitk.sitkUInt8) + 1
    known.CopyInformation(mask)
    images, _ = preprocess(pet, ct, mask, known, [MODEL_SPACING] * 3)
    names = ("pet_normalized", "ct_normalized", "mask", "annotation_valid", "image_valid")
    return {n: sitk.GetArrayFromImage(images[n]) for n in names}, images["mask"]


def batches(arrays_list, modality, patch, count, batch_size, seed):
    samples = []
    for i, arrays in enumerate(arrays_list):
        for p, _ in sample_patches(arrays, size=patch, count=count, seed=seed + i):
            samples.append(
                (
                    np.stack([p[n] for n in MODALITIES[modality]]),
                    p["mask"][None],
                    p["loss_valid"][None],
                )
            )
    out = []
    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        out.append(
            {
                key: torch.from_numpy(np.stack([s[k] for s in chunk])).float()
                for k, key in enumerate(("inputs", "target", "valid"))
            }
        )
    return out


def predict(model, arrays, modality, grid, native):
    inputs = torch.from_numpy(np.stack([arrays[n] for n in MODALITIES[modality]])[None]).float()
    model.eval()
    with torch.inference_mode():
        logits = sliding_window_inference(
            inputs, (64, 64, 64), 1, model, overlap=0.25, mode="gaussian"
        )
    probability = torch.sigmoid(logits)[0, 0].numpy()
    probability[arrays["image_valid"] == 0] = 0
    image = sitk.GetImageFromArray(probability)
    image.CopyInformation(grid)
    mapped = sitk.Resample(image, native, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0)
    return (sitk.GetArrayFromImage(mapped) >= 0.5).astype(np.uint8)


def score(prediction, target):
    voxels = voxel_metrics(prediction, target, np.ones_like(target))
    lesions = lesion_metrics(prediction, target)
    return {
        "dice": voxels["dice"],
        "precision": voxels["precision"],
        "recall": voxels["recall"],
        **lesions,
    }


def fmt(value):
    return "n/a" if value is None else f"{value:.3f}"


def figure(pet, target, predictions, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = int(target.sum(axis=(1, 2)).argmax())
    columns = [("PET + reference", None), *predictions.items()]
    fig, axes = plt.subplots(
        1, len(columns), figsize=(3.2 * len(columns), 3.4), constrained_layout=True
    )
    vmax = float(np.percentile(pet, 99.5))
    for ax, (name, prediction) in zip(axes, columns, strict=True):
        ax.imshow(pet[z], cmap="magma", vmin=0, vmax=vmax, origin="lower")
        ax.contour(target[z], levels=[0.5], colors="lime", linewidths=1)
        if prediction is not None:
            ax.contour(prediction[z], levels=[0.5], colors="cyan", linewidths=1)
        ax.set_title(name, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Synthetic phantom, test case: reference (green) vs prediction (cyan)", fontsize=10
    )
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("outputs/synthetic_demo"))
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing output folder"
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-cases", type=int, default=4)
    parser.add_argument("--patches", type=int, default=16, help="patches per training case")
    parser.add_argument(
        "--modalities", nargs="+", choices=list(MODALITIES), default=list(MODALITIES)
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--figure", type=Path, help="also save the comparison figure here")
    args = parser.parse_args()
    if args.output.exists():
        if not args.overwrite:
            parser.error(f"{args.output} exists; pass --overwrite or choose another --output")
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)

    seeds = {
        "train": [args.seed + i for i in range(args.train_cases)],
        "validation": [args.seed + 100],
        "test": [args.seed + 200],
    }
    cases = {split: [make_case(s) for s in ids] for split, ids in seeds.items()}
    data = {split: [prepared(c) for c in group] for split, group in cases.items()}
    test_pet, _, test_mask, test_lesions = cases["test"][0]
    native_target = sitk.GetArrayFromImage(test_mask)
    native_pet = sitk.GetArrayFromImage(test_pet)
    test_arrays, test_grid = data["test"][0]

    results = {}
    body = native_pet > 0.5
    threshold = float(np.percentile(native_pet[body], 99))
    results["pet_threshold_p99"] = score((native_pet >= threshold).astype(np.uint8), native_target)
    predictions = {"PET threshold": (native_pet >= threshold).astype(np.uint8)}

    patch = (32, 32, 32)
    for modality in args.modalities:
        config = TrainingRunConfig(
            model=UNetConfig(
                modality=modality,
                channels=[8, 16, 32],
                strides=[2, 2],
                patch_size=list(patch),
                batch_size=4,
                epochs=args.epochs,
                learning_rate=0.003,
                loss="dice_bce",
                seed=args.seed,
            ),
            loss=LossConfig(name="dice_bce"),
            patience=args.epochs,
            cpu_threads=max(1, min(4, torch.get_num_threads())),
        )
        train = batches([a for a, _ in data["train"]], modality, patch, args.patches, 4, args.seed)
        validation = batches(
            [a for a, _ in data["validation"]], modality, patch, 8, 4, args.seed + 50
        )
        run_dir = args.output / "training" / modality
        model, report = fit(config, train, validation, run_dir)
        # Evaluate the checkpoint with the lowest validation loss, as the real experiment does.
        model.load_state_dict(torch.load(run_dir / "best.pt", weights_only=False)["model"])
        prediction = predict(model, test_arrays, modality, test_grid, test_mask)
        results[f"unet_{modality}"] = score(prediction, native_target)
        results[f"unet_{modality}"]["best_validation_loss"] = min(
            h["validation_loss"] for h in report["history"]
        )
        predictions[{"pet": "U-Net PET", "ct": "U-Net CT", "pet_ct": "U-Net PET+CT"}[modality]] = (
            prediction
        )
        print(f"{modality}: dice={results[f'unet_{modality}']['dice']:.3f}", flush=True)

    summary = {
        "note": "Synthetic phantoms; demonstrates the pipeline, not clinical performance.",
        "seeds": seeds,
        "epochs": args.epochs,
        "test_lesions": test_lesions,
        "results": results,
    }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = [
        "| Method | Dice | Precision | Recall | Lesions detected | False-positive components |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {
        "pet_threshold_p99": "PET threshold (99th percentile)",
        "unet_pet": "U-Net, PET",
        "unet_ct": "U-Net, CT",
        "unet_pet_ct": "U-Net, PET+CT",
    }
    for name, r in results.items():
        rows.append(
            f"| {labels[name]} | {fmt(r['dice'])} | {fmt(r['precision'])} | {fmt(r['recall'])} | "
            f"{r['matched_components']}/{r['reference_components']} | "
            f"{r['false_positives_per_scan']} |"
        )
    (args.output / "results.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))
    figure(native_pet, native_target, predictions, args.output / "comparison.png")
    if args.figure:
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.output / "comparison.png", args.figure)


if __name__ == "__main__":
    main()
