"""Profile the frozen technical pipeline without altering its original outputs."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import monai
import numpy as np
import SimpleITK as sitk
import torch
import yaml
from monai.inferers import sliding_window_inference

from petct.data.discovery import discover, group_series
from petct.data.pairing import pair_studies
from petct.data.privacy import Privacy
from petct.data.splits import validate_partitions
from petct.imaging.preprocess import load_mask, load_volume, preprocess
from petct.models.unet import LesionUNet
from petct.training.engine import TrainingRunConfig, fit
from petct.training.experiment import batches, load_partition
from petct.utils.config import UniqueKeyLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    root = args.outputs / "profiling"
    root.mkdir(parents=True, exist_ok=False)
    config = TrainingRunConfig.model_validate(
        yaml.load(Path("configs/core_smoke.yaml").read_text(), Loader=UniqueKeyLoader)
    )
    if config.device != "cpu" or config.model.epochs != 2:
        raise ValueError("This profile is scoped to the two-epoch CPU smoke configuration")
    torch.set_num_threads(config.cpu_threads)
    raw = (args.outputs / "splits.json").read_bytes()
    split_hash = hashlib.sha256(raw).hexdigest()
    split = json.loads(raw)
    validate_partitions(split["partitions"])
    protocol = json.loads((args.outputs / "training/core_smoke/protocol.json").read_text())
    if (
        protocol["config"] != config.model_dump()
        or protocol["evidence"]["split_sha256"] != split_hash
    ):
        raise ValueError("Frozen control differs")
    if len(split["partitions"]["test"]) != 1:
        raise ValueError("This bounded profile requires the current single test study")
    row = split["partitions"]["test"][0]
    if not (args.outputs / ".privacy_key").exists():
        raise ValueError("Existing privacy key required")
    privacy = Privacy.local(args.outputs)
    start = time.perf_counter()
    objects, _, _ = discover(args.dataset_root)
    pairs = pair_studies(group_series(objects), objects)
    discovery_seconds = time.perf_counter() - start
    selected = [
        p
        for p in pairs
        if privacy.token("study", p["key"][1]) == row["study_instance_uid"]
        and privacy.token("patient", p["key"][0]) == row["patient_id"]
    ]
    if len(selected) != 1 or selected[0]["status"] != "complete":
        raise ValueError("Frozen study not found")
    chosen = selected[0]["selected"]
    for name in ("pet", "ct", "seg"):
        if privacy.token("series", chosen[name]["key"][2]) != row[name]:
            raise ValueError("Series mismatch")
    start = time.perf_counter()
    native, frames = load_volume(chosen["pet"])
    ct, _ = load_volume(chosen["ct"])
    mask, known = load_mask(chosen["seg"], native, frames)
    load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    images, metadata = preprocess(native, ct, mask, known, (4, 4, 4))
    resample_seconds = time.perf_counter() - start
    destination = root / "preprocessed"
    destination.mkdir()
    start = time.perf_counter()
    for name, image in images.items():
        sitk.WriteImage(image, str(destination / (name + ".nii.gz")))
    write_seconds = time.perf_counter() - start
    for name, image in images.items():
        previous = sitk.ReadImage(
            str(args.outputs / "preprocessed" / row["study_instance_uid"] / (name + ".nii.gz"))
        )
        if not np.array_equal(sitk.GetArrayFromImage(image), sitk.GetArrayFromImage(previous)):
            raise ValueError("Preprocessed values changed")
    print("Preprocessing profiled; all seven arrays reproduced exactly", flush=True)
    train, train_hash = load_partition(
        args.outputs, split, "train", split_hash, config.model.patch_size, config.model.seed
    )
    val, val_hash = load_partition(
        args.outputs, split, "validation", split_hash, config.model.patch_size, config.model.seed
    )
    evidence = protocol["evidence"]
    if train_hash != evidence["train_sources"] or val_hash != evidence["validation_sources"]:
        raise ValueError("Training inputs changed")
    runs = []
    for mode in ("pet", "ct", "pet_ct"):
        settings = config.model_copy(deep=True)
        settings.model.modality = mode
        elapsed, per_epoch = 0, []
        for epoch in (1, 2):
            settings.model.epochs = epoch
            _, report = fit(
                settings,
                batches(train, mode),
                batches(val, mode),
                root / mode,
                resume=epoch > 1,
                scope="real_subset_smoke",
                data_provenance=evidence,
            )
            per_epoch.append(report["runtime_seconds"] - elapsed)
            elapsed = report["runtime_seconds"]
        original = torch.load(
            args.outputs / "training/core_smoke" / mode / "best.pt",
            weights_only=True,
            map_location="cpu",
        )
        repeated = torch.load(root / mode / "best.pt", weights_only=True, map_location="cpu")
        if any(not torch.equal(v, repeated["model"][k]) for k, v in original["model"].items()):
            raise ValueError("Repeated training differs from control")
        model = LesionUNet(settings.model).eval()
        model.load_state_dict(original["model"])
        names = ["pet_normalized", "ct_normalized"] if mode == "pet_ct" else [mode + "_normalized"]
        inputs = torch.from_numpy(
            np.stack([sitk.GetArrayFromImage(images[n]) for n in names])[None]
        ).float()
        counter = {"windows": 0, "spatial_voxels_with_repeats": 0}

        def count(module, inputs, output, counter=counter):
            counter["windows"] += int(inputs[0].shape[0])
            counter["spatial_voxels_with_repeats"] += int(
                inputs[0].shape[0] * np.prod(inputs[0].shape[2:])
            )

        handle = model.register_forward_hook(count)
        start = time.perf_counter()
        with torch.inference_mode():
            logits = sliding_window_inference(
                inputs, (64, 64, 64), 1, model, overlap=0.25, mode="gaussian"
            )
            probability = torch.sigmoid(logits)[0, 0].numpy()
        network_seconds = time.perf_counter() - start
        handle.remove()
        start = time.perf_counter()
        probability[sitk.GetArrayFromImage(images["image_valid"]) == 0] = 0
        image = sitk.GetImageFromArray(probability)
        image.CopyInformation(sitk.ReadImage(str(destination / "mask.nii.gz")))
        mapped = sitk.Resample(
            image, native, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0
        )
        prediction = (sitk.GetArrayFromImage(mapped) >= 0.5).astype(np.uint8)
        mapping_seconds = time.perf_counter() - start
        digest = hashlib.sha256(prediction.tobytes()).hexdigest()
        expected = next(r for r in protocol["test_results"] if r["modality"] == mode)
        if digest != expected["prediction_sha256"]:
            raise ValueError("Inference changed from frozen prediction")
        runs.append(
            {
                "model": mode,
                "parameters": sum(p.numel() for p in model.parameters()),
                "epoch_train_and_validation_seconds": per_epoch,
                "train_patches_per_epoch": len(train),
                "validation_patches_per_epoch": len(val),
                "spatial_voxels_per_patch": int(np.prod(config.model.patch_size)),
                "inference_network_seconds": network_seconds,
                "native_mapping_threshold_seconds": mapping_seconds,
                "inference_total_seconds": network_seconds + mapping_seconds,
                **counter,
                "peak_gpu_bytes": None,
                "gpu_status": "not_applicable_cpu_run",
                "prediction_sha256": digest,
                "training_weights_match_control": True,
            }
        )
        print(mode + ": training and inference profiled; control reproduced", flush=True)
    result = {
        "scope": "single_study_single_repetition_CPU_technical_profile",
        "study": row["study_instance_uid"],
        "split_sha256": split_hash,
        "torch": torch.__version__,
        "monai": monai.__version__,
        "cpu_threads": config.cpu_threads,
        "sitk_threads": sitk.ProcessObject.GetGlobalDefaultNumberOfThreads(),
        "cuda_available": torch.cuda.is_available(),
        "optimizations_applied": False,
        "discovery_seconds_all_subset": discovery_seconds,
        "preprocessing": {
            "load_native_seconds": load_seconds,
            "resample_normalize_seconds": resample_seconds,
            "write_seven_nifti_seconds": write_seconds,
            "total_seconds": load_seconds + resample_seconds + write_seconds,
            "target_spatial_voxels": int(np.prod(metadata["size_xyz"])),
            "all_arrays_match_control": True,
        },
        "models": runs,
    }
    (root / "profile.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
