"""Matched three-modality technical experiment on the frozen local subset."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import yaml
from monai.inferers import sliding_window_inference

from petct.data.discovery import discover, group_series
from petct.data.pairing import pair_studies
from petct.data.pet_audit import audit_pet
from petct.data.privacy import Privacy
from petct.data.splits import validate_partitions
from petct.evaluation.baseline import voxel_metrics
from petct.evaluation.error_analysis import analyze, panel
from petct.evaluation.lesions import lesion_metrics
from petct.evaluation.native_baseline import reviewed_seg
from petct.evaluation.quantitative import measure_components, write_measurements
from petct.imaging.preprocess import load_mask, load_volume
from petct.training.augmentation import AugmentationConfig, augment_patch
from petct.training.engine import TrainingRunConfig, fit
from petct.training.patches import read_inputs, sample_patches
from petct.utils.config import UniqueKeyLoader


def load_partition(outputs, split, name, split_hash, size, seed=42):
    samples, fingerprints = [], {}
    for row in sorted(split["partitions"][name], key=lambda r: r["study_instance_uid"]):
        folder = outputs / "preprocessed" / row["study_instance_uid"]
        raw = (folder / "provenance.json").read_bytes()
        provenance = json.loads(raw)
        if (
            provenance.get("split_sha256") != split_hash
            or provenance.get("partition") != name
            or provenance.get("study") != row["study_instance_uid"]
        ):
            raise ValueError("Preprocessing provenance disagrees with frozen split")
        arrays = read_inputs(folder)
        fingerprints[row["study_instance_uid"]] = {
            "provenance": hashlib.sha256(raw).hexdigest(),
            "arrays": {n: hashlib.sha256(a.tobytes()).hexdigest() for n, a in arrays.items()},
        }
        for patch, _ in sample_patches(arrays, size=tuple(size), count=8, seed=seed):
            samples.append(patch)
    return samples, fingerprints


def batches(samples, modality):
    names = (
        ["pet_normalized", "ct_normalized"] if modality == "pet_ct" else [modality + "_normalized"]
    )
    return [
        {
            "inputs": torch.from_numpy(np.stack([p[n] for n in names])[None]).float(),
            "target": torch.from_numpy(p["mask"][None, None]).float(),
            "valid": torch.from_numpy(p["loss_valid"][None, None]).float(),
        }
        for p in samples
    ]


def validate_ablation_control(control, config, evidence):
    """Reject reuse when the frozen control differs from the proposed experiment."""
    if control["config"] != config.model_dump() or control["evidence"] != evidence:
        raise ValueError("Ablation configuration or inputs differ from the core-experiment control")
    if control["augmentation"] is not False:
        raise ValueError("Ablation requires an unaugmented control")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--config", type=Path, default=Path("configs/core_smoke.yaml"))
    parser.add_argument("--technical-smoke", action="store_true", required=True)
    parser.add_argument("--resume-experiment", action="store_true")
    parser.add_argument(
        "--ablation", action="store_true", help="Run PET+CT augmentation and Dice-only arms"
    )
    parser.add_argument(
        "--quantify", action="store_true", help="Write native predicted-region volume reports"
    )
    parser.add_argument("--error-analysis", action="store_true")
    args = parser.parse_args()
    if args.error_analysis and (args.ablation or not args.resume_experiment):
        parser.error("--error-analysis requires completed core experiment with --resume-experiment")
    error_records = []
    if args.error_analysis:
        comparison_rows = list(
            csv.DictReader((args.outputs / "reports" / "modality_comparison.csv").open())
        )
        error_root = args.outputs / "error_analysis"
        error_root.mkdir(parents=True, exist_ok=False)
    if args.quantify and (args.ablation or not args.resume_experiment):
        parser.error("--quantify requires the completed core experiment with --resume-experiment")
    if args.quantify and not (args.outputs / "reports" / "modality_comparison.csv").is_file():
        parser.error("--quantify requires the completed modality comparison CSV")
    config = TrainingRunConfig.model_validate(
        yaml.load(args.config.read_text(), Loader=UniqueKeyLoader)
    )
    if config.model.batch_size != 1 or config.device != "cpu":
        raise ValueError("This audited smoke adapter requires batch size 1 and CPU")
    raw = (args.outputs / "splits.json").read_bytes()
    split_hash = hashlib.sha256(raw).hexdigest()
    split = json.loads(raw)
    validate_partitions(split["partitions"])
    baseline = json.loads((args.outputs / "reports" / "baseline_native.json").read_text())
    if baseline["split_sha256"] != split_hash or any(
        (a.get("independent_audit") or {}).get("exact_match") is not True for a in baseline["audit"]
    ):
        raise ValueError("Independent native-reference audit required")
    evidence = {
        "technical_smoke_only": True,
        "split_sha256": split_hash,
        **{
            n + "_patients": sorted({r["patient_id"] for r in split["partitions"][n]})
            for n in ["train", "validation", "test"]
        },
    }
    train, train_hash = load_partition(
        args.outputs, split, "train", split_hash, config.model.patch_size, config.model.seed
    )
    validation, val_hash = load_partition(
        args.outputs, split, "validation", split_hash, config.model.patch_size, config.model.seed
    )
    evidence.update(train_sources=train_hash, validation_sources=val_hash)
    if args.ablation:
        control = json.loads(
            (args.outputs / "training" / "core_smoke" / "protocol.json").read_text()
        )
        validate_ablation_control(control, config, evidence)
    run_root = args.outputs / "training" / ("ablation_smoke" if args.ablation else "core_smoke")
    if args.resume_experiment:
        if not run_root.is_dir():
            raise ValueError("Experiment directory not found")
    else:
        run_root.mkdir(parents=True, exist_ok=False)
    models = {}
    arms = ["pet_ct_augmented", "pet_ct_dice"] if args.ablation else ["pet", "ct", "pet_ct"]
    augmentation_records = {}
    for arm in arms:
        mode = "pet_ct" if args.ablation else arm
        settings = config.model_copy(deep=True)
        settings.model.modality = mode
        arm_train = train
        arm_evidence = dict(evidence)
        if arm == "pet_ct_dice":
            settings.model.loss = "dice"
            settings.loss.name = "dice"
        if arm == "pet_ct_augmented":
            augmented = [
                augment_patch(
                    p,
                    AugmentationConfig(enabled=True),
                    seed=config.model.seed + i,
                    partition="train",
                )
                for i, p in enumerate(train)
            ]
            arm_train = [p for p, _ in augmented]
            augmentation_records[arm] = [record for _, record in augmented]
            arm_evidence["augmentation"] = {
                "config": AugmentationConfig(enabled=True).model_dump(),
                "schedule": "one_fixed_transform_per_training_patch_reused_each_epoch",
                "records": augmentation_records[arm],
            }
        model, report = fit(
            settings,
            batches(arm_train, mode),
            batches(validation, mode),
            run_root / arm,
            scope="real_subset_smoke",
            data_provenance=arm_evidence,
            resume=args.resume_experiment and (run_root / arm / "last.pt").exists(),
        )
        state = torch.load(run_root / arm / "best.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        model.eval()
        models[arm] = (model, report, state["epoch"])
        print(f"{arm}: training completed; selected epoch {state['epoch']}", flush=True)
    if not (args.outputs / ".privacy_key").exists():
        raise ValueError("Existing inspection privacy key required")
    privacy = Privacy.local(args.outputs)
    objects, _, _ = discover(args.dataset_root)
    pairs = pair_studies(group_series(objects), objects)
    results = []
    measured_lesions, measured_patients = [], []
    for row in split["partitions"]["test"]:
        matched = [
            p
            for p in pairs
            if privacy.token("study", p["key"][1]) == row["study_instance_uid"]
            and privacy.token("patient", p["key"][0]) == row["patient_id"]
        ]
        if len(matched) != 1 or matched[0]["status"] != "complete":
            raise ValueError("Frozen native test study not found")
        chosen = matched[0]["selected"]
        for mode in ["pet", "ct", "seg"]:
            if privacy.token("series", chosen[mode]["key"][2]) != row[mode]:
                raise ValueError("Frozen series mismatch")
        reviewed_seg(chosen["seg"])
        pet_audit = audit_pet(chosen["pet"])
        native, frames = load_volume(chosen["pet"])
        reference, _ = load_mask(chosen["seg"], native, frames)
        if args.error_analysis:
            native_ct, _ = load_volume(chosen["ct"])
            ct_view = sitk.GetArrayFromImage(
                sitk.Resample(
                    native_ct,
                    native,
                    sitk.Transform(3, sitk.sitkIdentity),
                    sitk.sitkLinear,
                    float("nan"),
                )
            )
        target = sitk.GetArrayFromImage(reference)
        baseline_score = next(
            s for s in baseline["test_scores"] if s["study"] == row["study_instance_uid"]
        )
        if (
            hashlib.sha256(sitk.GetArrayFromImage(native).tobytes()).hexdigest()
            != baseline_score["pet_sha256"]
        ):
            raise ValueError("Native PET changed since baseline")
        audit = next(a for a in baseline["audit"] if a["study"] == row["study_instance_uid"])
        if hashlib.sha256(target.tobytes()).hexdigest() != audit["reference_sha256"]:
            raise ValueError("Native reference changed since independent audit")
        folder = args.outputs / "preprocessed" / row["study_instance_uid"]
        prov = json.loads((folder / "provenance.json").read_text())
        if (
            prov["split_sha256"] != split_hash
            or prov["partition"] != "test"
            or prov.get("study") != row["study_instance_uid"]
        ):
            raise ValueError("Test preprocessing provenance mismatch")
        arrays = read_inputs(folder)
        grid = sitk.ReadImage(str(folder / "mask.nii.gz"))
        for arm, (model, report, epoch) in models.items():
            mode = "pet_ct" if args.ablation else arm
            names = (
                ["pet_normalized", "ct_normalized"] if mode == "pet_ct" else [mode + "_normalized"]
            )
            inputs = torch.from_numpy(np.stack([arrays[n] for n in names])[None]).float()
            with torch.inference_mode():
                logits = sliding_window_inference(
                    inputs, (64, 64, 64), 1, model, overlap=0.25, mode="gaussian"
                )
                probability = torch.sigmoid(logits)[0, 0].numpy()
            probability[arrays["image_valid"] == 0] = 0
            image = sitk.GetImageFromArray(probability)
            image.CopyInformation(grid)
            mapped = sitk.Resample(
                image, native, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0
            )
            prediction = (sitk.GetArrayFromImage(mapped) >= 0.5).astype(np.uint8)
            voxels = voxel_metrics(prediction, target, np.ones_like(target))
            lesions = lesion_metrics(prediction, target)
            results.append(
                {
                    "modality": arm,
                    "study": row["study_instance_uid"],
                    "scope": "three_patient_technical_smoke_not_generalizable",
                    "selected_epoch": epoch,
                    "run_id": report["metadata"]["run_id"],
                    **{k: voxels[k] for k in ["dice", "iou", "precision", "recall"]},
                    "lesion_sensitivity": lesions["lesion_sensitivity"],
                    "false_positives_per_scan": lesions["false_positives_per_scan"],
                    "hausdorff_mm": None,
                    "hausdorff_status": "deferred_surface_metric_not_validated",
                    "prediction_sha256": hashlib.sha256(prediction.tobytes()).hexdigest(),
                    "reference_sha256": audit["reference_sha256"],
                }
            )
            if args.error_analysis:
                expected = next(
                    r
                    for r in comparison_rows
                    if r["study"] == row["study_instance_uid"] and r["modality"] == arm
                )
                if expected["prediction_sha256"] != results[-1]["prediction_sha256"]:
                    raise ValueError("Prediction changed since frozen comparison")
                errors = analyze(prediction, target, native.GetSpacing())
                errors.update(
                    model=arm,
                    study=row["study_instance_uid"],
                    prediction_sha256=results[-1]["prediction_sha256"],
                )
                error_records.append(errors)
                panel(
                    sitk.GetArrayFromImage(native),
                    ct_view,
                    prediction,
                    target,
                    errors,
                    native.GetSpacing(),
                    error_root / (arm + "_" + row["study_instance_uid"] + ".png"),
                    arm,
                )
            if args.quantify:
                lesion_rows, patient_row = measure_components(
                    prediction,
                    native,
                    patient=row["patient_id"],
                    study=row["study_instance_uid"],
                    model=arm,
                    prediction_sha256=results[-1]["prediction_sha256"],
                    suv_status="unavailable_unvalidated_quantitation:" + pet_audit["reason"],
                )
                measured_lesions.extend(lesion_rows)
                measured_patients.append(patient_row)
            print(f"{arm}: native-grid test scoring completed", flush=True)
    path = (
        args.outputs
        / "reports"
        / ("ablation_comparison.csv" if args.ablation else "modality_comparison.csv")
    )
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
    contents = stream.getvalue()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as existing:
            if existing.read() != contents:
                raise ValueError("Existing comparison differs; preserve before a new experiment")
    else:
        with path.open("x", newline="", encoding="utf-8") as output:
            output.write(contents)
    if args.error_analysis:
        report = {
            "scope": "one_test_study_no_patient_ranking_or_generalization",
            "selection": "all_core_models; max FP/FN slices; smallest/largest reference components",
            "size_categories": "relative extrema only; no clinical small/large thresholds",
            "cases": error_records,
        }
        (error_root / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        lines = [
            "# Technical error analysis",
            "",
            "Only one test study: best/worst patient ranking is unavailable.",
            "Reference components are operational regions, not adjudicated clinical instances.",
            "CT is shown by DICOM coordinates; alignment has not been fully reviewed.",
            "",
        ]
        for record in error_records:
            m = record["voxel_metrics"]
            lines.append(
                f"- {record['model']}: Dice {m['dice']:.8f}; "
                f"precision {m['precision']:.8f}; recall {m['recall']:.6f}; "
                f"zero-overlap components: {record['missed_reference_components_no_overlap']}."
            )
        lines += [
            "",
            "Very low precision indicates extensive predicted foreground outside the reference.",
            "Component overlap does not establish separate-lesion detection or clinical accuracy.",
        ]
        (error_root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.quantify:
        write_measurements(args.outputs / "reports", measured_lesions, measured_patients)
    (run_root / "protocol.json").write_text(
        json.dumps(
            {
                "evidence": evidence,
                "config": config.model_dump(),
                "patches_per_study": 8,
                "patch_positive_fraction": 0.5,
                "augmentation": augmentation_records if args.ablation else False,
                "arms": arms,
                "inference_roi": [64, 64, 64],
                "overlap": 0.25,
                "prediction_threshold": 0.5,
                "native_mapping": "linear_probabilities_then_threshold",
                "test_results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
