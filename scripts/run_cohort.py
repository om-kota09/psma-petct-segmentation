"""Full-cohort experiment on TCIA PSMA-PET-CT-Lesions v2: prepare, train, evaluate.

  prepare   split patients 70/15/15, then convert each downloaded study to
            SUV/CT/mask arrays on a 4 mm grid (rerunnable; skips done cases)
  train     streaming U-Net training; checkpoint chosen on validation Dice
  evaluate  pick thresholds on validation, then score the test patients once
            on the native PET grid, with an SUV-threshold baseline and
            radiomic-feature agreement
  postprocess  pick a minimum component volume and SUVmax floor on
            validation, then score the test patients once with them
  locate-fp  describe where false-positive components sit (validation only)
  dice-scope  compare Dice on annotated planes with whole-volume Dice
            (validation only)

The dataset stays outside the repo. Outputs go under --outputs.
"""

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from petct.cohort import cohort_splits, load_privacy, prepare_study, study_assignments
from petct.data.splits import save_splits
from petct.evaluation.cohort_eval import (
    LESION_FEATURES,
    agreement,
    case_scores,
    dice_on_volume,
    filter_components,
    matched_lesion_pairs,
    native_probability,
    native_reference,
    patient_features,
    summarize,
)
from petct.evaluation.fp_regions import (
    false_positive_components,
    native_ct,
    summarize_false_positives,
)
from petct.models.checkpoint import load_checkpoint
from petct.models.unet import LesionUNet, UNetConfig
from petct.training.streaming import Case, StreamingConfig, train

MODEL_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
SUV_THRESHOLDS = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0)
MIN_VOLUMES_ML = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
MIN_SUVMAX = (0.0, 3.0, 4.0, 5.0, 6.0, 8.0)
# Fixed before tuning: keep validation Dice within 0.01 and lesion sensitivity
# within 0.02 of the unfiltered model, then take the fewest false positives.
DICE_TOLERANCE = 0.01
SENSITIVITY_TOLERANCE = 0.02


def downloaded(folder):
    return len(list(folder.glob("*/.complete"))) == 3


def prepare_one(folder, destination, partition):
    try:
        prepare_study(Path(folder), Path(destination), partition)
        return folder, None
    except Exception as error:  # recorded, not fatal for the cohort
        return folder, f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=2)}"


def command_prepare(args):
    privacy = load_privacy(args.outputs)
    split_path = args.outputs / "splits.json"
    if split_path.exists():
        splits = json.loads(split_path.read_text(encoding="utf-8"))
    else:
        rows = json.loads((args.root / "cohort.json").read_text(encoding="utf-8"))
        splits = cohort_splits(rows, privacy, seed=args.seed)
        save_splits(split_path, splits)
    print(json.dumps(splits["counts"]), flush=True)
    cases = args.outputs / "cases"
    failures_path = args.outputs / "prepare_failures.json"
    failures = (
        json.loads(failures_path.read_text(encoding="utf-8")) if failures_path.exists() else {}
    )
    while True:
        todo = [
            (folder, token, partition)
            for folder, token, partition in study_assignments(args.root, privacy, splits)
            if downloaded(folder)
            and not (cases / token / "meta.json").exists()
            and token not in failures
        ]
        if todo:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = {
                    pool.submit(prepare_one, str(f), str(cases / t), p): t for f, t, p in todo
                }
                for future in as_completed(futures):
                    _, error = future.result()
                    if error:
                        failures[futures[future]] = error
                        failures_path.write_text(json.dumps(failures, indent=1), encoding="utf-8")
                        print("FAILED", futures[future], error.splitlines()[0], flush=True)
            done = len(list(cases.glob("*/meta.json")))
            print(f"prepared {done} studies, {len(failures)} failed", flush=True)
        finished = args.download_log and "EXIT=" in args.download_log.read_text()
        if not args.wait or (finished and not todo):
            break
        time.sleep(60)


def partition_folders(outputs, partition):
    folders = []
    for meta in sorted((outputs / "cases").glob("*/meta.json")):
        if json.loads(meta.read_text(encoding="utf-8"))["partition"] == partition:
            folders.append(meta.parent)
    return folders


def command_train(args):
    config = StreamingConfig(
        model=UNetConfig(
            modality=args.modality,
            channels=args.channels,
            strides=[2] * (len(args.channels) - 1),
            patch_size=[args.patch] * 3,
            batch_size=args.batch,
            epochs=args.epochs,
            learning_rate=args.lr,
            seed=args.seed,
        ),
        steps_per_epoch=args.steps,
        validate_every=args.validate_every,
        workers=args.workers,
        cpu_threads=args.threads,
    )
    train_folders = partition_folders(args.outputs, "train")
    validation_folders = partition_folders(args.outputs, "validation")
    print(f"{len(train_folders)} train, {len(validation_folders)} validation studies", flush=True)
    train(config, train_folders, validation_folders, args.outputs / "runs" / args.run)


def load_model(run_dir):
    state, _ = load_checkpoint(run_dir / "best.pt")
    config = StreamingConfig.model_validate(
        json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    )
    model = LesionUNet(config.model)
    model.load_state_dict(state["model"])
    return model, config, state


def spacing_zyx(image):
    return tuple(reversed(image.GetSpacing()))


def tune_on_validation(args, model, config):
    model_rows = {t: [] for t in MODEL_THRESHOLDS}
    baseline_rows = {t: [] for t in SUV_THRESHOLDS}
    for folder in partition_folders(args.outputs, "validation"):
        suv_image, mask_image, known_image = native_reference(folder)
        suv = sitk.GetArrayFromImage(suv_image)
        target = sitk.GetArrayFromImage(mask_image)
        known = sitk.GetArrayFromImage(known_image)
        probability = native_probability(
            model, folder, config.model.modality, config.model.patch_size, mask_image
        )
        for t in MODEL_THRESHOLDS:
            model_rows[t].append(case_scores((probability >= t).astype(np.uint8), target, known))
        for t in SUV_THRESHOLDS:
            baseline_rows[t].append(case_scores((suv >= t).astype(np.uint8), target, known))
        print("validated", folder.name, flush=True)
    model_summary = {t: summarize(rows) for t, rows in model_rows.items()}
    baseline_summary = {t: summarize(rows) for t, rows in baseline_rows.items()}
    return {
        "model_threshold": max(model_summary, key=lambda t: model_summary[t]["mean_dice"]),
        "suv_threshold": max(baseline_summary, key=lambda t: baseline_summary[t]["mean_dice"]),
        "model": {str(t): s for t, s in model_summary.items()},
        "baseline": {str(t): s for t, s in baseline_summary.items()},
    }


def command_evaluate(args):
    run_dir = args.outputs / "runs" / args.run
    model, config, state = load_model(run_dir)
    tuning_path = run_dir / "validation_tuning.json"
    if tuning_path.exists():
        tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
    else:
        tuning = tune_on_validation(args, model, config)
        tuning["checkpoint_epoch"] = state["epoch"]
        tuning_path.write_text(json.dumps(tuning, indent=2), encoding="utf-8")
    print(json.dumps({k: tuning[k] for k in ("model_threshold", "suv_threshold")}), flush=True)
    if not args.test:
        return
    result_path = run_dir / "test_results.json"
    if result_path.exists() and not args.force:
        raise SystemExit(f"{result_path} exists: the test set has already been scored")
    t_model, t_suv = float(tuning["model_threshold"]), float(tuning["suv_threshold"])
    rows, pairs = [], []
    for folder in partition_folders(args.outputs, "test"):
        suv_image, mask_image, known_image = native_reference(folder)
        suv = sitk.GetArrayFromImage(suv_image)
        target = sitk.GetArrayFromImage(mask_image)
        known = sitk.GetArrayFromImage(known_image)
        spacing = spacing_zyx(mask_image)
        probability = native_probability(
            model, folder, config.model.modality, config.model.patch_size, mask_image
        )
        prediction = (probability >= t_model).astype(np.uint8)
        baseline = (suv >= t_suv).astype(np.uint8)
        row = {
            "case": folder.name,
            "model": case_scores(prediction, target, known),
            "baseline": case_scores(baseline, target, known),
            "features_reference": patient_features(suv, target, spacing),
            "features_model": patient_features(suv, prediction, spacing),
        }
        rows.append(row)
        for reference, predicted in matched_lesion_pairs(suv, prediction, target, spacing):
            pairs.append(
                {
                    "case": folder.name,
                    **{f"reference_{k}": reference[k] for k in LESION_FEATURES},
                    **{f"model_{k}": predicted[k] for k in LESION_FEATURES},
                }
            )
        print("tested", folder.name, f"dice={row['model']['dice']}", flush=True)
    patient_keys = rows[0]["features_reference"].keys()
    result = {
        "checkpoint_epoch": state["epoch"],
        "model_threshold": t_model,
        "suv_threshold": t_suv,
        "model": summarize([r["model"] for r in rows]),
        "baseline": summarize([r["baseline"] for r in rows]),
        "patient_feature_agreement": {
            k: agreement(
                [r["features_reference"][k] for r in rows],
                [r["features_model"][k] for r in rows],
            )
            for k in patient_keys
        },
        "lesion_feature_agreement": {
            k: agreement([p[f"reference_{k}"] for p in pairs], [p[f"model_{k}"] for p in pairs])
            for k in LESION_FEATURES
        },
        "cases": rows,
        "lesion_pairs": pairs,
    }
    result_path.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("model", "baseline")}, indent=1), flush=True)


def choose_filter(summaries):
    """Pick the filter setting by the rule fixed in DICE/SENSITIVITY_TOLERANCE."""
    plain = summaries[(0.0, 0.0)]
    allowed = [
        key
        for key, s in summaries.items()
        if s["mean_dice"] >= plain["mean_dice"] - DICE_TOLERANCE
        and s["lesion_sensitivity"] >= plain["lesion_sensitivity"] - SENSITIVITY_TOLERANCE
    ]
    return min(
        allowed,
        key=lambda k: (
            summaries[k]["false_positive_components_per_patient"],
            -summaries[k]["mean_dice"],
            k,
        ),
    )


def scored_cases(args, model, config, partition, settings, t_model):
    """Score every filter setting on one partition, one inference per patient."""
    rows = {key: [] for key in settings}
    for folder in partition_folders(args.outputs, partition):
        suv_image, mask_image, known_image = native_reference(folder)
        suv = sitk.GetArrayFromImage(suv_image)
        target = sitk.GetArrayFromImage(mask_image)
        known = sitk.GetArrayFromImage(known_image)
        spacing = spacing_zyx(mask_image)
        probability = native_probability(
            model, folder, config.model.modality, config.model.patch_size, mask_image
        )
        prediction = (probability >= t_model).astype(np.uint8)
        for key in settings:
            kept = filter_components(prediction, suv, spacing, *key)
            rows[key].append({"case": folder.name, **case_scores(kept, target, known)})
        print(partition, folder.name, flush=True)
    return rows


def command_postprocess(args):
    torch.set_num_threads(args.threads)
    run_dir = args.outputs / "runs" / args.run
    model, config, _ = load_model(run_dir)
    tuning = json.loads((run_dir / "validation_tuning.json").read_text(encoding="utf-8"))
    t_model = float(tuning["model_threshold"])
    tuning_path = run_dir / "postprocess_tuning.json"
    if tuning_path.exists():
        chosen = tuple(json.loads(tuning_path.read_text(encoding="utf-8"))["chosen"])
    else:
        grid = [(v, s) for v in MIN_VOLUMES_ML for s in MIN_SUVMAX]
        rows = scored_cases(args, model, config, "validation", grid, t_model)
        summaries = {key: summarize(r) for key, r in rows.items()}
        chosen = choose_filter(summaries)
        tuning_path.write_text(
            json.dumps(
                {
                    "model_threshold": t_model,
                    "rule": f"validation Dice within {DICE_TOLERANCE} and lesion sensitivity "
                    f"within {SENSITIVITY_TOLERANCE} of unfiltered; fewest FP components",
                    "chosen": list(chosen),
                    "settings": [
                        {"min_volume_ml": v, "min_suvmax": s, **summaries[(v, s)]} for v, s in grid
                    ],
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    print(json.dumps({"min_volume_ml": chosen[0], "min_suvmax": chosen[1]}), flush=True)
    if not args.test:
        return
    result_path = run_dir / "test_postprocess.json"
    if result_path.exists() and not args.force:
        raise SystemExit(f"{result_path} exists: the test set has already been scored")
    if chosen == (0.0, 0.0):
        raise SystemExit("validation chose no filtering; nothing new to score on test")
    rows = scored_cases(args, model, config, "test", [(0.0, 0.0), chosen], t_model)
    result = {
        "model_threshold": t_model,
        "min_volume_ml": chosen[0],
        "min_suvmax": chosen[1],
        "unfiltered": summarize(rows[(0.0, 0.0)]),
        "filtered": summarize(rows[chosen]),
        "cases_unfiltered": rows[(0.0, 0.0)],
        "cases_filtered": rows[chosen],
    }
    result_path.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("unfiltered", "filtered")}, indent=1), flush=True)


def command_locate_fp(args):
    """Validation patients only: the test set is never opened here."""
    torch.set_num_threads(args.threads)
    run_dir = args.outputs / "runs" / args.run
    model, config, _ = load_model(run_dir)
    t_model = float(
        json.loads((run_dir / "validation_tuning.json").read_text(encoding="utf-8"))[
            "model_threshold"
        ]
    )
    floors = tuple(
        json.loads((run_dir / "postprocess_tuning.json").read_text(encoding="utf-8"))["chosen"]
    )
    records = {"unfiltered": [], "filtered": []}
    lesion_free = {"unfiltered": [], "filtered": []}
    for folder in partition_folders(args.outputs, "validation"):
        suv_image, mask_image, _ = native_reference(folder)
        suv = sitk.GetArrayFromImage(suv_image)
        target = sitk.GetArrayFromImage(mask_image)
        ct = native_ct(Case(folder, mmap=False), mask_image)
        probability = native_probability(
            model, folder, config.model.modality, config.model.patch_size, mask_image
        )
        prediction = (probability >= t_model).astype(np.uint8)
        filtered = filter_components(prediction, suv, spacing_zyx(mask_image), *floors)
        for name, mask in (("unfiltered", prediction), ("filtered", filtered)):
            found = false_positive_components(mask, target, suv, ct, mask_image)
            records[name].append(found)
            if not target.any():
                lesion_free[name].append(found)
        print("located", folder.name, flush=True)
    result = {
        "model_threshold": t_model,
        "filter": {"min_volume_ml": floors[0], "min_suvmax": floors[1]},
        "definition": "predicted 26-connected components touching no reference lesion",
        **{name: summarize_false_positives(r) for name, r in records.items()},
        "lesion_free_patients": {
            name: summarize_false_positives(r) for name, r in lesion_free.items()
        },
    }
    (run_dir / "fp_regions_validation.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8"
    )
    print(json.dumps(result, indent=1), flush=True)


def command_dice_scope(args):
    """Validation patients only: how much does scoring on annotated planes flatter Dice?

    TCIA's SEG objects encode only lesion-bearing planes, and voxel metrics are
    scored on the encoded planes. This scores the same predictions on the whole
    native volume as well, for the model (with and without the chosen filter)
    and for the SUV baseline. The test set is never opened here.
    """
    torch.set_num_threads(args.threads)
    run_dir = args.outputs / "runs" / args.run
    model, config, _ = load_model(run_dir)
    tuning = json.loads((run_dir / "validation_tuning.json").read_text(encoding="utf-8"))
    t_model, t_suv = float(tuning["model_threshold"]), float(tuning["suv_threshold"])
    floors = tuple(
        json.loads((run_dir / "postprocess_tuning.json").read_text(encoding="utf-8"))["chosen"]
    )
    methods = ("model", "model_filtered", "baseline")
    rows = {(m, scope): [] for m in methods for scope in ("planes", "volume")}
    planes = []
    for folder in partition_folders(args.outputs, "validation"):
        suv_image, mask_image, known_image = native_reference(folder)
        suv = sitk.GetArrayFromImage(suv_image)
        target = sitk.GetArrayFromImage(mask_image)
        known = sitk.GetArrayFromImage(known_image)
        probability = native_probability(
            model, folder, config.model.modality, config.model.patch_size, mask_image
        )
        prediction = (probability >= t_model).astype(np.uint8)
        masks = {
            "model": prediction,
            "model_filtered": filter_components(prediction, suv, spacing_zyx(mask_image), *floors),
            "baseline": (suv >= t_suv).astype(np.uint8),
        }
        for name, mask in masks.items():
            rows[(name, "planes")].append(case_scores(mask, target, known))
            rows[(name, "volume")].append(
                {**case_scores(mask, target, known), **dice_on_volume(mask, target)}
            )
        planes.append(float(known.any(axis=(1, 2)).mean()))
        print("scoped", folder.name, flush=True)
    result = {
        "model_threshold": t_model,
        "suv_threshold": t_suv,
        "filter": {"min_volume_ml": floors[0], "min_suvmax": floors[1]},
        "median_share_of_planes_annotated": float(np.median(planes)),
        "dice": {f"{name}_{scope}": summarize(r) for (name, scope), r in rows.items()},
    }
    (run_dir / "dice_scope_validation.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8"
    )
    print(json.dumps(result, indent=1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--root", type=Path, required=True)
    prepare.add_argument("--outputs", type=Path, default=Path("outputs/cohort"))
    prepare.add_argument("--workers", type=int, default=3)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--wait", action="store_true", help="keep going while downloading")
    prepare.add_argument("--download-log", type=Path, help="stop waiting once this log has EXIT=")
    training = sub.add_parser("train")
    training.add_argument("--outputs", type=Path, default=Path("outputs/cohort"))
    training.add_argument("--run", required=True)
    training.add_argument("--modality", choices=["pet", "ct", "pet_ct"], default="pet_ct")
    training.add_argument("--channels", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    training.add_argument("--patch", type=int, default=64)
    training.add_argument("--batch", type=int, default=4)
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--steps", type=int, default=250)
    training.add_argument("--lr", type=float, default=1e-3)
    training.add_argument("--validate-every", type=int, default=5)
    training.add_argument("--workers", type=int, default=3)
    training.add_argument("--threads", type=int, default=8)
    training.add_argument("--seed", type=int, default=42)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--outputs", type=Path, default=Path("outputs/cohort"))
    evaluate.add_argument("--run", required=True)
    evaluate.add_argument("--test", action="store_true", help="score the held-out test set")
    evaluate.add_argument("--force", action="store_true", help="rescore an already-scored test set")
    post = sub.add_parser("postprocess")
    post.add_argument("--outputs", type=Path, default=Path("outputs/cohort"))
    post.add_argument("--run", required=True)
    post.add_argument("--test", action="store_true", help="score the held-out test set")
    post.add_argument("--force", action="store_true", help="rescore an already-scored test set")
    post.add_argument("--threads", type=int, default=4)
    locate = sub.add_parser("locate-fp")
    locate.add_argument("--outputs", type=Path, default=Path("outputs/cohort"))
    locate.add_argument("--run", required=True)
    locate.add_argument("--threads", type=int, default=4)
    scope = sub.add_parser("dice-scope")
    scope.add_argument("--outputs", type=Path, default=Path("outputs/cohort"))
    scope.add_argument("--run", required=True)
    scope.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    commands = {
        "prepare": command_prepare,
        "train": command_train,
        "evaluate": command_evaluate,
        "postprocess": command_postprocess,
        "locate-fp": command_locate_fp,
        "dice-scope": command_dice_scope,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
