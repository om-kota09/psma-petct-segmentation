"""Full-cohort experiment on TCIA PSMA-PET-CT-Lesions v2: prepare, train, evaluate.

Steps, in order:

  status       torch-free checklist of what is done under --outputs, ending
               with the next command to run
  prepare      split patients 70/15/15, then convert each downloaded study to
               SUV/CT/mask arrays on a 4 mm grid (rerunnable; skips done cases)
  train        streaming U-Net training; checkpoint chosen on validation Dice
               (rerun the same command to resume from last.pt)
  evaluate     pick thresholds on validation; with --test, score the test
               patients once on the native PET grid, with an SUV-threshold
               baseline and radiomic-feature agreement
  postprocess  pick a minimum component volume and SUVmax floor on
               validation; with --test, score the test patients once with them
  locate-fp    describe where false-positive components sit (validation only)
  dice-scope   compare Dice on annotated planes with whole-volume Dice
               (validation only)

The test set is scored once. --force rescoring moves the earlier result to
<name>.<UTC timestamp>.json first, so the record of the first scoring is kept.

The dataset stays outside the repo. Outputs go under --outputs.
"""

import argparse
import json
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

MODEL_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
SUV_THRESHOLDS = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0)
MIN_VOLUMES_ML = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
MIN_SUVMAX = (0.0, 3.0, 4.0, 5.0, 6.0, 8.0)
# Fixed before tuning: keep validation Dice within 0.01 and lesion sensitivity
# within 0.02 of the unfiltered model, then take the fewest false positives.
DICE_TOLERANCE = 0.01
SENSITIVITY_TOLERANCE = 0.02

SCRIPT = "python scripts/run_cohort.py"
DEFAULT_OUTPUTS = Path("outputs/cohort")
VALIDATION_ANALYSES = ("fp_regions_validation.json", "dice_scope_validation.json")


def fail(message):
    """Stop with a one-line message and exit status 2 (no traceback)."""
    print(f"run_cohort: error: {message}", file=sys.stderr, flush=True)
    raise SystemExit(2)


def require(path, hint):
    """Fail fast when a prerequisite file is missing."""
    if not Path(path).exists():
        fail(f"{Path(path).as_posix()} not found. {hint}")


def set_threads(threads):
    import torch

    torch.set_num_threads(threads)


def command(name, outputs, *extra):
    return " ".join([SCRIPT, name, "--outputs", Path(outputs).as_posix(), *map(str, extra)])


def downloaded(folder):
    return len(list(folder.glob("*/.complete"))) == 3


def prepare_one(folder, destination, partition):
    from petct.cohort import prepare_study

    try:
        prepare_study(Path(folder), Path(destination), partition)
        return folder, None
    except Exception as error:  # recorded, not fatal for the cohort
        return folder, f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=2)}"


def command_prepare(args):
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from petct.cohort import cohort_splits, load_privacy, study_assignments
    from petct.data.splits import save_splits

    split_path = args.outputs / "splits.json"
    if not split_path.exists():
        require(
            args.root / "cohort.json",
            "Download the cohort first (scripts/download_tcia_cohort.py writes cohort.json "
            "into the dataset root), then pass that folder as --root.",
        )
    privacy = load_privacy(args.outputs)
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


def require_cases(outputs, partition):
    folders = partition_folders(outputs, partition)
    if not folders:
        fail(
            f"no prepared {partition} cases under {Path(outputs) / 'cases'}. "
            f"Run: {command('prepare', outputs, '--root', 'DATASET')}"
        )
    return folders


def command_train(args):
    train_folders = require_cases(args.outputs, "train")
    validation_folders = partition_folders(args.outputs, "validation")

    from petct.models.unet import UNetConfig
    from petct.training.streaming import StreamingConfig, train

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
    print(f"{len(train_folders)} train, {len(validation_folders)} validation studies", flush=True)
    train(config, train_folders, validation_folders, args.outputs / "runs" / args.run)


def run_folder(args):
    """The run's folder, after checking that training left a best checkpoint."""
    run_dir = args.outputs / "runs" / args.run
    require(
        run_dir / "best.pt",
        f"Train the run first: {command('train', args.outputs, '--run', args.run)}",
    )
    return run_dir


def require_tuning(args, run_dir, name):
    hints = {
        "validation_tuning.json": f"Pick thresholds on validation first: "
        f"{command('evaluate', args.outputs, '--run', args.run)}",
        "postprocess_tuning.json": f"Pick the component filter on validation first: "
        f"{command('postprocess', args.outputs, '--run', args.run)}",
    }
    require(run_dir / name, hints[name])
    return json.loads((run_dir / name).read_text(encoding="utf-8"))


def refuse_rescoring(result_path, force):
    """The test set is scored once; --force keeps the earlier result as an archive."""
    if result_path.exists() and not force:
        raise SystemExit(f"{result_path} exists: the test set has already been scored")


def archive(path, now=None):
    """Move path to <stem>.<UTC timestamp>.json and return the new path."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    target = path.with_name(f"{path.stem}.{stamp}{path.suffix}")
    if target.exists():
        raise SystemExit(f"{target} exists: wait a second and rerun")
    path.rename(target)
    print(f"archived the earlier test result as {target.name}", flush=True)
    return target


def write_test_result(path, result):
    if path.exists():
        archive(path)
    path.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")


def load_model(run_dir):
    from petct.models.checkpoint import load_checkpoint
    from petct.models.unet import LesionUNet
    from petct.training.streaming import StreamingConfig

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
    import SimpleITK as sitk

    from petct.evaluation.cohort_eval import (
        case_scores,
        native_probability,
        native_reference,
        summarize,
    )
    from petct.utils.progress import Progress

    model_rows = {t: [] for t in MODEL_THRESHOLDS}
    baseline_rows = {t: [] for t in SUV_THRESHOLDS}
    folders = partition_folders(args.outputs, "validation")
    progress = Progress(len(folders), "validation")
    for folder in folders:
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
        progress.step(folder.name)
    model_summary = {t: summarize(rows) for t, rows in model_rows.items()}
    baseline_summary = {t: summarize(rows) for t, rows in baseline_rows.items()}
    return {
        "model_threshold": max(model_summary, key=lambda t: model_summary[t]["mean_dice"]),
        "suv_threshold": max(baseline_summary, key=lambda t: baseline_summary[t]["mean_dice"]),
        "model": {str(t): s for t, s in model_summary.items()},
        "baseline": {str(t): s for t, s in baseline_summary.items()},
    }


def score_test(args, model, config, state, tuning):
    """Score the held-out test patients once with the validation-chosen thresholds."""
    import SimpleITK as sitk

    from petct.evaluation.cohort_eval import (
        LESION_FEATURES,
        agreement,
        case_scores,
        matched_lesion_pairs,
        native_probability,
        native_reference,
        patient_features,
        summarize,
    )
    from petct.utils.progress import Progress

    t_model, t_suv = float(tuning["model_threshold"]), float(tuning["suv_threshold"])
    rows, pairs = [], []
    folders = partition_folders(args.outputs, "test")
    progress = Progress(len(folders), "test")
    for folder in folders:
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
        progress.step(folder.name, f"dice={row['model']['dice']}")
    patient_keys = rows[0]["features_reference"].keys()
    return {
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


def command_evaluate(args):
    run_dir = run_folder(args)
    require_cases(args.outputs, "validation")
    result_path = run_dir / "test_results.json"
    if args.test:
        refuse_rescoring(result_path, args.force)
        require_cases(args.outputs, "test")
    set_threads(args.threads)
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
    result = score_test(args, model, config, state, tuning)
    write_test_result(result_path, result)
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
    import SimpleITK as sitk

    from petct.evaluation.cohort_eval import (
        case_scores,
        filter_components,
        native_probability,
        native_reference,
    )
    from petct.utils.progress import Progress

    rows = {key: [] for key in settings}
    folders = partition_folders(args.outputs, partition)
    progress = Progress(len(folders), partition)
    for folder in folders:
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
        progress.step(folder.name)
    return rows


def command_postprocess(args):
    run_dir = run_folder(args)
    tuning = require_tuning(args, run_dir, "validation_tuning.json")
    result_path = run_dir / "test_postprocess.json"
    if args.test:
        refuse_rescoring(result_path, args.force)
        require_cases(args.outputs, "test")
    from petct.evaluation.cohort_eval import summarize

    set_threads(args.threads)
    model, config, _ = load_model(run_dir)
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
    write_test_result(result_path, result)
    print(json.dumps({k: result[k] for k in ("unfiltered", "filtered")}, indent=1), flush=True)


def command_locate_fp(args):
    """Validation patients only: the test set is never opened here."""
    run_dir = run_folder(args)
    t_model = float(require_tuning(args, run_dir, "validation_tuning.json")["model_threshold"])
    floors = tuple(require_tuning(args, run_dir, "postprocess_tuning.json")["chosen"])

    import SimpleITK as sitk

    from petct.evaluation.cohort_eval import filter_components, native_probability, native_reference
    from petct.evaluation.fp_regions import (
        false_positive_components,
        native_ct,
        summarize_false_positives,
    )
    from petct.training.streaming import Case
    from petct.utils.progress import Progress

    set_threads(args.threads)
    model, config, _ = load_model(run_dir)
    records = {"unfiltered": [], "filtered": []}
    lesion_free = {"unfiltered": [], "filtered": []}
    folders = partition_folders(args.outputs, "validation")
    progress = Progress(len(folders), "validation")
    for folder in folders:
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
        progress.step(folder.name)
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
    run_dir = run_folder(args)
    tuning = require_tuning(args, run_dir, "validation_tuning.json")
    floors = tuple(require_tuning(args, run_dir, "postprocess_tuning.json")["chosen"])

    import SimpleITK as sitk

    from petct.evaluation.cohort_eval import (
        case_scores,
        dice_on_volume,
        filter_components,
        native_probability,
        native_reference,
        summarize,
    )
    from petct.utils.progress import Progress

    set_threads(args.threads)
    model, config, _ = load_model(run_dir)
    t_model, t_suv = float(tuning["model_threshold"]), float(tuning["suv_threshold"])
    methods = ("model", "model_filtered", "baseline")
    rows = {(m, scope): [] for m in methods for scope in ("planes", "volume")}
    planes = []
    folders = partition_folders(args.outputs, "validation")
    progress = Progress(len(folders), "validation")
    for folder in folders:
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
        progress.step(folder.name)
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


# --- status: reads only small JSON files and never imports torch ---------------------------


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def mark(done):
    return "[x]" if done else "[ ]"


def train_command(outputs, run, config):
    """The train command that resumes a run with its saved settings."""
    model = config["model"]
    return command(
        "train",
        outputs,
        "--run",
        run,
        "--modality",
        model["modality"],
        "--channels",
        " ".join(map(str, model["channels"])),
        "--patch",
        model["patch_size"][0],
        "--batch",
        model["batch_size"],
        "--epochs",
        model["epochs"],
        "--steps",
        config["steps_per_epoch"],
        "--lr",
        model["learning_rate"],
        "--validate-every",
        config["validate_every"],
        "--seed",
        model["seed"],
    )


def run_status(outputs, run_dir):
    """Checklist lines and the next command for one training run."""
    run = run_dir.name
    lines = [f"run {run}"]
    config = read_json(run_dir / "config.json")
    history = read_json(run_dir / "history.json") or []
    done = history[-1]["epoch"] if history else 0
    planned = config["model"]["epochs"] if config else None
    dice = [r["mean_case_dice"] for r in history if r.get("mean_case_dice") is not None]
    best = f", best validation Dice {max(dice):.3f}" if dice else ""
    trained = bool(config) and done >= planned and (run_dir / "best.pt").exists()
    lines.append(f"  {mark(trained)} training: {done}/{planned or '?'} epochs{best}")
    tuning = read_json(run_dir / "validation_tuning.json")
    if tuning:
        lines.append(
            f"  [x] thresholds (validation): model {tuning['model_threshold']}, "
            f"SUV {tuning['suv_threshold']}"
        )
    else:
        lines.append("  [ ] thresholds (validation): not picked yet")
    tested = (run_dir / "test_results.json").exists()
    archived = len(list(run_dir.glob("test_results.*.json")))
    note = f" ({archived} earlier scoring archived)" if archived else ""
    lines.append(
        f"  {mark(tested)} test set: "
        + ("scored once - do not rescore" + note if tested else "not scored")
    )
    post = read_json(run_dir / "postprocess_tuning.json")
    chosen = tuple(post["chosen"]) if post else None
    if chosen == (0.0, 0.0):
        lines.append("  [x] filter (validation): no filtering chosen")
    elif chosen:
        lines.append(
            f"  [x] filter (validation): min volume {chosen[0]} mL, min SUVmax {chosen[1]}"
        )
    else:
        lines.append("  [ ] filter (validation): not chosen yet")
    filtered_test = (run_dir / "test_postprocess.json").exists()
    if chosen != (0.0, 0.0):
        lines.append(
            f"  {mark(filtered_test)} filtered test set: "
            + ("scored once - do not rescore" if filtered_test else "not scored")
        )
    present = [name for name in VALIDATION_ANALYSES if (run_dir / name).exists()]
    lines.append(
        f"  {mark(len(present) == len(VALIDATION_ANALYSES))} validation-only analyses: "
        + (", ".join(present) if present else "none")
    )

    def step(name, *extra):
        return command(name, outputs, "--run", run, *extra)

    if not trained:
        upcoming = (
            train_command(outputs, run, config) + "  # resumes from last.pt"
            if config
            else step("train")
        )
    elif not tuning:
        upcoming = step("evaluate")
    elif not tested:
        upcoming = step("evaluate", "--test") + "  # scores the test set once"
    elif not post:
        upcoming = step("postprocess")
    elif chosen != (0.0, 0.0) and not filtered_test:
        upcoming = step("postprocess", "--test") + "  # scores the test set once"
    elif not (run_dir / VALIDATION_ANALYSES[0]).exists():
        upcoming = step("locate-fp")
    elif not (run_dir / VALIDATION_ANALYSES[1]).exists():
        upcoming = step("dice-scope")
    else:
        upcoming = None
    return lines, upcoming


def command_status(args):
    outputs = args.outputs
    lines = [f"outputs: {outputs.as_posix()}"]
    root = args.root.as_posix() if args.root else "DATASET"
    if args.root:
        rows = read_json(args.root / "cohort.json")
        if rows is None:
            lines.append(f"[ ] cohort.json: not found under {root}")
        else:
            patients = len({r["PatientID"] for r in rows})
            lines.append(f"[x] cohort.json: {patients} patients, {len(rows)} series")
    else:
        lines.append("[-] cohort.json: not checked (pass --root DATASET)")
    splits = read_json(outputs / "splits.json")
    if splits:
        counts = ", ".join(f"{k} {v['patients']}" for k, v in splits["counts"].items())
        lines.append(f"[x] splits: {counts} patients")
    else:
        lines.append("[ ] splits: not made yet")
    prepared = {}
    for meta in (outputs / "cases").glob("*/meta.json"):
        partition = (read_json(meta) or {}).get("partition", "unknown")
        prepared[partition] = prepared.get(partition, 0) + 1
    failures = read_json(outputs / "prepare_failures.json") or {}
    counts = ", ".join(f"{p} {prepared.get(p, 0)}" for p in ("train", "validation", "test"))
    lines.append(
        f"{mark(prepared.get('train') and prepared.get('validation'))} prepared cases: "
        f"{counts}; {len(failures)} failed"
    )
    upcoming = None
    if not prepared.get("train") or not prepared.get("validation"):
        upcoming = command("prepare", outputs, "--root", root)
    runs = sorted(p for p in (outputs / "runs").glob("*") if p.is_dir())
    for run_dir in runs:
        run_lines, run_next = run_status(outputs, run_dir)
        lines += run_lines
        upcoming = upcoming or run_next
    if not runs:
        lines.append("[ ] runs: none trained yet")
        upcoming = upcoming or command("train", outputs, "--run", "unet_petct")
    lines.append(f"next: {upcoming}" if upcoming else "next: nothing left to run")
    print("\n".join(lines), flush=True)


# --- command line ----------------------------------------------------------------------------


class CommandHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Wrap descriptions and show defaults, but not for flags and required options."""

    def _get_help_string(self, action):
        if action.default in (None, False) or action.required:
            return action.help
        return super()._get_help_string(action)


class HelpFormatter(argparse.RawDescriptionHelpFormatter, CommandHelpFormatter):
    """Top-level help: keep the module docstring layout as written."""


def add_outputs(parser):
    parser.add_argument(
        "--outputs",
        type=Path,
        default=DEFAULT_OUTPUTS.as_posix(),
        help="folder for all cohort outputs",
    )


def add_run(parser):
    parser.add_argument("--run", required=True, help="run name; files go in OUTPUTS/runs/RUN")


def add_threads(parser, default=4):
    parser.add_argument("--threads", type=int, default=default, help="CPU threads for PyTorch")


def add_test(parser):
    parser.add_argument(
        "--test", action="store_true", help="also score the held-out test set (once)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="rescore an already-scored test set; the earlier result is kept as "
        "<name>.<UTC timestamp>.json",
    )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def subcommand(name, summary, description=None):
        return sub.add_parser(
            name,
            help=summary,
            description=description or summary,
            formatter_class=CommandHelpFormatter,
        )

    status = subcommand(
        "status",
        "show what is done and the next command (reads small JSON files only)",
        "Print a checklist of the cohort, splits, prepared cases and each run, then the "
        "next command to run. Reads only small JSON files; never loads models or images.",
    )
    add_outputs(status)
    status.add_argument("--root", type=Path, help="dataset root, to count cohort.json")

    prepare = subcommand(
        "prepare",
        "split patients and convert downloaded studies to arrays",
        "Split patients 70/15/15 from ROOT/cohort.json (once; saved as splits.json), then "
        "convert each downloaded study to SUV/CT/mask arrays on a 4 mm grid. Rerunnable: "
        "finished and failed cases are skipped.",
    )
    prepare.add_argument(
        "--root", type=Path, required=True, help="dataset root holding cohort.json and studies"
    )
    add_outputs(prepare)
    prepare.add_argument("--workers", type=int, default=3, help="parallel conversion processes")
    prepare.add_argument("--seed", type=int, default=42, help="seed for the patient split")
    prepare.add_argument(
        "--wait", action="store_true", help="keep going while the download is running"
    )
    prepare.add_argument("--download-log", type=Path, help="stop waiting once this log has EXIT=")

    training = subcommand(
        "train",
        "train the streaming U-Net; checkpoint chosen on validation Dice",
        "Train on the prepared train cases, validating every few epochs on the "
        "validation cases. Rerun the same command to resume from last.pt; only "
        "--workers and --threads may change on resume.",
    )
    add_outputs(training)
    add_run(training)
    training.add_argument(
        "--modality", choices=["pet", "ct", "pet_ct"], default="pet_ct", help="input channels"
    )
    training.add_argument(
        "--channels",
        type=int,
        nargs="+",
        default=[16, 32, 64, 128, 256],
        help="U-Net feature channels per level",
    )
    training.add_argument("--patch", type=int, default=64, help="cubic patch edge in voxels")
    training.add_argument("--batch", type=int, default=4, help="patches per step")
    training.add_argument("--epochs", type=int, default=40, help="training epochs")
    training.add_argument("--steps", type=int, default=250, help="steps per epoch")
    training.add_argument("--lr", type=float, default=1e-3, help="initial learning rate")
    training.add_argument(
        "--validate-every", type=int, default=5, help="epochs between validation passes"
    )
    training.add_argument(
        "--workers", type=int, default=3, help="DataLoader worker processes cutting patches"
    )
    add_threads(training, default=8)
    training.add_argument("--seed", type=int, default=42, help="model and sampling seed")

    evaluate = subcommand(
        "evaluate",
        "pick thresholds on validation; --test scores the test set once",
        "Pick the model probability threshold and the SUV baseline threshold on the "
        "validation patients (saved as validation_tuning.json). With --test, score the "
        "held-out test patients once (test_results.json).",
    )
    add_outputs(evaluate)
    add_run(evaluate)
    add_test(evaluate)
    add_threads(evaluate)

    post = subcommand(
        "postprocess",
        "pick a component filter on validation; --test scores it on test once",
        "Pick a minimum component volume and SUVmax floor on validation by the rule fixed "
        "in advance (postprocess_tuning.json). With --test, score the test patients once "
        "with and without that filter (test_postprocess.json).",
    )
    add_outputs(post)
    add_run(post)
    add_test(post)
    add_threads(post)

    locate = subcommand(
        "locate-fp",
        "describe where false-positive components sit (validation only)",
        "Describe false-positive components on the validation patients, with and without "
        "the chosen filter (fp_regions_validation.json). Never opens the test set.",
    )
    add_outputs(locate)
    add_run(locate)
    add_threads(locate)

    scope = subcommand(
        "dice-scope",
        "compare annotated-plane Dice with whole-volume Dice (validation only)",
        "Score validation predictions on annotated planes and on the whole native volume "
        "(dice_scope_validation.json). Never opens the test set.",
    )
    add_outputs(scope)
    add_run(scope)
    add_threads(scope)
    return parser


COMMANDS = {
    "status": command_status,
    "prepare": command_prepare,
    "train": command_train,
    "evaluate": command_evaluate,
    "postprocess": command_postprocess,
    "locate-fp": command_locate_fp,
    "dice-scope": command_dice_scope,
}


def main(argv=None):
    args = build_parser().parse_args(argv)
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
