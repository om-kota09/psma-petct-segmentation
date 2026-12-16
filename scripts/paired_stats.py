"""Recompute the paired and derived test statistics in summary.json from stored results.

The aggregate summary holds a few numbers that compare two methods on the same
patients, e.g. "PET+CT minus PET only: +0.03 Dice (95% CI -0.01 to 0.08)". This
script derives them from the per-patient rows that ``run_cohort.py evaluate``
and ``postprocess`` already wrote. Nothing is rescored: no checkpoint, image or
mask is opened.

    python scripts/paired_stats.py            # compare with summary.json (default)
    python scripts/paired_stats.py --write    # update those fields in place

Inputs (per-patient, kept out of git under outputs/):
    <runs>/unet_petct/test_results.json
    <runs>/unet_pet/test_results.json
    <runs>/unet_petct/test_postprocess.json

Exits 1 when --check finds a difference, so it can guard the summary in a script.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from petct.evaluation.paired import (  # noqa: E402
    BOOTSTRAP,
    SEED,
    case_dice,
    lesion_free_false_positives,
    pair_by_case,
    paired_dice,
    paired_false_positives,
)

DEFAULT_SUMMARY = ROOT / "results" / "cohort_2026_12" / "summary.json"
DEFAULT_RUNS = ROOT / "outputs" / "cohort" / "runs"
# Stored values were written at full float precision, except one that was
# rounded to 4 decimals; anything closer than this is the same number.
TOLERANCE = 5e-5


def read(path):
    if not path.exists():
        raise SystemExit(
            f"missing {path.as_posix()}\n"
            "  the per-patient test results are written by run_cohort.py "
            "evaluate --test and postprocess --test"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def derive(runs):
    """Every paired or derived test statistic, keyed by its path in summary.json."""
    petct = read(runs / "unet_petct" / "test_results.json")["cases"]
    pet = read(runs / "unet_pet" / "test_results.json")["cases"]
    post = read(runs / "unet_petct" / "test_postprocess.json")

    model = [row["model"] | {"case": row["case"]} for row in petct]
    baseline = [row["baseline"] | {"case": row["case"]} for row in petct]
    pet_model = [row["model"] | {"case": row["case"]} for row in pet]

    vs_baseline = paired_dice(pair_by_case(model, baseline))
    vs_pet = paired_dice(pair_by_case(model, pet_model))
    filter_pairs = pair_by_case(post["cases_filtered"], post["cases_unfiltered"])
    # The original analysis drew both filter comparisons from one seed-0
    # generator, Dice first, so the FP interval continues that stream.
    rng = np.random.default_rng(SEED)
    filter_dice = paired_dice(filter_pairs, rng=rng)
    filter_fp = paired_false_positives(filter_pairs, rng=rng)

    with_lesions = [case_dice(row) for row in model if row["reference_components"]]
    volumes = {
        side: float(np.median([row[f"features_{side}"]["total_tumor_volume_ml"] for row in petct]))
        for side in ("model", "reference")
    }

    return {
        ("test_extra", "paired_dice_difference_mean"): vs_baseline["mean"],
        ("test_extra", "paired_dice_difference_ci95"): vs_baseline["ci95"],
        ("test_extra", "patients_model_better"): vs_baseline["better"],
        ("test_extra", "patients_with_lesions"): len(with_lesions),
        ("test_extra", "dice_quartiles"): [
            float(q) for q in np.percentile(with_lesions, [25, 50, 75])
        ],
        ("test_extra", "patients_dice_below_0_2"): int(sum(d < 0.2 for d in with_lesions)),
        ("test_extra", "lesion_free_patients"): sum(not r["reference_components"] for r in model),
        ("test_extra", "lesion_free_mean_fp_components_model"): lesion_free_false_positives(model),
        ("test_extra", "median_predicted_ttv_ml"): volumes["model"],
        ("test_extra", "median_reference_ttv_ml"): volumes["reference"],
        ("pet_only", "paired_vs_petct"): {
            "patients_with_lesions": len(with_lesions),
            "mean_dice_difference_petct_minus_pet": vs_pet["mean"],
            "difference_ci95": vs_pet["ci95"],
            "bootstrap": BOOTSTRAP,
            "petct_better": vs_pet["better"],
            "pet_better": vs_pet["worse"],
            "ties": vs_pet["ties"],
        },
        ("pet_only", "lesion_free_mean_fp_components_model"): lesion_free_false_positives(
            pet_model
        ),
        ("petct_postprocessing", "test", "paired_dice_difference"): filter_dice["mean"],
        ("petct_postprocessing", "test", "paired_dice_ci95"): filter_dice["ci95"],
        ("petct_postprocessing", "test", "dice_up"): filter_dice["better"],
        ("petct_postprocessing", "test", "dice_down"): filter_dice["worse"],
        ("petct_postprocessing", "test", "paired_fp_difference_per_patient"): filter_fp["mean"],
        ("petct_postprocessing", "test", "paired_fp_ci95"): filter_fp["ci95"],
        ("petct_postprocessing", "test", "fp_down"): filter_fp["worse"],
        ("petct_postprocessing", "test", "fp_unchanged"): filter_fp["ties"],
        ("petct_postprocessing", "test", "fp_up"): filter_fp["better"],
        ("petct_postprocessing", "test", "lesion_free_fp_per_patient"): {
            "unfiltered": lesion_free_false_positives(post["cases_unfiltered"]),
            "filtered": lesion_free_false_positives(post["cases_filtered"]),
        },
        ("petct_postprocessing", "test", "bootstrap"): BOOTSTRAP,
    }


MISSING = object()


def same(a, b):
    """Equal up to TOLERANCE for floats; a missing field never matches."""
    if a is MISSING or b is MISSING:
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        # A count must stay an integer; only real-valued fields get a tolerance.
        if isinstance(a, int) != isinstance(b, int):
            return False
        return math.isclose(a, b, rel_tol=0, abs_tol=TOLERANCE)
    return a == b


def lookup(summary, path):
    node = summary
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return MISSING
        node = node[key]
    return node


def assign(summary, path, value):
    node = summary
    for key in path[:-1]:
        node = node.setdefault(key, {})
    node[path[-1]] = value


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        epilog="Default is --check. Relative paths are taken from the repository root.",
    )
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="summary.json")
    parser.add_argument(
        "--runs", type=Path, default=DEFAULT_RUNS, help="folder holding unet_petct/ and unet_pet/"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="report differences, change nothing")
    mode.add_argument("--write", action="store_true", help="update the fields in summary.json")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.summary = args.summary if args.summary.is_absolute() else ROOT / args.summary
    args.runs = args.runs if args.runs.is_absolute() else ROOT / args.runs
    if args.summary.exists():
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
    elif args.write:
        summary = {}
    else:
        raise SystemExit(f"missing {args.summary.as_posix()}; pass --write to create it")
    derived = derive(args.runs)

    differences = [
        (path, lookup(summary, path), value)
        for path, value in derived.items()
        if not same(lookup(summary, path), value)
    ]
    if args.write:
        for path, value in derived.items():
            assign(summary, path, value)
        args.summary.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {len(derived)} fields to {args.summary.as_posix()}")
        return 0
    for path, stored, value in differences:
        shown = "missing" if stored is MISSING else json.dumps(stored)
        print(f"{'.'.join(path)}: stored {shown}, derived {json.dumps(value)}")
    print(
        f"{len(derived) - len(differences)} of {len(derived)} fields match "
        f"(tolerance {TOLERANCE:g})"
    )
    return 1 if differences else 0


if __name__ == "__main__":
    raise SystemExit(main())
