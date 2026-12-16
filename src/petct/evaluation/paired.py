"""Paired, patient-level comparisons between two methods scored on the same patients.

Torch-free on purpose: it works on the per-patient rows that ``cohort_eval``
already wrote, so the paired statistics in ``summary.json`` can be recomputed
without a checkpoint or the dataset.
"""

from __future__ import annotations

import numpy as np

SEED = 0
RESAMPLES = 2000
BOOTSTRAP = f"patient-level, {RESAMPLES} resamples, seed {SEED}"


def case_dice(row):
    """Dice for one patient row, counting an empty prediction as 0."""
    return row["dice"] if row["dice"] is not None else 0.0


def paired_bootstrap(differences, seed=SEED, resamples=RESAMPLES, rng=None):
    """Mean of per-patient differences with a percentile bootstrap 95% CI.

    Patients are resampled with replacement, so each resample keeps both
    methods' scores for a patient together. Same generator and draw order as
    ``cohort_eval.summarize``, so a given seed reproduces the stored numbers.
    Pass ``rng`` to continue an existing generator instead of seeding a new one.
    """
    diff = np.asarray(differences, dtype=float)
    if diff.size == 0:
        raise ValueError("no patients to compare")
    rng = np.random.default_rng(seed) if rng is None else rng
    boot = [diff[rng.integers(diff.size, size=diff.size)].mean() for _ in range(resamples)]
    return {
        "mean": float(diff.mean()),
        "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "better": int((diff > 0).sum()),
        "worse": int((diff < 0).sum()),
        "ties": int((diff == 0).sum()),
    }


def pair_by_case(a_rows, b_rows):
    """Match two lists of per-patient rows on ``case``; both must cover the same patients."""
    b_by_case = {row["case"]: row for row in b_rows}
    a_cases = [row["case"] for row in a_rows]
    if len(set(a_cases)) != len(a_cases) or len(b_by_case) != len(b_rows):
        raise ValueError("duplicate case in results")
    if set(a_cases) != set(b_by_case):
        raise ValueError("the two results do not cover the same patients")
    return [(row, b_by_case[row["case"]]) for row in a_rows]


def paired_dice(pairs, rng=None):
    """Paired Dice difference (first minus second) over patients with lesions."""
    diffs = [case_dice(a) - case_dice(b) for a, b in pairs if a["reference_components"]]
    return paired_bootstrap(diffs, rng=rng)


def paired_false_positives(pairs, rng=None):
    """Paired difference in false-positive components (first minus second), all patients."""
    diffs = [a["false_positive_components"] - b["false_positive_components"] for a, b in pairs]
    return paired_bootstrap(diffs, rng=rng)


def lesion_free_false_positives(rows):
    """Mean false-positive components over patients with no reference lesion."""
    fps = [row["false_positive_components"] for row in rows if not row["reference_components"]]
    return float(np.mean(fps)) if fps else None
