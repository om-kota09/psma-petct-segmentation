import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from petct.evaluation.paired import (
    BOOTSTRAP,
    lesion_free_false_positives,
    pair_by_case,
    paired_bootstrap,
    paired_dice,
    paired_false_positives,
)

ROOT = Path(__file__).resolve().parents[1]


def load_script():
    spec = importlib.util.spec_from_file_location(
        "paired_stats", ROOT / "scripts" / "paired_stats.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(case, dice, fp, lesions=1):
    return {
        "case": case,
        "dice": dice,
        "precision": None,
        "recall": None,
        "reference_components": lesions,
        "matched_components": lesions,
        "false_positive_components": fp,
    }


def test_bootstrap_matches_a_hand_rolled_patient_resample():
    diff = np.array([0.1, -0.05, 0.2, 0.0, 0.3])
    rng = np.random.default_rng(0)
    boot = [diff[rng.integers(5, size=5)].mean() for _ in range(2000)]
    result = paired_bootstrap(diff)
    assert result["mean"] == pytest.approx(0.11)
    assert result["ci95"] == [np.percentile(boot, 2.5), np.percentile(boot, 97.5)]
    assert (result["better"], result["worse"], result["ties"]) == (3, 1, 1)


def test_a_shared_generator_continues_the_stream():
    diff = np.linspace(-1.0, 2.0, 23) ** 3
    rng = np.random.default_rng(0)
    paired_bootstrap(diff, rng=rng)
    second = paired_bootstrap(diff, rng=rng)
    assert second["ci95"] != paired_bootstrap(diff)["ci95"]


def test_bootstrap_refuses_an_empty_comparison():
    with pytest.raises(ValueError, match="no patients"):
        paired_bootstrap([])


def test_pairing_is_by_case_not_by_order():
    a = [row("p1", 0.9, 1), row("p2", 0.5, 3)]
    b = [row("p2", 0.4, 5), row("p1", 0.6, 2)]
    pairs = pair_by_case(a, b)
    assert [(x["case"], y["case"]) for x, y in pairs] == [("p1", "p1"), ("p2", "p2")]
    assert paired_dice(pairs)["mean"] == pytest.approx(0.2)
    assert paired_false_positives(pairs)["mean"] == pytest.approx(-1.5)


def test_pairing_refuses_mismatched_or_duplicated_patients():
    with pytest.raises(ValueError, match="same patients"):
        pair_by_case([row("p1", 0.5, 0)], [row("p2", 0.5, 0)])
    with pytest.raises(ValueError, match="duplicate"):
        pair_by_case([row("p1", 0.5, 0), row("p1", 0.5, 0)], [row("p1", 0.5, 0)])


def test_dice_skips_lesion_free_patients_and_counts_empty_predictions_as_zero():
    pairs = [
        (row("p1", None, 0), row("p1", 0.4, 0)),
        (row("p2", None, 7, lesions=0), row("p2", None, 9, lesions=0)),
    ]
    result = paired_dice(pairs)
    assert result["mean"] == pytest.approx(-0.4)
    assert result["worse"] == 1 and result["better"] == 0
    assert lesion_free_false_positives([a for a, _ in pairs]) == 7.0
    assert lesion_free_false_positives([row("p1", 0.5, 3)]) is None


def write_runs(runs):
    """A three-patient synthetic run tree in the layout run_cohort.py writes."""

    def case(name, model, baseline, lesions=1):
        features = {"total_tumor_volume_ml": 10.0 * lesions}
        return {
            "case": name,
            "model": row(name, *model, lesions=lesions),
            "baseline": row(name, *baseline, lesions=lesions),
            "features_reference": features,
            "features_model": {"total_tumor_volume_ml": 20.0},
        }

    petct = [
        case("a", (0.8, 2), (0.3, 9)),
        case("b", (0.6, 4), (0.5, 8)),
        case("c", (None, 6), (None, 12), lesions=0),
    ]
    pet = [
        case("a", (0.7, 3), (0.3, 9)),
        case("b", (0.6, 5), (0.5, 8)),
        case("c", (None, 7), (None, 12), lesions=0),
    ]
    post = {
        "cases_unfiltered": [r["model"] for r in petct],
        "cases_filtered": [
            row("a", 0.82, 1),
            row("b", 0.6, 2),
            row("c", None, 3, lesions=0),
        ],
    }
    for name, data in (("unet_petct", {"cases": petct}), ("unet_pet", {"cases": pet})):
        (runs / name).mkdir(parents=True)
        (runs / name / "test_results.json").write_text(json.dumps(data), encoding="utf-8")
    (runs / "unet_petct" / "test_postprocess.json").write_text(json.dumps(post), encoding="utf-8")


def test_write_then_check_round_trips(tmp_path, capsys):
    script = load_script()
    runs = tmp_path / "runs"
    write_runs(runs)
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"dataset": "synthetic", "test_extra": {}}), encoding="utf-8")

    args = ["--summary", str(summary), "--runs", str(runs)]
    assert script.main(args + ["--write"]) == 0
    written = json.loads(summary.read_text(encoding="utf-8"))
    assert written["dataset"] == "synthetic"
    assert written["test_extra"]["patients_with_lesions"] == 2
    assert written["test_extra"]["lesion_free_patients"] == 1
    assert written["test_extra"]["paired_dice_difference_mean"] == pytest.approx(0.3)
    assert written["pet_only"]["paired_vs_petct"]["bootstrap"] == BOOTSTRAP
    assert written["pet_only"]["paired_vs_petct"]["petct_better"] == 1
    assert written["pet_only"]["paired_vs_petct"]["ties"] == 1
    filtered = written["petct_postprocessing"]["test"]
    assert filtered["lesion_free_fp_per_patient"] == {"unfiltered": 6.0, "filtered": 3.0}
    assert (filtered["fp_down"], filtered["fp_unchanged"], filtered["fp_up"]) == (3, 0, 0)

    # Pin the intervals to a hand-rolled resample, so a change of seed, order or
    # method in derive() fails here rather than only on the real run.
    def resample(diff, rng):
        diff = np.asarray(diff, dtype=float)
        boot = [diff[rng.integers(diff.size, size=diff.size)].mean() for _ in range(2000)]
        return [np.percentile(boot, 2.5), np.percentile(boot, 97.5)]

    assert written["test_extra"]["paired_dice_difference_ci95"] == pytest.approx(
        resample([0.5, 0.1], np.random.default_rng(0))
    )
    shared = np.random.default_rng(0)  # filter Dice first, then FP from the same stream
    assert filtered["paired_dice_ci95"] == pytest.approx(resample([0.02, 0.0], shared))
    assert filtered["paired_fp_ci95"] == pytest.approx(resample([-1, -2, -3], shared))
    assert filtered["paired_fp_difference_per_patient"] == pytest.approx(-2.0)

    capsys.readouterr()
    assert script.main(args) == 0
    assert "23 of 23 fields match" in capsys.readouterr().out


def test_check_reports_a_changed_value(tmp_path, capsys):
    script = load_script()
    runs = tmp_path / "runs"
    write_runs(runs)
    summary = tmp_path / "summary.json"
    summary.write_text("{}", encoding="utf-8")
    args = ["--summary", str(summary), "--runs", str(runs)]
    script.main(args + ["--write"])

    data = json.loads(summary.read_text(encoding="utf-8"))
    data["test_extra"]["patients_model_better"] += 1
    summary.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()
    assert script.main(args + ["--check"]) == 1
    out = capsys.readouterr().out
    assert "test_extra.patients_model_better" in out
    assert "22 of 23 fields match" in out


def test_check_treats_missing_fields_and_retyped_counts_as_differences(tmp_path, capsys):
    script = load_script()
    runs = tmp_path / "runs"
    write_runs(runs)
    summary = tmp_path / "summary.json"
    args = ["--summary", str(summary), "--runs", str(runs)]
    script.main(args + ["--write"])

    data = json.loads(summary.read_text(encoding="utf-8"))
    del data["petct_postprocessing"]["test"]["fp_up"]
    data["test_extra"]["lesion_free_patients"] = 1.0
    summary.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()
    assert script.main(args) == 1
    out = capsys.readouterr().out
    assert "petct_postprocessing.test.fp_up: stored missing" in out
    assert "test_extra.lesion_free_patients: stored 1.0" in out


def test_check_without_a_summary_says_how_to_create_one(tmp_path):
    script = load_script()
    runs = tmp_path / "runs"
    write_runs(runs)
    with pytest.raises(SystemExit, match="--write"):
        script.main(["--summary", str(tmp_path / "absent.json"), "--runs", str(runs)])


def test_missing_results_explain_where_they_come_from(tmp_path):
    script = load_script()
    summary = tmp_path / "summary.json"
    summary.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="evaluate --test"):
        script.main(["--summary", str(summary), "--runs", str(tmp_path / "nowhere")])
