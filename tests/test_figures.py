import importlib.util
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

ROOT = Path(__file__).parents[1]
SUMMARY = ROOT / "results" / "cohort_2026_12" / "summary.json"

spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figures)


@pytest.fixture(scope="module")
def summary():
    return json.loads(SUMMARY.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    out = tmp_path_factory.mktemp("figures")
    return out, figures.make_all(SUMMARY, out)


def test_every_figure_is_valid_svg(rendered):
    out, results = rendered
    assert set(results) == set(figures.FIGURES)
    for name in results:
        root = ET.parse(out / name).getroot()
        assert root.tag.endswith("svg")
        assert "Date" not in (out / name).read_text(encoding="utf-8")


def test_rendering_is_byte_identical(rendered, tmp_path):
    out, _ = rendered
    figures.make_all(SUMMARY, tmp_path)
    for name in figures.FIGURES:
        assert (tmp_path / name).read_bytes() == (out / name).read_bytes()


def test_overview_plots_the_summary_values(rendered, summary):
    out, results = rendered
    data = results["results_overview.svg"]
    sources = [
        summary["test"]["baseline"],
        summary["pet_only"]["test"],
        summary["test"]["model"],
        summary["petct_postprocessing"]["test"]["filtered"],
    ]
    for method, block in zip(data["methods"], sources, strict=True):
        assert method["mean_dice"] == block["mean_dice"]
        assert method["dice_ci95"] == block["dice_ci95"]
        assert method["sensitivity_pct"] == 100 * block["lesion_sensitivity"]
        assert method["fp_per_patient"] == block["false_positive_components_per_patient"]
    paired = {p["name"]: p for p in data["paired"]}
    assert data["missing_paired"] == []
    extra = summary["test_extra"]
    assert paired["PET+CT \u2212 threshold"]["mean"] == extra["paired_dice_difference_mean"]
    vs_pet = summary["pet_only"]["paired_vs_petct"]
    assert paired["PET+CT \u2212 PET only"]["ci95"] == vs_pet["difference_ci95"]
    assert paired["PET+CT \u2212 PET only"]["crosses_zero"]
    post = summary["petct_postprocessing"]["test"]
    assert paired["Filter \u2212 no filter"]["mean"] == post["paired_dice_difference"]
    assert not paired["Filter \u2212 no filter"]["crosses_zero"]
    text = (out / "results_overview.svg").read_text(encoding="utf-8")
    for label in (
        "0.28 (0.21\u20130.35)",
        "0.49 (0.42\u20130.56)",
        "0.53 (0.45\u20130.59)",
        "0.53 (0.46\u20130.60)",
        "+0.24 (0.16\u20130.32)",
        "+0.03 (\u22120.01 to 0.08)",
        "+0.008 (0.001\u20130.018)",
        "Dice on lesion-bearing planes",
    ):
        assert label in text


def test_readme_strings_round_half_up():
    assert figures.fmt(0.125) == "0.13"
    assert figures.fmt_pct(0.7302904564315352) == "73.0%"
    assert figures.fmt(37.69090909090909, 1) == "37.7"
    assert figures.fmt_ci(-0.5, [-0.6, 0.1]) == "\u22120.50 (\u22120.60 to 0.10)"


def test_learning_curves_match_history(rendered, summary):
    data = rendered[1]["learning_curves.svg"]
    history = [
        (r["epoch"], r["mean_case_dice"])
        for r in summary["training_history"]
        if "mean_case_dice" in r
    ]
    assert data["U-Net, PET+CT"] == history
    pet = summary["pet_only"]["validation_mean_case_dice_by_epoch_p05"]
    assert data["U-Net, PET only"] == sorted((int(k), v) for k, v in pet.items())


def test_radiomics_rows_match_summary(rendered, summary):
    rows = rendered[1]["radiomics_agreement.svg"]["rows"]
    assert len(rows) == len(figures.LESION_FEATURES)
    for row in rows:
        assert row["petct_icc"] == summary["test"]["lesion_feature_agreement"][row["key"]]["icc"]
        assert row["pet_icc"] == summary["pet_only"]["lesion_feature_agreement"][row["key"]]["icc"]
    iccs = [row["petct_icc"] for row in rows]
    assert iccs == sorted(iccs, reverse=True)


def test_operating_points_are_validation_only(rendered, summary):
    out, results = rendered
    data = results["operating_points.svg"]
    for point in data["model"]:
        block = summary["validation"]["model"][f"{point['threshold']:g}"]
        assert point["fp_per_patient"] == block["false_positive_components_per_patient"]
    assert len(data["baseline"]) == len(summary["validation"]["baseline"])
    assert "validation" in (out / "operating_points.svg").read_text(encoding="utf-8")
