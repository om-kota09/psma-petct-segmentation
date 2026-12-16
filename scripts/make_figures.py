"""Draw the results figures from the committed aggregate summary only.

Every plotted number is read from ``results/cohort_2026_12/summary.json``; no
dataset, checkpoint or per-patient file is opened. SVG output is deterministic
(fixed hash salt, no date), so rerunning gives identical bytes.

    python scripts/make_figures.py --summary results/cohort_2026_12/summary.json \
        --out docs/figures
"""

from __future__ import annotations

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = ROOT / "results" / "cohort_2026_12" / "summary.json"
DEFAULT_OUT = ROOT / "docs" / "figures"

# Reference categorical palette (light), first three slots validate all-pairs.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
NEUTRAL = "#8c8c8c"  # the fixed-threshold baseline is a reference, not a series
INK, INK_2 = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
FADED = "#c2c2c2"
DASH = "–"
MINUS = "−"

METHOD_COLORS = {
    "SUV ≥ 4 threshold": NEUTRAL,
    "U-Net, PET only": ORANGE,
    "U-Net, PET+CT": BLUE,
    "PET+CT + SUVmax ≥ 3 filter": AQUA,
}

# Tick labels wrapped to fit the panel; the words match the README rows.
TICK_NAMES = {"PET+CT + SUVmax \u2265 3 filter": "PET+CT + SUVmax\n\u2265 3 filter"}

LESION_FEATURES = {
    "suv_max": "SUVmax",
    "suv_peak": "SUVpeak (1 mL)",
    "suv_mean": "SUVmean",
    "glcm_contrast": "GLCM contrast",
    "glcm_homogeneity": "GLCM homogeneity",
    "glcm_joint_entropy": "GLCM joint entropy",
    "first_order_entropy": "First-order entropy",
    "max_diameter_mm": "Max diameter",
    "volume_ml": "Volume",
    "total_lesion_uptake": "Total lesion uptake",
    "sphericity": "Sphericity",
}


def fmt(value: float, places: int = 2) -> str:
    """Round half up to ``places`` decimals, the way the README tables are written."""
    quantum = Decimal(1).scaleb(-places)
    text = str(Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP))
    return text.replace("-", MINUS)


def fmt_ci(mean: float, ci: list[float], places: int = 2, signed: bool = False) -> str:
    """Format ``mean (lo-hi)``, or ``mean (lo to hi)`` when the interval crosses zero."""
    head = fmt(mean, places)
    if signed and mean > 0:
        head = "+" + head
    sep = " to " if ci[0] < 0 else DASH
    return f"{head} ({fmt(ci[0], places)}{sep}{fmt(ci[1], places)})"


def fmt_pct(fraction: float) -> str:
    return fmt(100 * fraction, 1) + "%"


def load_summary(path: Path | str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _style() -> None:
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "svg.hashsalt": "petct-figures",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.5,
            "axes.titlecolor": INK,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": SURFACE,
            "figure.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9.5,
            "lines.solid_capstyle": "round",
        }
    )


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)


def _xgrid(ax) -> None:
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def overview_data(summary: dict) -> dict:
    """Collect the test-set values for the overview figure, with README-style labels."""
    test, pet = summary["test"], summary["pet_only"]
    post = summary["petct_postprocessing"]["test"]
    sources = {
        "SUV ≥ 4 threshold": test["baseline"],
        "U-Net, PET only": pet["test"],
        "U-Net, PET+CT": test["model"],
        "PET+CT + SUVmax ≥ 3 filter": post["filtered"],
    }
    methods = []
    for name, block in sources.items():
        methods.append(
            {
                "name": name,
                "mean_dice": block["mean_dice"],
                "dice_ci95": list(block["dice_ci95"]),
                "dice_label": fmt_ci(block["mean_dice"], block["dice_ci95"]),
                "sensitivity_pct": 100 * block["lesion_sensitivity"],
                "sensitivity_label": fmt_pct(block["lesion_sensitivity"]),
                "fp_per_patient": block["false_positive_components_per_patient"],
                "fp_label": fmt(block["false_positive_components_per_patient"], 1),
            }
        )
    wanted = [
        (
            "PET+CT − threshold",
            ("test_extra",),
            "paired_dice_difference_mean",
            "paired_dice_difference_ci95",
            2,
        ),
        (
            "PET+CT − PET only",
            ("pet_only", "paired_vs_petct"),
            "mean_dice_difference_petct_minus_pet",
            "difference_ci95",
            2,
        ),
        (
            "Filter − no filter",
            ("petct_postprocessing", "test"),
            "paired_dice_difference",
            "paired_dice_ci95",
            3,
        ),
    ]
    paired, missing = [], []
    for label, path, mean_key, ci_key, places in wanted:
        block = summary
        try:
            for key in path:
                block = block[key]
            mean, ci = block[mean_key], list(block[ci_key])
        except KeyError:
            missing.append(label)
            continue
        paired.append(
            {
                "name": label,
                "mean": mean,
                "ci95": ci,
                "crosses_zero": ci[0] <= 0 <= ci[1],
                "label": fmt_ci(mean, ci, places, signed=True),
            }
        )
    n = test["model"]["patients_with_lesions"]
    return {
        "methods": methods,
        "paired": paired,
        "missing_paired": missing,
        "n": n,
        "patients": test["model"]["patients"],
    }


def plot_results_overview(summary: dict, path: Path) -> dict:
    """README hero: test Dice with CIs, paired differences, detection vs false positives."""
    data = overview_data(summary)
    _style()
    width, height = 8.5, 3.3
    fig = plt.figure(figsize=(width, height))

    def axes_at(left: float, plot_width: float):
        bottom, top = 0.62, 0.62
        return fig.add_axes(
            [left / width, bottom / height, plot_width / width, (height - bottom - top) / height]
        )

    ax_a, ax_b, ax_c = axes_at(1.4, 1.8), axes_at(3.95, 1.7), axes_at(6.5, 1.88)
    for x, title in (
        (0.05, "A  Mean Dice, 95% CI"),
        (3.2, "B  Paired differences"),
        (5.75, "C  Detection vs false positives"),
    ):
        fig.text(
            x / width,
            1 - 0.42 / height,
            title,
            fontsize=10.5,
            fontweight="bold",
            color=INK,
            va="bottom",
        )
    fig.text(
        0.05 / width,
        1 - 0.08 / height,
        f"Test set, {data['patients']} patients ({data['n']} with lesions)",
        fontsize=9,
        color=INK_2,
        va="top",
    )

    methods = data["methods"]
    rows = list(range(len(methods)))[::-1]
    for y, m in zip(rows, methods, strict=True):
        color = METHOD_COLORS[m["name"]]
        lo, hi = m["dice_ci95"]
        ax_a.plot([lo, hi], [y, y], color=color, linewidth=2)
        ax_a.plot(m["mean_dice"], y, "o", ms=7, color=color, mec=SURFACE, mew=1.5)
        ax_a.text(
            m["mean_dice"],
            y + 0.22,
            m["dice_label"],
            ha="center",
            va="bottom",
            fontsize=9,
            color=INK,
        )
    ax_a.set_yticks(rows, [TICK_NAMES.get(m["name"], m["name"]) for m in methods])
    ax_a.set_ylim(-0.5, len(methods) - 0.35)
    ax_a.set_xlim(0, 0.8)
    ax_a.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax_a.set_xlabel(f"Dice on lesion-bearing planes\n(test, n = {data['n']})")
    _xgrid(ax_a)

    paired = data["paired"]
    prow = list(range(len(paired)))[::-1]
    for y, p in zip(prow, paired, strict=True):
        color = FADED if p["crosses_zero"] else INK
        lo, hi = p["ci95"]
        ax_b.plot([lo, hi], [y, y], color=color, linewidth=2)
        ax_b.plot(p["mean"], y, "o", ms=6.5, color=color, mec=SURFACE, mew=1.5)
        ax_b.text(
            0.012,
            y + 0.22,
            p["label"],
            ha="left",
            va="bottom",
            fontsize=9,
            color=INK_2 if p["crosses_zero"] else INK,
        )
    ax_b.axvline(0, color=INK_2, linewidth=1)
    ax_b.set_yticks(prow, [p["name"].replace(" \u2212 ", " \u2212\n") for p in paired])
    for tick, p in zip(ax_b.get_yticklabels(), paired, strict=True):
        if p["crosses_zero"]:
            tick.set_color(INK_2)
    ax_b.set_ylim(-0.5, len(paired) - 0.35)
    ax_b.set_xlim(-0.1, 0.43)
    ax_b.set_xticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4], ["\u22120.1", "0", "0.1", "0.2", "0.3", "0.4"])
    xlabel = "Paired Dice difference"
    if any(p["crosses_zero"] for p in paired):
        xlabel += "\n(grey: CI includes 0)"
    ax_b.set_xlabel(xlabel)
    _xgrid(ax_b)

    offsets = {
        "SUV \u2265 4 threshold": (4, -16, "right", "SUV \u2265 4"),
        "U-Net, PET only": (8, 0, "left", "PET only"),
        "U-Net, PET+CT": (7, 10, "left", "PET+CT"),
        "PET+CT + SUVmax \u2265 3 filter": (0, -18, "center", "+ filter"),
    }
    for m in methods:
        dx, dy, ha, short = offsets[m["name"]]
        ax_c.plot(
            m["fp_per_patient"],
            m["sensitivity_pct"],
            "o",
            ms=8,
            color=METHOD_COLORS[m["name"]],
            mec=SURFACE,
            mew=1.5,
        )
        ax_c.annotate(
            f"{short}\n{m['sensitivity_label']}, {m['fp_label']}",
            (m["fp_per_patient"], m["sensitivity_pct"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.5,
            color=INK,
            linespacing=1.15,
        )
    ax_c.set_xlim(0, 105)
    ax_c.set_ylim(55, 80)
    ax_c.set_xlabel("False-positive components\nper patient")
    ax_c.set_ylabel("Lesions detected (%)")
    ax_c.grid(color=GRID, linewidth=0.8)
    ax_c.set_axisbelow(True)
    ax_c.tick_params(axis="y", labelcolor=INK_2)
    ax_c.text(
        0.03,
        0.97,
        "Pooled over lesions, no CI",
        transform=ax_c.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        color=INK_2,
    )
    _save(fig, path)
    return data


def _header(
    fig, title: str, subtitle: str, plot_left: float, plot_right: float, bottom: float
) -> None:
    """Title and grey subtitle in a fixed band above the plot (all sizes in inches)."""
    width, height = fig.get_size_inches()
    fig.text(
        0.1 / width, 1 - 0.1 / height, title, fontsize=10.5, fontweight="bold", color=INK, va="top"
    )
    lines = subtitle.count("\n") + 1
    fig.text(
        0.1 / width,
        1 - 0.36 / height,
        subtitle,
        fontsize=9,
        color=INK_2,
        va="top",
        linespacing=1.35,
    )
    top = 0.36 + 0.18 * lines + 0.3
    fig.subplots_adjust(
        left=plot_left / width,
        right=1 - plot_right / width,
        top=1 - top / height,
        bottom=bottom / height,
    )


def learning_data(summary: dict) -> dict:
    petct = [
        (row["epoch"], row["mean_case_dice"])
        for row in summary["training_history"]
        if "mean_case_dice" in row
    ]
    pet = sorted(
        (int(epoch), value)
        for epoch, value in summary["pet_only"]["validation_mean_case_dice_by_epoch_p05"].items()
    )
    return {"U-Net, PET+CT": petct, "U-Net, PET only": pet}


def plot_learning_curves(summary: dict, path: Path) -> dict:
    """Validation mean case Dice at p = 0.5 by epoch for both models."""
    data = learning_data(summary)
    patients = next(iter(summary["validation"]["model"].values()))["patients_with_lesions"]
    every = summary["model"]["validate_every"]
    last = data["U-Net, PET+CT"][-1][0]
    rising = all(series[-1][1] > series[-2][1] for series in data.values())
    ending = (
        f"Both curves were still rising when training stopped at epoch {last}."
        if rising
        else f"Training stopped at epoch {last}."
    )
    _style()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    _header(
        fig,
        "Validation Dice by epoch",
        f"Mean over the {patients} validation patients with lesions, scored every {every}"
        f" epochs at probability 0.5.\n{ending}",
        plot_left=0.65,
        plot_right=1.25,
        bottom=0.5,
    )
    for name, color in (("U-Net, PET+CT", BLUE), ("U-Net, PET only", ORANGE)):
        epochs, values = zip(*data[name], strict=True)
        ax.plot(epochs, values, color=color, linewidth=2)
        ax.plot(epochs, values, "o", ms=5, color=color, mec=SURFACE, mew=1.2, clip_on=False)
        ax.annotate(
            f"{name.removeprefix('U-Net, ')}  {fmt(values[-1])}",
            (epochs[-1], values[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=INK,
        )
    ax.set_xlim(0, last + 2)
    ax.set_xticks(range(0, last + 1, every))
    ax.set_ylim(0, 0.7)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean case Dice")
    ax.tick_params(axis="y", labelcolor=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _save(fig, path)
    return data


def radiomics_data(summary: dict) -> dict:
    petct = summary["test"]["lesion_feature_agreement"]
    pet = summary["pet_only"]["lesion_feature_agreement"]
    rows = [
        {
            "feature": label,
            "key": key,
            "petct_icc": petct[key]["icc"],
            "pet_icc": pet[key]["icc"],
            "petct_n": petct[key]["n"],
            "pet_n": pet[key]["n"],
        }
        for key, label in LESION_FEATURES.items()
        if key in petct and key in pet
    ]
    rows.sort(key=lambda r: r["petct_icc"], reverse=True)
    return {"rows": rows}


def plot_radiomics_agreement(summary: dict, path: Path) -> dict:
    """Dumbbell of lesion-level ICC(2,1), PET only vs PET+CT, with agreement bands."""
    data = radiomics_data(summary)
    rows = data["rows"]
    petct_n = max(r["petct_n"] for r in rows)
    pet_n = max(r["pet_n"] for r in rows)
    subtitle = (
        f"Test set. Each model is scored on the lesions it matched itself "
        f"(PET+CT {petct_n:,}, PET only {pet_n:,}),\nso this is not a paired "
        f"comparison."
    )
    glcm = [r for r in rows if r["key"].startswith("glcm")]
    if glcm:
        subtitle += (
            f" GLCM features cover fewer lesions ({glcm[0]['petct_n']:,} and {glcm[0]['pet_n']:,})."
        )
    _style()
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    _header(
        fig,
        "Lesion feature agreement with the reference, ICC(2,1)",
        subtitle,
        plot_left=1.75,
        plot_right=0.2,
        bottom=0.5,
    )
    bands = [
        (0, 0.5, "poor", "#f2f2f2"),
        (0.5, 0.75, "moderate", "#f8f8f8"),
        (0.75, 0.9, "good", "#f2f2f2"),
        (0.9, 1.0, "excellent", "#f8f8f8"),
    ]
    for lo, hi, name, shade in bands:
        ax.axvspan(lo, hi, color=shade, zorder=0, linewidth=0)
        ax.text(
            (lo + hi) / 2,
            len(rows) - 0.45,
            name,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=INK_2,
        )
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows, strict=True):
        ax.plot([r["pet_icc"], r["petct_icc"]], [y, y], color=AXIS, linewidth=2, zorder=2)
        ax.plot(r["pet_icc"], y, "o", ms=7, color=ORANGE, mec=SURFACE, mew=1.5, zorder=3)
        ax.plot(r["petct_icc"], y, "o", ms=7, color=BLUE, mec=SURFACE, mew=1.5, zorder=3)
    ax.set_yticks(ys, [r["feature"] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(rows) + 0.05)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("ICC(2,1), predicted vs reference outline")
    ax.plot([], [], "o", color=BLUE, label="PET+CT")
    ax.plot([], [], "o", color=ORANGE, label="PET only")
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.0),
        ncol=2,
        frameon=False,
        fontsize=9,
        handletextpad=0.2,
        columnspacing=1.0,
        borderaxespad=0.1,
    )
    _save(fig, path)
    return data


def operating_data(summary: dict) -> dict:
    val = summary["validation"]

    def points(block: dict) -> list[dict]:
        out = [
            {
                "threshold": float(key),
                "fp_per_patient": v["false_positive_components_per_patient"],
                "sensitivity_pct": 100 * v["lesion_sensitivity"],
            }
            for key, v in block.items()
        ]
        return sorted(out, key=lambda p: p["threshold"])

    return {
        "model": points(val["model"]),
        "baseline": points(val["baseline"]),
        "model_threshold": val["model_threshold"],
        "suv_threshold": val["suv_threshold"],
        "patients": next(iter(val["model"].values()))["patients"],
    }


def plot_operating_points(summary: dict, path: Path) -> dict:
    """Validation sensitivity vs false positives across model and SUV thresholds."""
    data = operating_data(summary)
    model, base = data["model"], data["baseline"]
    _style()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    _header(
        fig,
        f"Operating points on validation ({data['patients']} patients)",
        f"U-Net PET+CT at probability {model[0]['threshold']:g}\u2013"
        f"{model[-1]['threshold']:g} vs fixed SUV thresholds "
        f"{base[0]['threshold']:g}\u2013{base[-1]['threshold']:g}."
        "\nValidation only. Detection is pooled over lesions.",
        plot_left=0.7,
        plot_right=0.2,
        bottom=0.55,
    )
    series = (
        ("model", BLUE, "U-Net, PET+CT", "p", data["model_threshold"]),
        ("baseline", NEUTRAL, "SUV threshold", "SUV", data["suv_threshold"]),
    )
    for key, color, name, prefix, chosen in series:
        pts = data[key]
        xs = [p["fp_per_patient"] for p in pts]
        ys = [p["sensitivity_pct"] for p in pts]
        ax.plot(xs, ys, color=color, linewidth=2, zorder=2)
        ax.plot(xs, ys, "o", ms=6, color=color, mec=SURFACE, mew=1.2, zorder=3, label=name)
        ends = {pts[0]["threshold"], pts[-1]["threshold"]}
        for p in pts:
            if p["threshold"] not in ends | {chosen}:
                continue
            text = f"{prefix} {p['threshold']:g}"
            xy = (p["fp_per_patient"], p["sensitivity_pct"])
            if p["threshold"] == chosen:
                text += " (chosen)"
                ax.plot(*xy, "o", ms=11, mfc="none", mec=INK, mew=1.2, zorder=4)
                offset, ha = (0, 13), "center"
            elif key == "model":
                left = p["fp_per_patient"] == min(xs)
                offset, ha = ((-8, 0), "right") if left else ((8, 0), "left")
            else:
                offset, ha = (0, -12), "center"
            ax.annotate(
                text,
                xy,
                xytext=offset,
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=8.5,
                color=INK,
            )
    ax.set_xlim(0, 170)
    ax.set_ylim(0, 100)
    ax.set_xlabel("False-positive components / patient")
    ax.set_ylabel("Lesions detected (%)")
    ax.tick_params(axis="y", labelcolor=INK_2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    _save(fig, path)
    return data


FIGURES = {
    "results_overview.svg": plot_results_overview,
    "learning_curves.svg": plot_learning_curves,
    "radiomics_agreement.svg": plot_radiomics_agreement,
    "operating_points.svg": plot_operating_points,
}


def make_all(summary_path: Path | str, out_dir: Path | str) -> dict:
    """Render every figure and return the plotted data keyed by file name."""
    summary = load_summary(summary_path)
    out_dir = Path(out_dir)
    return {name: plot(summary, out_dir / name) for name, plot in FIGURES.items()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    results = make_all(args.summary, args.out)
    missing = results["results_overview.svg"]["missing_paired"]
    if missing:
        print("paired rows not in summary, left out:", ", ".join(missing))
    for name in results:
        print(args.out / name)


if __name__ == "__main__":
    main()
