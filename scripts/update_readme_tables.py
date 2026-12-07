"""Regenerate the README result tables from saved result files.

Tables live between marker comments such as <!-- demo-table:start --> and
<!-- demo-table:end -->. Each table is rebuilt only if its source files exist:

  demo      outputs/synthetic_demo/results.json   (scripts/synthetic_demo.py)
  smoke     outputs/reports/baseline_native.json + modality_comparison.csv
  ablation  outputs/reports/modality_comparison.csv + ablation_comparison.csv

The real-data sources are produced locally from the TCIA subset and are not in
Git. Use --check to fail when the README is out of date instead of rewriting it.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fmt(value, digits=3):
    return "n/a" if value is None or value == "" else f"{float(value):.{digits}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|---" + "|---:" * (len(header) - 1) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["modality"]: row for row in csv.DictReader(stream)}


def demo_table(outputs):
    path = outputs / "synthetic_demo" / "results.json"
    if not path.is_file():
        return None
    results = json.loads(path.read_text(encoding="utf-8"))["results"]
    labels = {
        "pet_threshold_p99": "PET threshold (99th percentile)",
        "unet_pet": "U-Net, PET",
        "unet_ct": "U-Net, CT",
        "unet_pet_ct": "U-Net, PET+CT",
    }
    rows = [
        [
            labels[name],
            fmt(r["dice"]),
            fmt(r["precision"]),
            fmt(r["recall"]),
            f"{r['matched_components']}/{r['reference_components']}",
            r["false_positives_per_scan"],
        ]
        for name, r in results.items()
    ]
    header = ["Method", "Dice", "Precision", "Recall", "Lesions detected", "FP components"]
    return table(header, rows)


def smoke_table(outputs):
    reports = outputs / "reports"
    baseline_path, modality_path = (
        reports / "baseline_native.json",
        reports / "modality_comparison.csv",
    )
    if not (baseline_path.is_file() and modality_path.is_file()):
        return None
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))["test_scores"][0]
    reference = baseline["lesion_metrics"]["reference_components"]
    v, lesions = baseline["voxel_metrics"], baseline["lesion_metrics"]
    rows = [
        [
            "PET threshold (99th percentile)",
            fmt(v["dice"], 6),
            fmt(v["recall"], 2),
            f"{lesions['matched_components']}/{reference}",
            lesions["false_positives_per_scan"],
        ]
    ]
    names = {"pet": "U-Net, PET", "ct": "U-Net, CT", "pet_ct": "U-Net, PET+CT"}
    for key, row in read_csv(modality_path).items():
        rows.append(
            [
                names[key],
                fmt(row["dice"], 6),
                fmt(row["recall"], 2),
                f"{round(float(row['lesion_sensitivity']) * reference)}/{reference}",
                row["false_positives_per_scan"],
            ]
        )
    return table(["Method", "Dice", "Recall", "Lesions detected", "FP components"], rows)


def ablation_table(outputs):
    reports = outputs / "reports"
    if not (
        (reports / "modality_comparison.csv").is_file()
        and (reports / "ablation_comparison.csv").is_file()
    ):
        return None
    control = read_csv(reports / "modality_comparison.csv")["pet_ct"]
    arms = read_csv(reports / "ablation_comparison.csv")
    rows = [
        ("Dice + BCE, no augmentation", control),
        ("Dice + BCE, augmentation", arms["pet_ct_augmented"]),
        ("Dice only, no augmentation", arms["pet_ct_dice"]),
    ]
    return table(
        ["PET+CT variant", "Dice", "Precision", "Recall"],
        [[n, fmt(r["dice"], 6), fmt(r["precision"], 6), fmt(r["recall"], 2)] for n, r in rows],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--check", action="store_true", help="exit 1 if README would change")
    args = parser.parse_args()
    text = original = args.readme.read_text(encoding="utf-8")
    builders = {"demo": demo_table, "smoke": smoke_table, "ablation": ablation_table}
    for name, build in builders.items():
        rendered = build(args.outputs)
        if rendered is None:
            print(f"{name}: source files not found, table left unchanged")
            continue
        pattern = re.compile(
            rf"(<!-- {name}-table:start -->\n).*?(<!-- {name}-table:end -->)", re.S
        )
        if not pattern.search(text):
            sys.exit(f"README has no {name}-table markers")
        text = pattern.sub(lambda m, body=rendered: m.group(1) + body + "\n" + m.group(2), text)
        print(f"{name}: table rebuilt")
    if args.check:
        if text != original:
            sys.exit("README tables are out of date; run scripts/update_readme_tables.py")
        print("README tables are up to date")
    elif text != original:
        args.readme.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
